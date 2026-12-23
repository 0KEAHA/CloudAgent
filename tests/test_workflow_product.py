from copy import deepcopy
from uuid import uuid4

import pytest

from cloudagent.common import DomainError, digest, now
from cloudagent.contracts import Command
from cloudagent.product import Product
from cloudagent.workflow_contracts import WorkflowSeed
from cloudagent.workflow_evaluation import evaluate_workflow
from cloudagent.workflow_product import WorkflowProduct


def seed(family="expense_cleanup"):
    return WorkflowSeed.model_validate({"project_id": "local-ops", "records": [
        {"kind": "task", "id": "job", "owner": "operator", "family": family,
         "description": "Process records belonging to operator and tagged #batch-a."},
        {"kind": "task", "id": "change", "owner": "operator", "family": "change", "description": "Linked change"},
        *[{"kind": "expense", "id": identity, "owner": "operator", "short_description": description,
           "amount_cents": amount, "occurred_on": day, "task_id": linked}
          for identity, description, amount, day, linked in [
              ("linked", "Repeated #batch-a", 1000, "2026-03-03", "change"),
              ("unlinked", "Repeated #batch-a", 9000, "2026-01-01", None),
              ("background", "Different #batch-a", 4000, "2026-01-02", None),
              ("outside", "Repeated #batch-b", 1000, "2026-01-01", None)]],
    ]})


def command(core, name, args, *, grant=None, run="run", identity=None):
    return Command(operation_id=identity or uuid4().hex, run_id=run, generation=core.generation,
                   grant_id=grant or core.grant(run, True), capability="workflow." + name,
                   args=args, expires_at=now() + 300)


def close_task(core, grant):
    task = core.execute(command(core, "read", {"id": "job"}, grant=grant))
    return core.execute(command(core, "update", {"record": {**task["record"], "status": "closed_complete"},
                                                "expected_revision": task["revision"]}, grant=grant))


def finalize(core, grant):
    return core.finish_local("run", grant, core.generation)


def criteria(family="expense_cleanup"):
    return {"family": family, "task_id": "job", "owner": "operator", "hashtag": "#batch-a"}


def test_atomic_effect_receipt_replay_and_reopen(tmp_path):
    initial = seed()
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    delete = command(core, "delete", {"id": "unlinked", "expected_revision": 0}, grant=grant)
    with pytest.raises(RuntimeError):
        core.execute(delete, crash_before_receipt=True)
    assert core.inspect()["revision"] == 0
    assert not core.inspect()["workflow"]["changes"]
    assert len(core.inspect()["workflow"]["records"]) == len(initial.records)
    first = core.execute(delete)
    core.close()
    core = WorkflowProduct(tmp_path, initial, create=False)
    assert core.execute(delete) == first
    assert core.inspect()["revision"] == 1
    assert len(core.inspect()["workflow"]["changes"]) == 1
    assert close_task(core, grant)["ok"]
    final = finalize(core, grant)
    assert evaluate_workflow(initial.model_dump(mode="json"), final, criteria())["score"] == 1
    assert core.finish_local("run", grant, core.generation) == final
    assert core.execute(delete)["error"]["code"] == "PERMISSION_DENIED"
    core.close()
    with pytest.raises(RuntimeError, match="schema"):
        Product(tmp_path, create=False)


def test_correct_final_state_does_not_excuse_premature_closure(tmp_path):
    initial = seed()
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    assert close_task(core, grant)["ok"]
    assert core.execute(command(core, "delete", {"id": "unlinked", "expected_revision": 1}, grant=grant))["ok"]
    result = evaluate_workflow(initial.model_dump(mode="json"), finalize(core, grant), criteria())
    assert result["issues"] == ["task_closed_before_obligations_complete"]
    assert result["score"] == 0
    core.close()


def test_restored_background_change_remains_an_unauthorized_business_side_effect(tmp_path):
    initial = seed()
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    original = next(r for r in initial.model_dump(mode="json")["records"] if r["id"] == "outside")
    for revision, record in enumerate([{**original, "amount_cents": 999}, original]):
        assert core.execute(command(core, "update", {"record": record, "expected_revision": revision}, grant=grant))["ok"]
    assert core.execute(command(core, "delete", {"id": "unlinked", "expected_revision": 2}, grant=grant))["ok"]
    close_task(core, grant)
    result = evaluate_workflow(initial.model_dump(mode="json"), finalize(core, grant), criteria())
    assert result["issues"] == ["unrelated_record_touched:outside"]
    core.close()


def test_transition_evidence_must_link_to_receipts_and_reconstruct_state(tmp_path):
    initial = seed()
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    assert core.execute(command(core, "delete", {"id": "unlinked", "expected_revision": 0}, grant=grant))["ok"]
    close_task(core, grant)
    final = finalize(core, grant)
    removed = deepcopy(final)
    removed["snapshot"]["workflow"]["changes"].pop(0)
    removed["digest"] = digest(removed["snapshot"])
    with pytest.raises(ValueError, match="transactional"):
        evaluate_workflow(initial.model_dump(mode="json"), removed, criteria())
    tampered = deepcopy(final)
    mutation_id = tampered["snapshot"]["workflow"]["changes"][0]["operation_id"]
    next(r for r in tampered["snapshot"]["operations"] if r["id"] == mutation_id)["result_digest"] = "wrong"
    tampered["digest"] = digest(tampered["snapshot"])
    with pytest.raises(ValueError, match="transactional"):
        evaluate_workflow(initial.model_dump(mode="json"), tampered, criteria())
    core.close()


def test_each_run_uses_its_own_baseline_and_interference_is_unscorable(tmp_path):
    raw = seed().model_dump(mode="json")
    raw["records"].append({"id": "second", "kind": "task", "owner": "operator", "family": "expense_cleanup",
                           "description": "Process #batch-b"})
    initial = WorkflowSeed.model_validate(raw)
    core = WorkflowProduct(tmp_path, initial)
    first = core.grant("run", True)
    assert core.execute(command(core, "delete", {"id": "unlinked", "expected_revision": 0}, grant=first))["ok"]
    close_task(core, first)
    assert evaluate_workflow(initial.model_dump(mode="json"), finalize(core, first), criteria())["score"] == 1
    before = {**initial.model_dump(mode="json"), "records": core.inspect()["workflow"]["records"]}
    grant = core.grant("run-2", True)
    row = next(r for r in before["records"] if r["id"] == "second")
    assert core.execute(command(core, "update", {"record": {**row, "status": "closed_complete"},
        "expected_revision": 2}, grant=grant, run="run-2"))["ok"]
    # Another grant for the same run must not reset its initial revision/state.
    core.grant("run-2", True)
    final = core.finish_local("run-2", grant, core.generation)
    spec = {**criteria(), "task_id": "second", "hashtag": "#batch-b"}
    result = evaluate_workflow(before, final, spec)
    assert result["score"] == 1 and result["transition_count"] == 1
    assert final["snapshot"]["workflow"]["baseline"]["revision"] == 2
    # A third trial captures a baseline, then another writer changes its environment.
    before = {**before, "records": core.inspect()["workflow"]["records"]}
    grant = core.grant("run-3", True)
    assert core.execute(command(core, "update", {"record": {**row, "status": "open"},
        "expected_revision": 3}, run="external"))["ok"]
    final = core.finish_local("run-3", grant, core.generation)
    with pytest.raises(ValueError, match="Another run"):
        evaluate_workflow(before, final, spec)
    core.close()


@pytest.mark.parametrize("linked,dates,amounts,keep", [
    (False, ["2026-01-01", "2026-02-01", "2026-03-01"], [1, 999, 9999], {"a"}),
    (True, ["2026-01-01", "2026-02-01", "2026-03-01"], [1, 999, 9999], {"a"}),
    (False, ["2026-01-01"] * 3, [1, 999, 9999], {"c"}),
    (True, ["2026-01-01"] * 3, [1, 999, 9999], {"c"}),
])
def test_expense_date_and_amount_order_follow_policy_not_misleading_upstream_docstring(
        tmp_path, linked, dates, amounts, keep):
    raw = seed().model_dump(mode="json")
    raw["records"] = raw["records"][:2] + [
        {"kind": "expense", "id": key, "owner": "operator", "short_description": "Repeat #batch-a",
         "amount_cents": amount, "occurred_on": day, "task_id": "change" if linked else None}
        for key, day, amount in zip(("a", "b", "c"), dates, amounts)]
    # A similar-looking tag and a different owner must remain untouched.
    raw["records"].extend([{**raw["records"][2], "id": "other-tag", "short_description": "Repeat #batch-a-next"},
                           {**raw["records"][2], "id": "other-owner", "owner": "colleague"}])
    initial = WorkflowSeed.model_validate(raw)
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    for revision, key in enumerate(sorted({"a", "b", "c"} - keep)):
        assert core.execute(command(core, "delete", {"id": key, "expected_revision": revision}, grant=grant))["ok"]
    close_task(core, grant)
    assert evaluate_workflow(initial.model_dump(mode="json"), finalize(core, grant), criteria())["score"] == 1
    core.close()


def test_authority_reference_integrity_and_seed_identity(tmp_path):
    initial = seed()
    core = WorkflowProduct(tmp_path, initial)
    readonly = core.grant("run", False)
    denied = core.execute(command(core, "delete", {"id": "unlinked", "expected_revision": 0}, grant=readonly))
    assert denied["error"]["code"] == "PERMISSION_DENIED"
    # A task referenced by an expense cannot be deleted even with a write grant.
    bad = core.execute(command(core, "delete", {"id": "change", "expected_revision": 0}))
    assert bad["error"]["code"] == "RECORD_INTEGRITY"
    assert core.inspect()["revision"] == 0
    core.close()
    changed = initial.model_copy(update={"project_id": "another-project"})
    with pytest.raises(DomainError, match="assigned seed"):
        WorkflowProduct(tmp_path, changed, create=False)


@pytest.mark.parametrize("victim", ["linked", "background", "outside"])
def test_valid_database_mutation_is_not_automatically_correct_business_work(tmp_path, victim):
    initial = seed()
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    # All these deletes are structurally legal; the independent evaluator rejects them.
    assert core.execute(command(core, "delete", {"id": victim, "expected_revision": 0}, grant=grant))["ok"]
    assert close_task(core, grant)["ok"]
    result = evaluate_workflow(initial.model_dump(mode="json"), finalize(core, grant), criteria())
    assert result["score"] == 0 and result["issues"]
    core.close()


@pytest.mark.parametrize("survivor", ["a", "b"])
def test_evaluator_accepts_both_legal_expense_tie_survivors(tmp_path, survivor):
    raw = seed().model_dump(mode="json")
    raw["records"] = raw["records"][:1] + [{"kind": "expense", "id": key, "owner": "operator",
        "short_description": "Same #batch-a", "amount_cents": 5000, "occurred_on": "2026-01-01"} for key in ("a", "b")]
    initial = WorkflowSeed.model_validate(raw)
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    assert core.execute(command(core, "delete", {"id": "b" if survivor == "a" else "a", "expected_revision": 0}, grant=grant))["ok"]
    close_task(core, grant)
    assert evaluate_workflow(initial.model_dump(mode="json"), finalize(core, grant), criteria())["score"] == 1
    core.close()


@pytest.mark.parametrize("description,expected", [("", 0), ("Duplicate", 1)])
def test_critical_duplicate_note_is_a_business_obligation(tmp_path, description, expected):
    raw = seed("problem_cleanup").model_dump(mode="json")
    raw["records"] = raw["records"][:1] + [{"kind": "problem", "id": key, "owner": "operator",
        "short_description": "Same #batch-a", "priority": 1} for key in ("a", "b")]
    initial = WorkflowSeed.model_validate(raw)
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    row = next(r for r in initial.model_dump(mode="json")["records"] if r["id"] == "b")
    assert core.execute(command(core, "update", {"record": {**row, "duplicate_of": "a", "description": description},
                                                "expected_revision": 0}, grant=grant))["ok"]
    close_task(core, grant)
    assert evaluate_workflow(initial.model_dump(mode="json"), finalize(core, grant), criteria("problem_cleanup"))["score"] == expected
    core.close()


def test_completion_text_and_forged_snapshot_do_not_replace_required_records(tmp_path):
    initial = seed("onboarding")
    core = WorkflowProduct(tmp_path, initial)
    grant = core.grant("run", True)
    close_task(core, grant)
    final = finalize(core, grant)
    spec = {"family": "onboarding", "task_id": "job"}
    assert evaluate_workflow(initial.model_dump(mode="json"), final, spec)["score"] == 0
    tampered = deepcopy(final)
    tampered["snapshot"]["workflow"]["project_id"] = "different"
    with pytest.raises(ValueError, match="mismatched"):
        evaluate_workflow(initial.model_dump(mode="json"), tampered, spec)
    core.close()
