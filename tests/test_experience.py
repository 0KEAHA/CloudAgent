import json
from copy import deepcopy

import pytest

from cloudagent.common import DomainError, digest
from cloudagent.experience import Delta, ExperienceStore, Feedback, Review, Rule, Scope, sections_for
from cloudagent.experience_bench import Method
from cloudagent.experience_cases import build_dataset, score_report


def feedback(sequence=1, text="以后先列异常", **scope):
    return Feedback(event_id=f"feedback_{sequence}", sequence=sequence,
        scope=Scope(tenant="a", user=scope.get("user", "u"), project=scope.get("project", "p")),
        report_kind="weekly", text=text)


def apply(store, event, delta=None, **kwargs):
    delta = delta or Delta(action="upsert", duration="persistent", first="exceptions", evidence=event.text)
    return store.apply(event, delta, expected_version=store.snapshot(event.scope)["version"],
                       governed=True, review=Review(accept=True, reason="Supported"),
                       behavior_validation={"passed": True, "candidate_hash": digest(delta.model_dump()),
                                            "parent_hash": digest(store.snapshot(event.scope))}, **kwargs)


def test_publication_crash_duplicate_conflict_and_restart(tmp_path):
    path = tmp_path / "memory.sqlite"
    store = ExperienceStore(path)
    event = feedback()
    with pytest.raises(RuntimeError):
        apply(store, event, crash=True)
    assert store.snapshot(event.scope)["version"] == 0
    first = apply(store, event)
    store.close()
    store = ExperienceStore(path)
    assert apply(store, event) == first
    assert store.snapshot(event.scope)["version"] == 1
    with pytest.raises(DomainError, match="event cannot"):
        apply(store, event.model_copy(update={"text": "changed"}))
    delta = Delta(action="upsert", duration="persistent", appendix="always", evidence=event.text)
    with pytest.raises(DomainError, match="Rebase"):
        store.apply(feedback(2), delta, expected_version=0, governed=False)
    store.close()


def test_scope_temporary_revoke_and_stale_replay(tmp_path):
    store = ExperienceStore(tmp_path / "memory.sqlite")
    event = feedback()
    apply(store, event)
    assert store.snapshot(feedback(user="other").scope)["rules"] == {}
    assert store.snapshot(feedback(project="other").scope)["rules"] == {}
    temporary = feedback(2, "这次先汇总")
    apply(store, temporary, Delta(action="upsert", duration="once", first="regional_summary", evidence=temporary.text))
    assert store.snapshot(event.scope)["rules"]["weekly"]["first"] == "exceptions"
    apply(store, feedback(4), Delta(action="revoke", duration="persistent", evidence=event.text))
    assert store.snapshot(event.scope)["rules"] == {}
    with pytest.raises(DomainError, match="stale"):
        apply(store, feedback(3))
    assert apply(store, event)["version"] == 1  # old receipt, not reactivation
    assert store.snapshot(event.scope)["rules"] == {}
    store.close()


def test_unproven_candidate_cannot_activate_and_conditions_differ(tmp_path):
    store = ExperienceStore(tmp_path / "memory.sqlite")
    event = feedback()
    bad = Delta(action="upsert", duration="persistent", first="exceptions", evidence="invented")
    assert not apply(store, event, bad)["accepted"]
    assert store.snapshot(event.scope)["version"] == 0
    rule = Rule(appendix="on_anomaly")
    assert "status_breakdown" not in sections_for(rule, False)
    assert "status_breakdown" in sections_for(rule, True)
    store.close()


async def test_future_oracle_does_not_enter_current_context_and_history_has_actual_trace(tmp_path):
    data = tmp_path / "data"
    build_dataset(data, count=1)
    episodes = json.loads((data / "public.json").read_text())
    task = episodes[0]["events"][0]["task"]
    method = Method("history", tmp_path / "method", None, "e")
    before = method.context(task)
    # Changing all hidden expectations cannot influence a Method's public projection.
    (data / "oracle.json").write_text('{"canary":"MUTATED_PRIVATE_TRUTH"}')
    assert method.context(task) == before
    assert "orders" not in before["public_context"]["task"]
    transcript = [{"role": "system", "content": "system"}, {"role": "user", "content": "input"},
                  {"role": "assistant", "content": "actual unsuccessful answer"}]
    method.delivered(task, transcript)
    ctx = method.context(task)["public_context"]
    assert ctx["history"][0]["transcript"] == transcript[2:]
    assert "expected" not in json.dumps(ctx)
    method.store.close()


def test_scoring_uses_content_not_success_claim_and_rejects_extra_bad_delivery(tmp_path):
    build_dataset(tmp_path / "data", 1)
    task = json.loads((tmp_path / "data/public.json").read_text())[0]["events"][0]["task"]
    oracle = json.loads((tmp_path / "data/oracle.json").read_text())[task["case_id"]]
    snapshot = {"input_digest": digest(task["orders"]), "reports": []}
    receipt = {"termination": "completed", "answer": "success", "result": {"snapshot": snapshot,
                                                                                 "digest": digest(snapshot)}}
    assert not score_report(receipt, task, oracle)["success"]
    corrupt = deepcopy(receipt)
    corrupt["result"]["snapshot"]["input_digest"] = "wrong"
    with pytest.raises(ValueError):
        score_report(corrupt, task, oracle)
