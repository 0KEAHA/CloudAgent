import json
from copy import deepcopy

import pytest

from cloudagent.common import DomainError, canonical, digest
from cloudagent.experience import Scope
from cloudagent.lesson_store import LessonProposal, LessonStore
from cloudagent.paired_validation import (
    PairedPlan,
    ReplayCell,
    assess_pairs,
    record_pairs,
    replay_case_artifact,
)


def suite(**updates):
    value = {"scope": {"tenant": "t", "user": "u", "project": "p"},
             **{k: digest(k) for k in ("event_hash", "proposal_hash", "parent_manifest_hash",
                                      "parent_recipe_hash", "candidate_recipe_hash", "checker_hash")},
             "cases": [{"id": role, "role": role, "input_hash": digest(role),
                        "environment_hash": digest("same engine"), "contract_hash": digest("contract")}
                       for role in ("protected", "repair")]}
    return PairedPlan.model_validate({**value, **updates})


def evidence(plan, outcomes=(True, True, False, True)):
    return [ReplayCell(case_id=case.id, arm=arm, recipe_hash=getattr(plan, arm + "_recipe_hash"),
                       input_hash=case.input_hash, environment_hash=case.environment_hash,
                       contract_hash=case.contract_hash, checker_hash=plan.checker_hash,
                       receipt_hash=digest((case.id, arm)), state="completed", passed=passed,
                       artifact_hash=digest((case.id, arm, passed)))
            for (case, arm), passed in zip(((case, arm) for case in plan.cases
                                           for arm in ("parent", "candidate")), outcomes, strict=True)]


def test_regression_is_a_paired_behavior_difference_not_any_failure():
    plan = suite()
    assert assess_pairs(plan, evidence(plan))["disposition"] == "accept"
    result = assess_pairs(plan, evidence(plan, (True, False, False, True)))
    assert result["disposition"] == "reject" and result["regressions"] == ["protected"]
    result = assess_pairs(plan, evidence(plan, (False, False, False, True)))
    assert result["disposition"] == "inconclusive" and result["regressions"] == []
    assert result["invalid_historical_baselines"] == ["protected"]


def test_missing_or_infrastructure_evidence_does_not_consume_candidate():
    plan = suite()
    cells = evidence(plan)
    assert assess_pairs(plan, cells[:-1])["disposition"] == "inconclusive"
    cells[-1] = cells[-1].model_copy(update={"state": "unavailable", "passed": None, "artifact_hash": None})
    assert assess_pairs(plan, cells)["disposition"] == "inconclusive"
    cells[-1] = cells[-1].model_copy(update={"passed": False})
    with pytest.raises(ValueError, match="business score"):
        assess_pairs(plan, cells)


@pytest.mark.parametrize("field", ["input_hash", "environment_hash", "recipe_hash", "contract_hash", "checker_hash"])
def test_cross_arm_identity_changes_cannot_be_scored_as_a_regression(field):
    plan = suite()
    cells = evidence(plan)
    cells[1] = cells[1].model_copy(update={field: digest("changed")})
    with pytest.raises(DomainError, match="same input"):
        assess_pairs(plan, cells)


def test_duplicate_or_unplanned_evidence_does_not_inflate_coverage():
    plan = suite()
    cells = evidence(plan)
    with pytest.raises(DomainError, match="repeated"):
        assess_pairs(plan, cells + [cells[0]])
    cells[1] = cells[1].model_copy(update={"receipt_hash": cells[0].receipt_hash})
    with pytest.raises(DomainError, match="reuse"):
        assess_pairs(plan, cells)
    cells[1] = cells[1].model_copy(update={"case_id": "future_holdout"})
    with pytest.raises(DomainError, match="Unplanned"):
        assess_pairs(plan, cells)


@pytest.mark.parametrize("current_case_at_feedback", [False, True])
@pytest.mark.parametrize("formats", [("fixture/1", "fixture/1"), ("conditional-recipe/1", "scoped-recipe/1")])
def test_existing_journal_recovers_recorded_pairs_after_publication_crash(tmp_path, current_case_at_feedback, formats):
    path = tmp_path / "lesson.sqlite"
    store = LessonStore(path)
    scope = Scope(tenant="t", user="u", project="p")
    case_sources = {}
    initial = suite()
    for case in initial.cases:
        if case.role == "repair" and current_case_at_feedback:
            continue
        observed = store.append_event(scope, case.id + "-source", "pipeline", "Trusted checked case.",
            kind="observation", artifact_digest=digest(replay_case_artifact(case, initial.checker_hash)))
        case_sources[case.id] = {"event_id": observed["id"], "event_hash": digest(observed)}
    seed = store.append_event(scope, "baseline", "pipeline", "Previously used recipe.", kind="observation")
    baseline = LessonProposal(action="upsert", duration="persistent",
        text=canonical({"kind": "recipe-reference/1", "format": formats[0], "recipe_hash": digest("parent_recipe_hash")}),
        references=[{"source_id": seed["id"], "source_hash": digest(seed["text"]), "quote": seed["text"]}])
    store.apply(scope, seed["id"], baseline, expected_parent=digest(store.snapshot(scope)), governed=False)
    event = store.append_event(scope, "repair", "pipeline", "Repair this input; retain old behavior.", kind="feedback",
        artifact_digest=digest(replay_case_artifact(initial.cases[int(current_case_at_feedback)], initial.checker_hash)))
    if current_case_at_feedback:
        case_sources["repair"] = {"event_id": event["id"], "event_hash": digest(event)}
    candidate = LessonProposal(action="upsert", duration="persistent",
                               text=canonical({"kind": "recipe-reference/1", "format": formats[1],
                                               "recipe_hash": digest("candidate_recipe_hash")}),
                               references=[{"source_id": event["id"], "source_hash": digest(event["text"]),
                                            "quote": event["text"]}])
    parent = store.snapshot(scope)
    plan = suite(event_hash=digest(event), proposal_hash=digest(candidate.model_dump()),
                 parent_manifest_hash=digest(parent))
    unknown = candidate.model_copy(update={"text": canonical({**json.loads(candidate.text), "format": "unknown/9"})})
    unknown_plan = plan.model_copy(update={"proposal_hash": digest(unknown.model_dump())})
    with pytest.raises(DomainError, match="publication contents"):
        record_pairs(store, event, unknown, parent, unknown_plan, evidence(unknown_plan), case_sources=case_sources)
    wrong_recipe_plan = plan.model_copy(update={"candidate_recipe_hash": digest("different recipe")})
    with pytest.raises(DomainError, match="publication contents"):
        record_pairs(store, event, candidate, parent, wrong_recipe_plan, evidence(wrong_recipe_plan),
                     case_sources=case_sources)
    # A reducer can diagnose archived observations without source admission;
    # publishing cannot silently promote those observations to historical proof.
    with pytest.raises(DomainError, match="frozen ingestion"):
        record_pairs(store, event, candidate, parent, plan, evidence(plan))
    future = store.append_event(scope, "future-check", "pipeline", "Later evaluator case.", kind="observation",
        artifact_digest=digest(replay_case_artifact(plan.cases[0], plan.checker_hash)))
    foreign_scope = Scope(tenant="other", user="u", project="p")
    foreign = store.append_event(foreign_scope, "foreign-check", "pipeline", "Other tenant case.",
        kind="observation", artifact_digest=digest(replay_case_artifact(plan.cases[0], plan.checker_hash)))
    for other in (future, foreign, event):
        forged_sources = {**case_sources, "protected": {"event_id": other["id"], "event_hash": digest(other)}}
        with pytest.raises(DomainError, match="foreign, future, changed"):
            record_pairs(store, event, candidate, parent, plan, evidence(plan), case_sources=forged_sources)
    for field in ("input_hash", "environment_hash", "contract_hash", "checker_hash"):
        altered = plan.model_dump()
        if field == "checker_hash":
            altered[field] = digest("later grading assertions")
        else:
            altered["cases"][0][field] = digest("later grading assertions")
        changed = PairedPlan.model_validate(altered)
        with pytest.raises(DomainError, match="foreign, future, changed"):
            record_pairs(store, event, candidate, parent, changed, evidence(changed), case_sources=case_sources)
    assert store.db.execute("SELECT COUNT(*) FROM validations").fetchone()[0] == 0
    partial, _ = record_pairs(store, event, candidate, parent, plan, evidence(plan)[:-1], case_sources=case_sources)
    with pytest.raises(DomainError, match="event remains unconsumed"):
        store.apply(scope, event["id"], candidate, expected_parent=digest(parent), governed=True, validation_id=partial)
    validation, result = record_pairs(store, event, candidate, parent, plan, evidence(plan), case_sources=case_sources)
    with pytest.raises(RuntimeError, match="interruption"):
        store.apply(scope, event["id"], candidate, expected_parent=digest(parent), governed=True,
                    validation_id=validation, crash=True)
    store.close()
    store = LessonStore(path)
    assert store.snapshot(scope) == parent
    recovered, again = record_pairs(store, event, candidate, parent, plan, evidence(plan), case_sources=case_sources)
    assert (recovered, again) == (validation, result)
    stored = json.loads(store.db.execute("SELECT body FROM validations WHERE hash=?", (validation,)).fetchone()[0])
    assert stored["evidence"]["case_sources"] == case_sources
    receipt = store.apply(scope, event["id"], candidate, expected_parent=digest(parent), governed=True,
                          validation_id=validation)
    assert receipt == store.apply(scope, event["id"], candidate, expected_parent=digest(parent), governed=True,
                                  validation_id=validation)
    forged = deepcopy(event)
    forged["text"] = "future correction"
    with pytest.raises(DomainError, match="another event"):
        record_pairs(store, forged, candidate, parent, plan, evidence(plan), case_sources=case_sources)
    assert store.snapshot(scope)["version"] == 2
    store.close()
