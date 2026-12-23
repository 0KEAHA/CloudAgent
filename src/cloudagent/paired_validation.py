"""Reduce trusted, paired replay evidence and bind it to the existing lesson journal.

No model, executor, business oracle, or new publication database lives here.
The product adapter must verify receipts and independently check outcomes before
constructing cells. Hashes bind evidence; they do not make a dishonest adapter true.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import Field, model_validator

from .common import DomainError, digest
from .contracts import Contract, Identifier
from .experience import Scope
from .lesson_store import LessonProposal, LessonStore
from .recipe_contracts import Hash, RecipeReference


class ReplayCase(Contract):
    id: Identifier
    role: Literal["protected", "repair"]
    input_hash: Hash
    environment_hash: Hash
    contract_hash: Hash


class ReplaySource(Contract):
    """Existing scoped ingestion event, not a caller-supplied calendar timestamp."""
    event_id: str = Field(min_length=1, max_length=200)
    event_hash: Hash


def replay_case_artifact(case: ReplayCase | dict, checker_hash: str) -> dict:
    """Identity the trusted ingester seals before proposing an experience update.

    Case labels/roles may change when reused. Input, environment, contract and
    checker may not. Actual bytes and business truth remain adapter obligations.
    """
    case = ReplayCase.model_validate(case.model_dump() if isinstance(case, ReplayCase) else case)
    return {"kind": "replay-case-artifact/1", "input_hash": case.input_hash,
            "environment_hash": case.environment_hash, "contract_hash": case.contract_hash,
            "checker_hash": checker_hash}


class PairedPlan(Contract):
    kind: Literal["paired-validation-plan/1"] = "paired-validation-plan/1"
    scope: Scope
    event_hash: Hash
    proposal_hash: Hash
    parent_manifest_hash: Hash
    parent_recipe_hash: Hash
    candidate_recipe_hash: Hash
    checker_hash: Hash
    cases: list[ReplayCase] = Field(min_length=2)

    @model_validator(mode="after")
    def coverage(self):
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("Case IDs must be unique")
        if {c.role for c in self.cases} != {"protected", "repair"}:
            raise ValueError("Both protected historical and current repair cases are required")
        return self


class ReplayCell(Contract):
    case_id: Identifier
    arm: Literal["parent", "candidate"]
    recipe_hash: Hash
    input_hash: Hash
    environment_hash: Hash
    contract_hash: Hash
    checker_hash: Hash
    # Exact original adapter receipt, including intent/project/run identity.
    receipt_hash: Hash
    state: Literal["completed", "unavailable"]
    passed: bool | None = None
    artifact_hash: Hash | None = None
    diagnostic: str = ""

    @model_validator(mode="after")
    def outcome(self):
        if self.state == "completed" and (self.passed is None or self.artifact_hash is None):
            raise ValueError("Completed replay needs a checked outcome and an artifact identity")
        if self.state == "unavailable" and (self.passed is not None or self.artifact_hash is not None):
            raise ValueError("Infrastructure/unknown outcomes cannot carry a business score")
        return self


def assess_pairs(plan: PairedPlan | dict, cells: list[ReplayCell | dict]) -> dict:
    plan = PairedPlan.model_validate(plan.model_dump() if isinstance(plan, PairedPlan) else plan)
    cells = [ReplayCell.model_validate(c.model_dump() if isinstance(c, ReplayCell) else c) for c in cells]
    cases = {c.id: c for c in plan.cases}
    indexed, receipts = {}, set()
    for cell in cells:
        case = cases.get(cell.case_id)
        if case is None:
            raise DomainError("UNPLANNED_REPLAY", "Unplanned observations cannot select the validation set")
        expected = {"input_hash": case.input_hash, "environment_hash": case.environment_hash,
                    "contract_hash": case.contract_hash, "checker_hash": plan.checker_hash,
                    "recipe_hash": getattr(plan, cell.arm + "_recipe_hash")}
        if any(getattr(cell, key) != value for key, value in expected.items()):
            raise DomainError("REPLAY_BINDING_MISMATCH", "Both arms need the same input, environment and check")
        key = (cell.case_id, cell.arm)
        if key in indexed or cell.receipt_hash in receipts:
            raise DomainError("DUPLICATE_REPLAY", "Do not reuse one receipt or count repeated cells as evidence")
        indexed[key] = cell
        receipts.add(cell.receipt_hash)
    missing = [{"case_id": case.id, "arm": arm} for case in plan.cases
               for arm in ("parent", "candidate") if (case.id, arm) not in indexed]
    unavailable = [c.case_id + "/" + c.arm for c in cells if c.state != "completed"]
    regressions, current_failures, invalid_baselines, repaired = [], [], [], []
    for case in plan.cases:
        parent, candidate = (indexed.get((case.id, arm)) for arm in ("parent", "candidate"))
        if parent is None or candidate is None or parent.state != "completed" or candidate.state != "completed":
            continue
        if case.role == "protected" and not parent.passed:
            invalid_baselines.append(case.id)
        if parent.passed and not candidate.passed:
            regressions.append(case.id)
        if case.role == "repair" and not candidate.passed:
            current_failures.append(case.id)
        if not parent.passed and candidate.passed:
            repaired.append(case.id)
    # Never consume the publication event while the counterfactual or its
    # historical-success premise is unknown. This is not a bad-candidate label.
    disposition = ("inconclusive" if missing or unavailable or invalid_baselines else
                   "reject" if regressions or current_failures else "accept")
    return {"schema": "paired-validation-result/1", "plan_hash": digest(plan.model_dump()),
            "disposition": disposition, "missing_cells": missing, "unavailable_cells": unavailable,
            "invalid_historical_baselines": invalid_baselines, "regressions": regressions,
            "current_failures": current_failures, "repaired_cases": repaired,
            "cells": [indexed[k].model_dump() for k in sorted(indexed)],
            "claim": "Finite checked cases only; no inferred applicability outside the frozen suite"}


def record_pairs(store: LessonStore, event: dict, proposal: LessonProposal, parent: dict,
                 plan: PairedPlan, cells: list[ReplayCell], *,
                 case_sources: dict[str, ReplaySource | dict] | None = None) -> tuple[str, dict]:
    """Trusted verifier entry point; reuse LessonStore CAS/crash/idempotency paths.

    Does not publish automatically. Split applicability needs an explicit revised
    candidate and new plan; never synthesize safe scope from one failed case.
    """
    plan = PairedPlan.model_validate(plan.model_dump())
    proposal = LessonProposal.model_validate(proposal.model_dump())
    prefix = store.event_history(plan.scope, event["sequence"])
    if (not prefix["events"] or prefix["events"][-1] != event or event["scope"] != plan.scope.model_dump()
            or parent.get("scope") != event["scope"] or "run_id" in parent
            or plan.event_hash != digest(event) or plan.proposal_hash != digest(proposal.model_dump())
            or plan.parent_manifest_hash != digest(parent)):
        raise DomainError("PAIR_PUBLICATION_MISMATCH", "Replay evidence belongs to another event/candidate/parent")
    past = {e["id"]: e for e in prefix["events"]}
    if case_sources is None or set(case_sources) != {c.id for c in plan.cases}:
        raise DomainError("PAIR_SOURCE_UNAVAILABLE", "Every replay case needs its frozen ingestion source")
    sources = {key: ReplaySource.model_validate(value.model_dump() if isinstance(value, ReplaySource) else value)
               for key, value in case_sources.items()}
    for case in plan.cases:
        reference = sources[case.id]
        source = past.get(reference.event_id)
        if (source is None or digest(source) != reference.event_hash
                or source.get("artifact_digest") != digest(replay_case_artifact(case, plan.checker_hash))
                or (case.role == "protected" and source["sequence"] >= event["sequence"])):
            raise DomainError("PAIR_SOURCE_UNAVAILABLE",
                              "Replay source is foreign, future, changed, or not historical for a protected case")
    for lesson in [*parent.get("lessons", {}).values(), *parent.get("tombstones", {}).values()]:
        source = past.get(lesson["source_event"])
        if source is None or digest(source) != lesson["source_event_hash"]:
            raise DomainError("PAIR_PUBLICATION_MISMATCH", "Parent includes a future or unverifiable event")
    prior = parent.get("lessons", {}).get(event["topic"])
    if not prior or proposal.action != "upsert" or proposal.duration != "persistent":
        raise DomainError("PAIR_RECIPE_MISMATCH", "Pair an existing recipe with a persistent proposed replacement")
    try:
        old = RecipeReference.model_validate(json.loads(prior["text"]))
        new = RecipeReference.model_validate(json.loads(proposal.text))
    except ValueError as exc:
        raise DomainError("PAIR_RECIPE_MISMATCH", "Both publications must reference parameterized recipes") from exc
    # These two known formats describe dispatch, not a different executor.
    # Replacing an unconditional fallback with positive scope still requires
    # complete paired evidence bound to both policy hashes and the environment.
    dispatch_migration = {old.format, new.format} <= {"conditional-recipe/1", "scoped-recipe/1"}
    if (old.recipe_hash != plan.parent_recipe_hash or new.recipe_hash != plan.candidate_recipe_hash
            or (old.format != new.format and not dispatch_migration)):
        raise DomainError("PAIR_RECIPE_MISMATCH", "Replayed recipes differ from the actual publication contents")
    result = assess_pairs(plan, cells)
    validation = store.record_validation(event_hash=plan.event_hash, candidate_hash=plan.proposal_hash,
        parent_hash=plan.parent_manifest_hash, disposition=result["disposition"],
        evidence={"kind": "paired-execution", "plan": plan.model_dump(), "result": result,
                  "case_sources": {key: sources[key].model_dump() for key in sorted(sources)}})
    return validation, result
