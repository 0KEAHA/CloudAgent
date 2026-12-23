"""Propose an empirical scope from checked executions and pre-execution facts.

This builder is shared by all memory methods. It neither authenticates receipts
nor infers authorization, business goals, missing facts, or unseen thresholds.
The adapter owns the feature vocabulary and verifies each evidence reference.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import StrictStr

from .common import digest
from .contracts import Contract
from .recipe_contracts import Hash, RecipeReference
from .recipe_dispatch import RecipeObservation, ScopedRecipe


class ScopeExample(Contract):
    recipe: RecipeReference
    check_contract_hash: Hash
    observation: RecipeObservation
    execution_evidence_hash: Hash
    outcome: Literal["passed", "failed", "unknown"]


def propose_observed_scope(recipe: RecipeReference, examples: list[ScopeExample],
                           *, feature_names: list[StrictStr]) -> dict:
    """Keep exact observed fact combinations; do not minimize into broader rules.

    A conflicting combination is withheld, including its positive witnesses.
    Unknown results supply neither positive nor negative labels. All selected
    features must be available, use one observer and describe one environment.
    An outcome is a property of the adapter's check, not universal correctness.
    """
    recipe = RecipeReference.model_validate(recipe.model_dump())
    examples = [ScopeExample.model_validate(e.model_dump()) for e in examples]
    if not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError("Declare a nonempty, unique application-owned feature vocabulary")
    if not examples:
        raise ValueError("Scope proposal needs execution evidence")
    if any(e.recipe != recipe for e in examples):
        raise ValueError("Scope evidence belongs to a different recipe")
    if len({e.check_contract_hash for e in examples}) != 1:
        raise ValueError("Scope outcomes use different check contracts")
    if len({e.observation.observer_hash for e in examples}) != 1:
        raise ValueError("Scope observations use different observer contracts")
    if len({e.observation.environment_hash for e in examples}) != 1:
        raise ValueError("Scope observations describe different environments")
    if any(set(feature_names) - e.observation.values.keys() for e in examples):
        raise ValueError("Missing facts cannot become an observed scope value")
    features = sorted(feature_names)
    groups = defaultdict(list)
    for e in examples:
        key = tuple(e.observation.values[k] for k in features)
        groups[key].append(e)
    branches, supports, conflicts, withheld = [], [], [], []
    for values, witnesses in sorted(groups.items()):
        when = dict(zip(features, values, strict=True))
        evidence = [{"example_hash": digest(e.model_dump()),
                     "execution_evidence_hash": e.execution_evidence_hash,
                     "input_hash": e.observation.input_hash, "outcome": e.outcome} for e in witnesses]
        known = {e.outcome for e in witnesses} - {"unknown"}
        if known == {"passed"}:
            branches.append({"when": when, "recipe": recipe.model_dump()})
            supports.append({"when": when, "evidence": evidence})
        elif known == {"passed", "failed"}:
            conflicts.append({"when": when, "evidence": evidence})
        else:
            withheld.append({"when": when, "evidence": evidence})
    capacity = ScopedRecipe.model_fields["branches"].metadata
    maximum = next(m.max_length for m in capacity if hasattr(m, "max_length"))
    reason = ("representation_capacity_exceeded" if len(branches) > maximum else
              "no_unconflicted_positive_context" if not branches else "candidate_scope")
    policy = None if reason != "candidate_scope" else ScopedRecipe(
        observer_hash=examples[0].observation.observer_hash, branches=branches).model_dump()
    return {"schema": "observed-recipe-scope/1", "reason": reason,
            "recipe": recipe.model_dump(), "feature_names": features,
            "check_contract_hash": examples[0].check_contract_hash,
            "environment_hash": examples[0].observation.environment_hash,
            "examples_hash": digest([e.model_dump() for e in examples]),
            "candidate_policy": policy, "candidate_policy_hash": digest(policy) if policy else None,
            "positive_contexts": supports, "conflicted_contexts": conflicts,
            "other_contexts": withheld,
            "claim": "Exact observed feature combinations with positive execution evidence and no observed failure.",
            "limits": ["Candidate only; requires the normal validation and publication path.",
                       "Unobserved facts can still change outcomes inside an admitted combination.",
                       "The selected check does not infer user consent or business completeness.",
                       "No inference of numeric intervals, feature irrelevance, or absence of missing future cases."]}
