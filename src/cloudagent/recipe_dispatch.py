"""Shared, data-only conditional recipe selection; no execution or publication.

The trusted adapter derives observations from the assigned input/environment.
The same policy format is available to ordinary memory and governed memory.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StrictStr, TypeAdapter, model_validator

from .common import DomainError, digest
from .contracts import Contract
from .recipe_contracts import Hash, RecipeReference


class RecipeBranch(Contract):
    when: dict[StrictStr, StrictStr] = Field(min_length=1, max_length=32)
    recipe: RecipeReference


class ConditionalRecipe(Contract):
    kind: Literal["conditional-recipe/1"] = "conditional-recipe/1"
    observer_hash: Hash
    fallback: RecipeReference
    branches: list[RecipeBranch] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def common_executor_format(self):
        if any(branch.recipe.format != self.fallback.format for branch in self.branches):
            raise ValueError("All branches must use the same executor format")
        return self


class ScopedRecipe(Contract):
    """Positive applicability only; absence of a match never selects a program.

    The publisher owns the conditions and their evidence. Finite examples alone
    cannot establish that the chosen features exhaust the business boundary.
    A separate format preserves existing conditional-recipe/1 bytes and hashes.
    """
    kind: Literal["scoped-recipe/1"] = "scoped-recipe/1"
    observer_hash: Hash
    branches: list[RecipeBranch] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def common_executor_format(self):
        if len({branch.recipe.format for branch in self.branches}) != 1:
            raise ValueError("All branches must use the same executor format")
        return self


RecipePolicy = Annotated[ConditionalRecipe | ScopedRecipe, Field(discriminator="kind")]


def recipe_references(policy: ConditionalRecipe | ScopedRecipe) -> list[RecipeReference]:
    return ([policy.fallback] if isinstance(policy, ConditionalRecipe) else []) + [
        branch.recipe for branch in policy.branches]


class RecipeObservation(Contract):
    input_hash: Hash
    environment_hash: Hash
    observer_hash: Hash
    values: dict[StrictStr, StrictStr]


def select_recipe(policy: ConditionalRecipe | ScopedRecipe, observation: RecipeObservation) -> dict:
    """Do not infer scope from a score or silently prioritize overlapping rules.

    Missing facts are different from an observed non-match. The fallback is an
    explicit recipe, not a universal success guarantee. Resolve/verify its bytes
    and enforce execution permission in the existing product adapter.
    """
    policy = TypeAdapter(RecipePolicy).validate_python(policy.model_dump())
    observation = RecipeObservation.model_validate(observation.model_dump())
    if policy.observer_hash != observation.observer_hash:
        raise DomainError("RECIPE_OBSERVER_CHANGED", "Recompute scope evidence with the declared observer")
    required = {key for branch in policy.branches for key in branch.when}
    if required - observation.values.keys():
        raise DomainError("RECIPE_FACTS_UNAVAILABLE", "Missing input facts cannot silently select a fallback")
    matched = [i for i, branch in enumerate(policy.branches)
               if all(observation.values[key] == value for key, value in branch.when.items())]
    choices = {digest(policy.branches[i].recipe.model_dump()): policy.branches[i].recipe for i in matched}
    if len(choices) > 1:
        raise DomainError("RECIPE_SCOPE_AMBIGUOUS", "Matching conditions select different recipes")
    if not choices and isinstance(policy, ScopedRecipe):
        return {"kind": "recipe-abstention/1", "policy_hash": digest(policy.model_dump()),
                "observation": observation.model_dump(), "observation_hash": digest(observation.model_dump()),
                "matched_branches": [], "selected_recipe": None, "reason": "NO_MATCHING_SCOPE"}
    selected = next(iter(choices.values())) if choices else policy.fallback
    return {"kind": "recipe-selection/1", "policy_hash": digest(policy.model_dump()),
            "observation": observation.model_dump(), "observation_hash": digest(observation.model_dump()),
            "matched_branches": matched, "selected_recipe": selected.model_dump()}
