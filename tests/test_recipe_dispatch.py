import pytest
from pydantic import ValidationError

from cloudagent.common import DomainError, digest
from cloudagent.paired_validation import RecipeReference
from cloudagent.recipe_dispatch import (
    ConditionalRecipe,
    RecipeBranch,
    RecipeObservation,
    ScopedRecipe,
    select_recipe,
)


def policy():
    old = RecipeReference(format="parser/1", recipe_hash=digest("old"))
    new = RecipeReference(format="parser/1", recipe_hash=digest("new"))
    return ConditionalRecipe(observer_hash=digest("observer"), fallback=old,
                             branches=[RecipeBranch(when={"grammar": "iso"}, recipe=new)])


def observed(**values):
    return RecipeObservation(input_hash=digest("input"), environment_hash=digest("environment"),
                             observer_hash=digest("observer"), values=values)


def test_scoped_update_retains_old_recipe_without_using_case_ids_or_scores():
    rule = policy()
    new = select_recipe(rule, observed(grammar="iso"))
    old = select_recipe(rule, observed(grammar="other"))
    assert new["selected_recipe"] == rule.branches[0].recipe.model_dump()
    assert old["selected_recipe"] == rule.fallback.model_dump()
    assert old["matched_branches"] == []
    assert new["observation_hash"] != old["observation_hash"]
    assert new["policy_hash"] == old["policy_hash"]


def test_unknown_facts_and_changed_observer_cannot_expand_scope_silently():
    with pytest.raises(DomainError, match="Missing input facts"):
        select_recipe(policy(), observed())
    changed = observed(grammar="iso").model_copy(update={"observer_hash": digest("new observer")})
    with pytest.raises(DomainError, match="declared observer"):
        select_recipe(policy(), changed)
    with pytest.raises(ValidationError):
        observed(grammar=True)


def test_rule_order_does_not_arbitrarily_select_a_different_effect():
    rule = policy()
    second = RecipeBranch(when={"vendor": "a"}, recipe=rule.fallback)
    rule.branches.append(second)
    for branches in (rule.branches, list(reversed(rule.branches))):
        with pytest.raises(DomainError, match="different recipes"):
            select_recipe(rule.model_copy(update={"branches": branches}), observed(grammar="iso", vendor="a"))
    # Overlapping declarations of the SAME action need not cause false refusal.
    rule.branches[-1] = RecipeBranch(when={"vendor": "a"}, recipe=rule.branches[0].recipe)
    result = select_recipe(rule, observed(grammar="iso", vendor="a"))
    assert result["matched_branches"] == [0, 1]


def test_modified_leaf_cannot_reuse_original_policy_identity():
    first = policy()
    revised = first.model_copy(deep=True)
    revised.branches[0].recipe = RecipeReference(format="parser/1", recipe_hash=digest("other bytes"))
    assert select_recipe(first, observed(grammar="iso"))["policy_hash"] != select_recipe(
        revised, observed(grammar="iso"))["policy_hash"]
    revised.branches[0].recipe = RecipeReference(format="another-product/1", recipe_hash=digest("other bytes"))
    with pytest.raises(ValidationError, match="same executor"):
        select_recipe(revised, observed(grammar="iso"))


def test_scoped_policy_abstains_without_promoting_a_failed_match_to_fallback():
    old = policy()
    scoped = ScopedRecipe(observer_hash=old.observer_hash, branches=old.branches)
    assert select_recipe(scoped, observed(grammar="iso"))["selected_recipe"] == old.branches[0].recipe.model_dump()
    abstention = select_recipe(scoped, observed(grammar="other"))
    assert abstention["kind"] == "recipe-abstention/1"
    assert abstention["selected_recipe"] is None
    assert abstention["reason"] == "NO_MATCHING_SCOPE"
    assert abstention["observation_hash"] == digest(observed(grammar="other").model_dump())
    # Facts not retrieved and known non-matches are different decisions.
    with pytest.raises(DomainError, match="Missing input facts"):
        select_recipe(scoped, observed())
    with pytest.raises(ValidationError):
        ScopedRecipe(observer_hash=old.observer_hash, branches=[])
    with pytest.raises(ValidationError):
        ScopedRecipe.model_validate({**scoped.model_dump(), "fallback": old.fallback.model_dump()})


def test_scoped_policy_cannot_silently_resolve_conflicting_branches():
    old = policy()
    scoped = ScopedRecipe(observer_hash=old.observer_hash, branches=[*old.branches,
        RecipeBranch(when={"vendor": "a"}, recipe=old.fallback)])
    with pytest.raises(DomainError, match="different recipes"):
        select_recipe(scoped, observed(grammar="iso", vendor="a"))
