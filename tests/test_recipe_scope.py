import pytest

from cloudagent.common import digest
from cloudagent.recipe_contracts import RecipeReference
from cloudagent.recipe_dispatch import RecipeObservation, ScopedRecipe, select_recipe
from cloudagent.recipe_scope import ScopeExample, propose_observed_scope

RECIPE = RecipeReference(format="tool-procedure/1", recipe_hash=digest("program"))


def example(identity, outcome, **facts):
    return ScopeExample(recipe=RECIPE, check_contract_hash=digest("mechanical-check"), observation=RecipeObservation(
        input_hash=digest(identity), environment_hash=digest("environment"), observer_hash=digest("observer"),
        values=facts), execution_evidence_hash=digest("receipt-" + identity), outcome=outcome)


def test_indistinguishable_conflicts_withhold_positive_examples():
    rows = [example("a", "passed", mode="one"), example("b", "failed", mode="one")]
    result = propose_observed_scope(RECIPE, rows, feature_names=["mode"])
    assert result["candidate_policy"] is None
    assert len(result["conflicted_contexts"]) == 1
    assert {e["outcome"] for e in result["conflicted_contexts"][0]["evidence"]} == {"passed", "failed"}


def test_exact_scope_transfers_across_identity_but_does_not_invent_numeric_ranges():
    rows = [example("a", "passed", minutes="180", request="voucher"),
            example("b", "failed", minutes="0", request="voucher"),
            example("c", "unknown", minutes="240", request="full")]
    result = propose_observed_scope(RECIPE, rows, feature_names=["minutes", "request"])
    policy = ScopedRecipe.model_validate(result["candidate_policy"])
    assert select_recipe(policy, example("new-customer", "unknown", minutes="180", request="voucher").observation)[
        "kind"] == "recipe-selection/1"
    for minutes, request in (("181", "voucher"), ("0", "voucher"), ("240", "full")):
        assert select_recipe(policy, example("new", "unknown", minutes=minutes, request=request).observation)[
            "kind"] == "recipe-abstention/1"
    assert len(policy.branches) == 1


def test_missing_or_mixed_observations_are_not_experience_labels():
    rows = [example("a", "passed", status="scheduled"), example("b", "passed", status="delayed")]
    with pytest.raises(ValueError, match="Missing facts"):
        propose_observed_scope(RECIPE, rows, feature_names=["status", "minutes"])
    rows[1].observation.environment_hash = digest("another-version")
    with pytest.raises(ValueError, match="environments"):
        propose_observed_scope(RECIPE, rows, feature_names=["status"])


def test_verified_results_for_another_program_or_check_cannot_be_mixed():
    rows = [example("a", "passed", status="scheduled"), example("b", "passed", status="delayed")]
    rows[1].recipe = RecipeReference(format="tool-procedure/1", recipe_hash=digest("other-program"))
    with pytest.raises(ValueError, match="different recipe"):
        propose_observed_scope(RECIPE, rows, feature_names=["status"])
    rows[1].recipe = RECIPE
    rows[1].check_contract_hash = digest("some-other-business-check")
    with pytest.raises(ValueError, match="check contracts"):
        propose_observed_scope(RECIPE, rows, feature_names=["status"])
