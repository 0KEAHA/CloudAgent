from copy import deepcopy

import pytest
from pydantic import ValidationError

from cloudagent.common import DomainError, canonical, digest
from cloudagent.experience import Scope
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.lesson_store import LessonProposal, LessonStore
from cloudagent.recipe_contracts import RecipeReference
from cloudagent.recipe_dispatch import ConditionalRecipe, RecipeBranch, RecipeObservation, ScopedRecipe
from cloudagent.recipe_reader import RecipeBundle, resolve_published_recipe


class NoHistory:
    manifest = {"schema": "test-history/1"}
    tools = []

    def call(self, *args):
        return {"ok": True, "representation": "original", "chunks": []}

    def close(self):
        pass


def bundle():
    old, new = {"kind": "parser/1", "format": "old"}, {"kind": "parser/1", "format": "new"}
    refs = [RecipeReference(format="parser/1", recipe_hash=digest(leaf)) for leaf in (old, new)]
    return RecipeBundle(environment_hash=digest("env"),
        policy=ConditionalRecipe(observer_hash=digest("observer"), fallback=refs[0],
            branches=[RecipeBranch(when={"grammar": "iso"}, recipe=refs[1])]),
        leaves={digest(leaf): leaf for leaf in (old, new)})


def publish(store, scope, identity, policy, *, action="upsert", duration="persistent", run_id=None):
    store.append_event(scope, identity, "parser", identity, kind="feedback")
    candidate = LessonProposal(action=action, duration=duration,
        text=canonical(RecipeReference(format=policy.kind, recipe_hash=digest(policy.model_dump())).model_dump()),
        references=[{"source_id": identity, "source_hash": digest(identity), "quote": identity}])
    return store.apply(scope, identity, candidate, expected_parent=digest(store.snapshot(scope)),
                       governed=False, run_id=run_id)


def reader(store, scope, run):
    return LessonKnowledgeReader(NoHistory(), store.snapshot(scope, run_id=run),
                                 scope=scope, topic="parser", owner="operator", run_id=run)


def resolve(view, artifact, **updates):
    observation = RecipeObservation(input_hash=digest("new input"), environment_hash=digest("env"),
                                    observer_hash=digest("observer"), values={"grammar": "iso"})
    observation = observation.model_copy(update=updates)
    return resolve_published_recipe(view, view.manifest, artifact,
        expected_bundle_hash=digest(artifact.model_dump()), observation=observation)


def test_persisted_reference_consumed_in_new_runs_and_pinned_before_revoke(tmp_path):
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    path = tmp_path / "lessons.sqlite"
    store = LessonStore(path)
    publish(store, scope, "publish", artifact.policy)
    store.close()
    store = LessonStore(path)
    try:
        first, second = reader(store, scope, "one"), reader(store, scope, "two")
        assert resolve(first, artifact)["leaf"]["format"] == "new"
        assert resolve(second, artifact, values={"grammar": "other"})["leaf"]["format"] == "old"
        assert first.manifest != second.manifest
        publish(store, scope, "revoke", artifact.policy, action="revoke")
        with pytest.raises(DomainError, match="No active recipe"):
            resolve(reader(store, scope, "three"), artifact)
        # Existing runs remain pinned; emergency cancellation is a separate
        # runtime operation, not a silent rewrite of their release.
        assert resolve(first, artifact)["leaf"]["format"] == "new"
        foreign = Scope(tenant="other", user="user", project="project")
        with pytest.raises(DomainError, match="No active recipe"):
            resolve(reader(store, foreign, "foreign"), artifact)
        with pytest.raises(ValueError, match="scope/run"):
            LessonKnowledgeReader(NoHistory(), store.snapshot(scope, run_id="one"),
                                  scope=scope, topic="parser", owner="operator", run_id="two")
    finally:
        store.close()


def test_override_does_not_escape_its_run_or_fall_back_to_old_bundle(tmp_path):
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    store = LessonStore(tmp_path / "lessons.sqlite")
    try:
        publish(store, scope, "base", artifact.policy)
        alternate = artifact.policy.model_copy(update={"branches": []})
        publish(store, scope, "once", alternate, duration="once", run_id="special")
        with pytest.raises(DomainError, match="published reference"):
            resolve(reader(store, scope, "special"), artifact)
        assert resolve(reader(store, scope, "normal"), artifact)["leaf"]["format"] == "new"
        compatible = RecipeBundle(environment_hash=artifact.environment_hash, policy=alternate,
                                  leaves={alternate.fallback.recipe_hash: artifact.leaves[alternate.fallback.recipe_hash]})
        result = resolve(reader(store, scope, "special"), compatible)
        assert result["temporary"] and result["leaf"]["format"] == "old"
    finally:
        store.close()


def test_corrupt_missing_or_extra_leaves_are_rejected():
    original = bundle().model_dump()
    for corruption in ("bytes", "missing", "extra"):
        altered = deepcopy(original)
        key = next(iter(altered["leaves"]))
        if corruption == "bytes":
            altered["leaves"][key]["format"] = "tampered"
        elif corruption == "missing":
            del altered["leaves"][key]
        else:
            altered["leaves"][digest("extra")] = {"kind": "other"}
        with pytest.raises(ValidationError):
            RecipeBundle.model_validate(altered)


def test_scoped_publication_reopen_and_expansion_keep_old_view_unexpanded(tmp_path):
    scope, original = Scope(tenant="org", user="user", project="project"), bundle()
    branch = original.policy.branches[0]
    policy = ScopedRecipe(observer_hash=original.policy.observer_hash, branches=[branch])
    artifact = RecipeBundle(environment_hash=original.environment_hash, policy=policy,
                            leaves={branch.recipe.recipe_hash: original.leaves[branch.recipe.recipe_hash]})
    path = tmp_path / "lessons.sqlite"
    store = LessonStore(path)
    publish(store, scope, "bounded", policy)
    store.close()
    store = LessonStore(path)
    try:
        old_view = reader(store, scope, "old")
        assert resolve(old_view, artifact)["leaf"]["format"] == "new"
        absent = resolve(old_view, artifact, values={"grammar": "other"})
        assert absent["kind"] == "published-recipe-abstention/1" and absent["leaf"] is None
        assert absent["reader_manifest_hash"] == digest(old_view.manifest)
        assert absent["selection"]["selected_recipe"] is None
        extended = ScopedRecipe(observer_hash=policy.observer_hash, branches=[branch,
            RecipeBranch(when={"grammar": "other"}, recipe=branch.recipe)])
        expanded = RecipeBundle(environment_hash=artifact.environment_hash, policy=extended, leaves=artifact.leaves)
        publish(store, scope, "expanded", extended)
        new_view = reader(store, scope, "new")
        assert resolve(new_view, expanded, values={"grammar": "other"})["leaf"]["format"] == "new"
        assert resolve(old_view, artifact, values={"grammar": "other"})["leaf"] is None
        with pytest.raises(DomainError, match="published reference"):
            resolve(new_view, artifact, values={"grammar": "other"})
    finally:
        store.close()


def test_changed_environment_observer_facts_and_release_stop_resolution(tmp_path):
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    store = LessonStore(tmp_path / "lessons.sqlite")
    try:
        publish(store, scope, "base", artifact.policy)
        view = reader(store, scope, "one")
        for update, code in [({"environment_hash": digest("new env")}, "RECIPE_ENVIRONMENT_CHANGED"),
                             ({"observer_hash": digest("new observer")}, "RECIPE_OBSERVER_CHANGED"),
                             ({"values": {}}, "RECIPE_FACTS_UNAVAILABLE")]:
            with pytest.raises(DomainError) as error:
                resolve(view, artifact, **update)
            assert error.value.code == code
        other = reader(store, scope, "two")
        obs = RecipeObservation(input_hash=digest("input"), environment_hash=digest("env"),
                                observer_hash=digest("observer"), values={"grammar": "iso"})
        with pytest.raises(DomainError, match="Pinned experience"):
            resolve_published_recipe(view, other.manifest, artifact,
                                     expected_bundle_hash=digest(artifact.model_dump()), observation=obs)
        with pytest.raises(DomainError, match="application-pinned"):
            resolve_published_recipe(view, view.manifest, artifact, expected_bundle_hash=digest("different"),
                                     observation=obs)
    finally:
        store.close()
