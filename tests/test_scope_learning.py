import json

import pytest

from cloudagent.common import DomainError, digest
from cloudagent.experience import Scope
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_deployment import LessonReleaseSource
from cloudagent.lesson_store import LessonStore
from cloudagent.long_memory import EvidenceArchive
from cloudagent.recipe_contracts import RecipeCheckDescription, RecipeReference
from cloudagent.recipe_dispatch import RecipeObservation, select_recipe
from cloudagent.recipe_reader import RecipeBundle
from cloudagent.recipe_scope import ScopeExample
from cloudagent.scope_learning import apply_scope_feedback

LEAF = {"kind": "test-program/1", "operation": "unchanged"}


def example(identity, value, outcome="passed"):
    return ScopeExample(recipe=RecipeReference(format=LEAF["kind"], recipe_hash=digest(LEAF)),
        check_contract_hash=digest("check"), observation=RecipeObservation(input_hash=digest(identity),
            environment_hash=digest("env"), observer_hash=digest("observer"), values={"mode": value}),
        execution_evidence_hash=digest("receipt-" + identity), outcome=outcome)


def open_source(root):
    archive_path = root / "archive.sqlite"
    if not archive_path.exists():
        archive = EvidenceArchive(archive_path)
        archive.populate([], "scope-learning-test-history")
        archive.close()
    store = LessonStore(root / "lessons.sqlite")
    return LessonReleaseSource(root / "deployment", store,
        lambda: FrozenKnowledgeReader(EvidenceArchive(archive_path, "scope-learning-test-history", readonly=True)),
        scope=Scope(tenant="org", user="user", project="project"), topic="parser",
        owner="operator", environment_hash=digest("env"))


def update(source, identity, rows, **kwargs):
    # Fixtures stand for adapter-verified receipts; these tests measure wiring,
    # not a learned business policy or the truth of the fixture's labels.
    accepted = {digest(e.model_dump()) for e in rows}

    def verify(e):
        assert digest(e.model_dump()) in accepted

    return apply_scope_feedback(source, identity, rows, leaf=LEAF, feature_names=["mode"],
        check_description=kwargs.pop("check_description", RecipeCheckDescription(contract_hash=digest("check"),
            assertions=["Fixture execution check only"], not_established=["Business success", "User permission"])),
        verifier_hash=digest("test-verifier"), verify_example=kwargs.pop("verify", verify), **kwargs)


def read(reader):
    return reader.call("search_knowledge", {"query": "procedure"}, reader.manifest)


def admits(reader, row):
    artifact = RecipeBundle.model_validate(read(reader)["recipe_bundle"])
    return select_recipe(artifact.policy, row.observation)["selected_recipe"] is not None


def close(source):
    source.close()
    source.store.close()


def test_feedback_builds_live_versions_and_restart_preserves_old_consumer(tmp_path):
    source = open_source(tmp_path)
    a, b = example("a", "one"), example("b", "two")
    try:
        first = update(source, "first", [a])
        old_key, old_reader = source.current()
        assert admits(old_reader, a) and not admits(old_reader, b)
        second = update(source, "second", [b])
        new_key, new_reader = source.current()
        assert second["snapshot"]["version"] == 2
        assert old_key != new_key and admits(new_reader, a) and admits(new_reader, b)
        assert not admits(old_reader, b)
        # Retry the old event after the head advanced: return its original
        # decision, do not rebuild it from future feedback or publish version 3.
        assert update(source, "first", [a]) == first
        assert source.current()[0] == new_key
    finally:
        close(source)
    source = open_source(tmp_path)
    try:
        readers = dict(source.restore())
        assert not admits(readers[old_key], b) and admits(readers[new_key], b)
        assert source.current()[0] == new_key
        assert update(source, "second", [b]) == second
    finally:
        close(source)


@pytest.mark.parametrize("after_commit", [False, True])
def test_interrupted_publication_recovers_without_double_version(tmp_path, monkeypatch, after_commit):
    source = open_source(tmp_path)
    row = example("a", "one")
    original = source.store.apply

    def interrupt(*args, **kwargs):
        if after_commit:
            original(*args, **kwargs)
            raise RuntimeError("response lost after commit")
        return original(*args, **kwargs, crash=True)

    monkeypatch.setattr(source.store, "apply", interrupt)
    try:
        with pytest.raises(RuntimeError):
            update(source, "event", [row])
        assert source.store.snapshot(source.scope)["version"] == int(after_commit)
    finally:
        close(source)
    source = open_source(tmp_path)
    try:
        result = update(source, "event", [row])
        assert result["snapshot"]["version"] == 1
        assert admits(source.current()[1], row)
        assert update(source, "event", [row]) == result
    finally:
        close(source)


def test_negative_feedback_removes_conflicting_scope_and_final_branch(tmp_path):
    source = open_source(tmp_path)
    a, b = example("a", "one"), example("b", "two")
    try:
        update(source, "first", [a, b])
        update(source, "unknown", [example("unknown", "three", "unknown")])
        assert source.store.snapshot(source.scope)["version"] == 1
        second = update(source, "conflict-a", [example("a-failed", "one", "failed")])
        assert second["snapshot"]["version"] == 2
        current = source.current()[1]
        assert not admits(current, a) and admits(current, b)
        final = update(source, "conflict-b", [example("b-failed", "two", "failed")])
        assert final["proposal"]["action"] == "revoke"
        assert read(source.current()[1])["revoked"]
    finally:
        close(source)


def test_bad_receipts_and_changed_bindings_never_activate(tmp_path):
    source = open_source(tmp_path)

    def reject(_):
        raise ValueError("Receipt does not bind this observation")

    try:
        with pytest.raises(ValueError, match="Receipt"):
            update(source, "bad", [example("a", "one")], verify=reject)
        assert source.store.event_history(source.scope, 0)["events"] == []
        update(source, "good", [example("a", "one")])
        changed = example("b", "two")
        changed.check_contract_hash = digest("another-check")
        with pytest.raises(ValueError, match="Public check meaning"):
            update(source, "wrong-description", [changed])
        with pytest.raises(DomainError, match="already differs"):
            update(source, "changed-contract", [changed], check_description=RecipeCheckDescription(
                contract_hash=changed.check_contract_hash, assertions=["Changed check"], not_established=["Permission"]))
        artifact_path = next((source.directory / "scope-learning/feedback").glob("*.json"))
        artifact = json.loads(artifact_path.read_text())
        artifact["examples"][0]["outcome"] = "failed"
        artifact_path.write_text(json.dumps(artifact))
        with pytest.raises(DomainError, match="Retained feedback"):
            update(source, "later", [example("b", "two")])
        assert source.store.snapshot(source.scope)["version"] == 1
    finally:
        close(source)


def test_uncommitted_update_cannot_rebase_after_a_later_publication(tmp_path, monkeypatch):
    source = open_source(tmp_path)
    a, b = example("a", "one"), example("b", "two")
    original = source.store.apply

    def interrupt(*args, **kwargs):
        return original(*args, **kwargs, crash=True)

    try:
        monkeypatch.setattr(source.store, "apply", interrupt)
        with pytest.raises(RuntimeError):
            update(source, "first", [a])
        monkeypatch.setattr(source.store, "apply", original)
        update(source, "second", [b])
        # The later update includes retained feedback a, but the earlier
        # publication attempt is still tied to its original parent.
        with pytest.raises(DomainError, match="Rebase and validate"):
            update(source, "first", [a])
        reader = source.current()[1]
        assert admits(reader, a) and admits(reader, b)
        assert source.store.snapshot(source.scope)["version"] == 1
    finally:
        close(source)


def test_capacity_is_pending_feedback_not_a_rejection_of_the_experience(tmp_path):
    source = open_source(tmp_path)
    rows = [example(str(i), str(i)) for i in range(33)]
    try:
        with pytest.raises(DomainError) as error:
            update(source, "many-contexts", rows)
        assert error.value.code == "SCOPE_CAPACITY_EXCEEDED"
        assert source.store.event_history(source.scope, 1)["events"][0]["id"] == "many-contexts"
        with pytest.raises(DomainError) as missing:
            source.store.decision(source.scope, "many-contexts")
        assert missing.value.code == "DECISION_NOT_FOUND"
        assert source.store.snapshot(source.scope)["version"] == 0
    finally:
        close(source)


@pytest.mark.parametrize("rewrite", [False, True])
def test_verifier_cannot_silently_return_false_or_relabel_feedback(tmp_path, rewrite):
    source = open_source(tmp_path)

    def invalid(e):
        if rewrite:
            e.outcome = "failed"
            return None
        return False

    try:
        with pytest.raises(ValueError, match="Verifier must raise"):
            update(source, "invalid-verification", [example("a", "one")], verify=invalid)
        assert not (source.directory / "scope-learning/binding.json").exists()
        assert source.store.event_history(source.scope, 0)["events"] == []
    finally:
        close(source)
