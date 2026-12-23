import json
from copy import deepcopy

import pytest
from test_recipe_reader import bundle, publish
from test_scope_learning import close, example, open_source, read, update

from cloudagent.common import DomainError, digest
from cloudagent.lesson_deployment import _put_immutable
from cloudagent.recipe_reader import RecipeBundle


def test_public_check_meaning_reaches_consumer_without_private_evaluation_data(tmp_path, monkeypatch):
    source = open_source(tmp_path)
    original = source.store.record_validation

    def record(**args):
        return original(**{**args, "evidence": {**args["evidence"],
            "private_test_answer": "DO_NOT_EXPOSE_THIS_EVALUATOR_ANSWER"}})

    monkeypatch.setattr(source.store, "record_validation", record)
    try:
        result = update(source, "checked", [example("a", "one")])
        key, reader = source.current()
        manifest = reader.manifest
        body = read(reader)
        context = body["check_context"]
        assert context["description"]["assertions"] == ["Fixture execution check only"]
        assert "Business success" in context["description"]["not_established"]
        assert manifest["check_context_hash"] == digest(context)
        assert "DO_NOT_EXPOSE" not in json.dumps(body)
        assert "disposition" not in body and "validation_id" not in body["lesson"]
        validation = source.store.validation(result["validation_id"])
        assert validation["evidence"]["private_test_answer"].startswith("DO_NOT_EXPOSE")
        context["description"]["assertions"] = ["Tampered by caller"]
        assert read(reader)["check_context"]["description"]["assertions"] == ["Fixture execution check only"]
    finally:
        close(source)
    source = open_source(tmp_path)
    try:
        restored = dict(source.restore())[key]
        assert restored.manifest == manifest
        assert read(restored)["check_context"]["description"]["not_established"] == ["Business success", "User permission"]
        restored._check_context = None
        with pytest.raises(DomainError, match="reader changed"):
            read(restored)
    finally:
        close(source)


def test_published_view_cannot_borrow_a_different_validations_description(tmp_path):
    source = open_source(tmp_path)
    try:
        update(source, "first", [example("a", "one")])
        first, _ = source.current()
        update(source, "second", [example("b", "two")])
        second, _ = source.current()
        old = json.loads((source.directory / "views" / (first + ".json")).read_text())
        new = json.loads((source.directory / "views" / (second + ".json")).read_text())
        # Even replacing both the receipt and its hash cannot turn an unrelated
        # accepted validation into evidence for the old lesson.
        old["validation"] = new["validation"]
        old["snapshot"]["lessons"][source.topic]["validation_id"] = digest(new["validation"])
        with pytest.raises(DomainError, match="does not bind"):
            source._reader(old)
        missing = deepcopy(new)
        del missing["validation"]
        with pytest.raises(DomainError, match="missing its check evidence"):
            source._reader(missing)
        source.store.db.execute("UPDATE validations SET body=? WHERE hash=?", ('{}', digest(new["validation"])))
        source.store.db.commit()
        with pytest.raises(DomainError, match="content identity"):
            source.current()
        # A cached old run retains its own immutable receipt, not a mutable DB
        # lookup of the current/latest validation during each read.
        restored = dict(source.restore())
        assert read(restored[first])["check_context"]["description"] is not None
    finally:
        close(source)


def test_legacy_views_keep_their_contract_but_new_unqualified_views_say_unknown(tmp_path):
    source = open_source(tmp_path)
    artifact = bundle()
    # Same environment identity as this fixture source.
    assert artifact.environment_hash == source.environment_hash
    try:
        source.register_bundle(artifact)
        publish(source.store, source.scope, "legacy", artifact.policy)
        key, current = source.current()
        assert read(current)["check_context"]["description"] is None
        assert any(
            "not that the program is correct" in t["function"]["description"] for t in current.tools)
        view = json.loads((source.directory / "views" / (key + ".json")).read_text())
        view["schema"] = "lesson-deployment-view/1"
        del view["validation"]
        legacy = source._reader(view)
        legacy_manifest = legacy.manifest
        assert legacy_manifest["schema"] == "recipe-knowledge/1"
        assert "check_context" not in read(legacy)
        _put_immutable(source.directory / "views" / (digest(view) + ".json"), view)
        restored = dict(source.restore())[digest(view)]
        assert restored.manifest == legacy_manifest
        assert RecipeBundle.model_validate(read(restored)["recipe_bundle"]) == artifact
    finally:
        close(source)


@pytest.mark.parametrize("field", ["contract_hash", "environment_hash", "policy_hash"])
def test_check_meaning_is_bound_to_executed_contract_environment_and_policy(tmp_path, field):
    source = open_source(tmp_path)
    try:
        update(source, "checked", [example("a", "one")])
        key, _ = source.current()
        view = json.loads((source.directory / "views" / (key + ".json")).read_text())
        evidence = view["validation"]["evidence"]
        target = evidence["check_description"] if field == "contract_hash" else evidence
        target[field] = digest("different-binding")
        view["snapshot"]["lessons"][source.topic]["validation_id"] = digest(view["validation"])
        with pytest.raises(DomainError, match="another policy or environment"):
            source._reader(view)
    finally:
        close(source)
