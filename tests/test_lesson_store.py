from copy import deepcopy

import pytest

from cloudagent.common import DomainError, canonical, digest
from cloudagent.experience import Scope
from cloudagent.knowledge_reader import FrozenKnowledgeReader, authorize_knowledge
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.lesson_store import LessonProposal, LessonStore
from cloudagent.runtime import Releases

SCOPE = Scope(tenant="org", user="person", project="project")


def event(store, identity="first", text="Use the scoped expense workflow.", topic="expense", scope=SCOPE):
    return store.append_event(scope, identity, topic, text, kind="feedback")


def proposal(source, **kwargs):
    return LessonProposal(action="upsert", duration="persistent", text=kwargs.pop("text", source["text"]),
        references=[{"source_id": source["id"], "source_hash": digest(source["text"]), "quote": source["text"]}],
        **kwargs)


def accept(store, source, candidate, parent, disposition="accept"):
    return store.record_validation(event_hash=digest(source), candidate_hash=digest(candidate.model_dump()),
        parent_hash=parent, disposition=disposition,
        evidence={"kind": "scripted-protocol-check-not-model-efficacy", "probe_receipt": "fixture"})


def test_publication_crash_retry_reopen_and_local_replacement(tmp_path):
    path = tmp_path / "lessons.sqlite"
    store = LessonStore(path)
    source = event(store)
    candidate = proposal(source)
    parent = digest(store.snapshot(SCOPE))
    validation = accept(store, source, candidate, parent)
    with pytest.raises(RuntimeError):
        store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True,
                    validation_id=validation, crash=True)
    assert store.snapshot(SCOPE)["version"] == 0
    store.close()
    store = LessonStore(path)
    first = store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True, validation_id=validation)
    assert store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True, validation_id=validation) == first
    other = event(store, "onboarding", "Keep identity and asset assignment distinct.", topic="onboarding")
    store.apply(SCOPE, other["id"], proposal(other), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    before = store.snapshot(SCOPE)
    update = event(store, "expense-change", "Group only records in current owner scope.")
    store.apply(SCOPE, update["id"], proposal(update), expected_parent=digest(before), governed=False)
    after = store.snapshot(SCOPE)
    assert after["lessons"]["onboarding"] == before["lessons"]["onboarding"]
    assert after["lessons"]["expense"]["text"] == update["text"]
    # Idempotent historical receipt is not the latest head and cannot restore it.
    assert store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True, validation_id=validation) == first
    assert store.snapshot(SCOPE) == after
    store.close()


def test_future_foreign_and_forged_sources_are_rejected(tmp_path):
    store = LessonStore(tmp_path / "lessons.sqlite")
    first = event(store)
    future = event(store, "future", "A later instruction.")
    parent = digest(store.snapshot(SCOPE))
    with pytest.raises(DomainError, match="future"):
        store.apply(SCOPE, first["id"], proposal(future), expected_parent=parent, governed=False)
    foreign = event(store, "foreign", "Another person's preference.", scope=SCOPE.model_copy(update={"user": "other"}))
    with pytest.raises(DomainError, match="foreign"):
        store.apply(SCOPE, first["id"], proposal(foreign), expected_parent=parent, governed=False)
    text = "An observed task goal is not a successful action."
    store.register_archive_source("archive:0:0", text, archive_manifest="original-archive", source_hash=digest(text))
    candidate = proposal(first).model_copy(update={"references": []})
    # Revalidate wire data instead of trusting a model_copy bypass of Pydantic checks.
    invalid = candidate.model_dump()
    invalid["references"] = [{"source_id": "archive:0:0", "public_archive": True,
                              "source_hash": digest(text), "quote": "invented quote"}]
    with pytest.raises(DomainError, match="exact quote"):
        store.apply(SCOPE, first["id"], LessonProposal.model_validate(invalid), expected_parent=parent, governed=False)
    invalid["references"][0]["quote"] = text
    result = store.apply(SCOPE, first["id"], LessonProposal.model_validate(invalid), expected_parent=parent, governed=False)
    assert result["accepted"]
    store.close()


def test_stale_same_topic_is_denied_but_independent_topic_can_rebase(tmp_path):
    store = LessonStore(tmp_path / "lessons.sqlite")
    older = event(store, "old", "Older expense lesson.")
    independent = event(store, "independent", "Onboarding lesson.", topic="onboarding")
    latest = event(store, "latest", "Latest expense lesson.")
    parent = digest(store.snapshot(SCOPE))
    store.apply(SCOPE, latest["id"], proposal(latest), expected_parent=parent, governed=False)
    with pytest.raises(DomainError, match="Rebase"):
        store.apply(SCOPE, independent["id"], proposal(independent), expected_parent=parent, governed=False)
    parent = digest(store.snapshot(SCOPE))
    with pytest.raises(DomainError, match="older event"):
        store.apply(SCOPE, older["id"], proposal(older), expected_parent=parent, governed=False)
    assert store.apply(SCOPE, independent["id"], proposal(independent), expected_parent=parent, governed=False)["accepted"]
    store.close()


def test_validation_binding_inconclusive_and_rejection_have_different_effects(tmp_path):
    store = LessonStore(tmp_path / "lessons.sqlite")
    source = event(store)
    candidate, parent = proposal(source), digest(store.snapshot(SCOPE))
    wrong = accept(store, source, candidate, "other-parent")
    with pytest.raises(DomainError, match="bind"):
        store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True, validation_id=wrong)
    uncertain = accept(store, source, candidate, parent, "inconclusive")
    with pytest.raises(DomainError, match="unconsumed"):
        store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True, validation_id=uncertain)
    assert store.db.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    denied = accept(store, source, candidate, parent, "reject")
    result = store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=True, validation_id=denied)
    assert not result["accepted"] and result["proposal"] == candidate.model_dump()
    assert digest(store.snapshot(SCOPE)) == parent
    store.close()


class EmptySource:
    tools = FrozenKnowledgeReader.tools
    manifest = {"schema": "fixture-source/1", "available": ["history"]}

    def call(self, name, args, expected):
        return {"ok": True, "representation": "original", "chunks": []}

    def close(self):
        pass


def test_temporary_override_revoke_and_pinned_reader_scope(tmp_path):
    store = LessonStore(tmp_path / "lessons.sqlite")
    source = event(store)
    store.apply(SCOPE, source["id"], proposal(source), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    before = store.snapshot(SCOPE)
    reader = LessonKnowledgeReader(EmptySource(), before, scope=SCOPE, topic="expense", owner="demo-trainer")
    temporary = event(store, "once", "For this run only, use a one-off exception.")
    once = proposal(temporary).model_copy(update={"duration": "once"})
    store.apply(SCOPE, temporary["id"], once, expected_parent=digest(before), governed=False, run_id="one-run")
    assert store.snapshot(SCOPE) == before
    assert store.snapshot(SCOPE, run_id="another-run")["overrides"] == {}
    one = LessonKnowledgeReader(EmptySource(), store.snapshot(SCOPE, run_id="one-run"), scope=SCOPE,
                                topic="expense", owner="demo-trainer", run_id="one-run")
    assert one.call("search_knowledge", {"query": "expense"}, one.manifest)["temporary"]
    revoked = event(store, "revoke", "Revoke the persistent expense lesson.")
    revoke = proposal(revoked).model_copy(update={"action": "revoke"})
    store.apply(SCOPE, revoked["id"], revoke, expected_parent=digest(before), governed=False)
    after = store.snapshot(SCOPE)
    assert "expense" not in after["lessons"] and after["tombstones"]["expense"]["text"] == ""
    assert reader.call("search_knowledge", {"query": "expense"}, reader.manifest)["lesson"]["text"] == source["text"]
    current = LessonKnowledgeReader(EmptySource(), after, scope=SCOPE, topic="expense", owner="demo-trainer")
    assert current.call("search_knowledge", {"query": "expense"}, current.manifest)["revoked"]
    with pytest.raises(ValueError, match="scope"):
        LessonKnowledgeReader(EmptySource(), after, scope=SCOPE.model_copy(update={"user": "other"}),
                              topic="expense", owner="demo-trainer")
    request = {"run_id": "one-run", "target": {"kind": "sandbox"}, "workflow_seed": {"project_id": "project"}}
    release = {"knowledge_provider": {"snapshot": one.manifest}}
    authorize_knowledge(release, "demo-trainer", request)
    for owner, req in [("foreign-owner", request), ("demo-trainer", {**request, "run_id": "another-run"}),
                       ("demo-trainer", {**request, "workflow_seed": {"project_id": "foreign-project"}})]:
        with pytest.raises(DomainError):
            authorize_knowledge(release, owner, req)
    reader._snapshot["lessons"]["expense"]["text"] = "mutated after admission"
    with pytest.raises(DomainError, match="differs"):
        reader.call("search_knowledge", {"query": "expense"}, reader.manifest)
    store.close()


def test_publication_receipt_corruption_does_not_become_a_new_head(tmp_path):
    store = LessonStore(tmp_path / "lessons.sqlite")
    source = event(store)
    candidate, parent = proposal(source), digest(store.snapshot(SCOPE))
    first = store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=False)
    corrupt = deepcopy(first)
    corrupt["accepted"] = False
    store.db.execute("UPDATE decisions SET body=?", (canonical(corrupt),))
    with pytest.raises(DomainError, match="receipt"):
        store.apply(SCOPE, source["id"], candidate, expected_parent=parent, governed=False)
    with pytest.raises(DomainError, match="receipt"):
        store.decision(SCOPE, source["id"])
    store.close()


def test_reopen_recovers_original_release_after_newer_publication(tmp_path):
    path = tmp_path / "lessons.sqlite"
    store = LessonStore(path)
    source = event(store)
    first = store.apply(SCOPE, source["id"], proposal(source), expected_parent=digest(store.snapshot(SCOPE)), governed=False)

    def reader(snapshot):
        return LessonKnowledgeReader(EmptySource(), snapshot, scope=SCOPE, topic="expense", owner="demo-trainer")

    release = Releases(readers={"first": reader(first["snapshot"])}).resolve("first")
    other = event(store, "replacement", "A different lesson.")
    store.apply(SCOPE, other["id"], proposal(other), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    store.close()
    reopened = LessonStore(path)
    saved = reopened.decision(SCOPE, source["id"])
    assert saved == first
    restored = Releases(readers={"first": reader(saved["snapshot"])})
    assert restored.resolve(release["id"]) == release
    assert reopened.snapshot(SCOPE) != saved["snapshot"]
    with pytest.raises(DomainError, match="this scope"):
        reopened.decision(SCOPE.model_copy(update={"user": "someone-else"}), source["id"])
    reopened.close()


def test_two_publishers_cannot_lose_updates_and_object_validation_is_not_bypassable(tmp_path):
    from pydantic import ValidationError

    path = tmp_path / "lessons.sqlite"
    first, second = LessonStore(path), LessonStore(path)
    a = event(first)
    b = event(second, "different", "An independent topic.", topic="onboarding")
    parent = digest(first.snapshot(SCOPE))
    with pytest.raises(ValidationError):
        first.apply(SCOPE, a["id"], proposal(a).model_copy(update={"references": []}),
                    expected_parent=parent, governed=False)
    first.apply(SCOPE, a["id"], proposal(a), expected_parent=parent, governed=False)
    with pytest.raises(DomainError, match="Rebase"):
        second.apply(SCOPE, b["id"], proposal(b), expected_parent=parent, governed=False)
    second.apply(SCOPE, b["id"], proposal(b), expected_parent=digest(second.snapshot(SCOPE)), governed=False)
    assert set(first.snapshot(SCOPE)["lessons"]) == {"expense", "onboarding"}
    first.close()
    second.close()
