import asyncio
import json
import sqlite3
from uuid import uuid4

import pytest
from test_long_memory import chunk
from test_workflow_hosted import SequenceFixture, expense_actions, submit
from test_workflow_product import criteria, seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, canonical, digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.long_memory import EvidenceArchive
from cloudagent.memory_capsules import CapsuleStore
from cloudagent.runtime import Releases
from cloudagent.serving import ThreadServer
from cloudagent.workflow_evaluation import evaluate_workflow


def archive_file(path):
    archive = EvidenceArchive(path)
    archive.db.execute("PRAGMA journal_mode=WAL")
    archive.populate([chunk("observed", 0, "Expense policy: retain linked expenses.")], "history")
    archive.close()


def test_read_snapshot_survives_source_update_and_restart_requires_new_release(tmp_path):
    path = tmp_path / "archive.sqlite"
    archive_file(path)
    reader = FrozenKnowledgeReader(EvidenceArchive(path, "history", readonly=True))
    old_manifest = reader.manifest
    release = Releases(readers={"workflow-raw": reader}).resolve("workflow-raw")
    args = {"query": "expenses", "match_all": True}
    first = reader.call("search_history", args, old_manifest)
    with pytest.raises(sqlite3.OperationalError):
        reader.archive.db.execute("DELETE FROM chunks")
    writer = sqlite3.connect(path)
    body = "Expense policy: retain oldest expenses."
    with writer:
        writer.execute("UPDATE chunks SET body=?,hash=?", (body, digest(body)))
        writer.execute("UPDATE search SET body=?", (body,))
    writer.close()
    # A running deployment keeps its original transaction, not latest contents.
    assert reader.call("search_history", args, old_manifest) == first
    reader.close()
    reopened = FrozenKnowledgeReader(EvidenceArchive(path, "history", readonly=True))
    with pytest.raises(DomainError, match="changed"):
        reopened.call("search_history", args, old_manifest)
    new_releases = Releases(readers={"workflow-raw": reopened})
    assert new_releases.resolve("workflow-raw")["id"] != release["id"]
    with pytest.raises(DomainError, match="does not serve"):
        new_releases.resolve(release["id"])
    reopened.close()


def test_reader_refuses_unpinned_or_tampered_memory_materialization(tmp_path):
    source = tmp_path / "archive.sqlite"
    archive_file(source)
    writable = EvidenceArchive(source, "history")
    with pytest.raises(ValueError, match="read-only"):
        FrozenKnowledgeReader(writable)
    writable.close()
    path = tmp_path / "memory.sqlite"
    memory = CapsuleStore(path, "history")
    note = {"id": "one", "source_sequence": 0, "statement": "retain linked expenses", "evidence": []}
    memory.publish("batch", "request", "response", [note], [])
    memory.db.execute("UPDATE notes SET body=?", (canonical({**note, "statement": "delete all expenses"}),))
    memory.db.commit()
    memory.close()
    raw = EvidenceArchive(source, "history", readonly=True)
    frozen_memory = CapsuleStore(path, "history", readonly=True)
    with pytest.raises(ValueError, match="materialization"):
        FrozenKnowledgeReader(raw, frozen_memory)
    raw.close()
    frozen_memory.close()


def test_same_deployed_search_contract_returns_real_content_in_both_arms(tmp_path):
    source = tmp_path / "archive.sqlite"
    archive_file(source)
    path = tmp_path / "memory.sqlite"
    memory = CapsuleStore(path, "history")
    memory.publish("batch", "request", "response", [{"id": "one", "source_sequence": 0,
        "statement": "retain linked expenses", "evidence": [{"source_id": "observed:0:0",
        "quote": "retain linked expenses"}]}], [])
    memory.close()
    raw = FrozenKnowledgeReader(EvidenceArchive(source, "history", readonly=True))
    summary = FrozenKnowledgeReader(EvidenceArchive(source, "history", readonly=True),
                                     CapsuleStore(path, "history", readonly=True))
    assert raw.tools == summary.tools
    for reader, representation in [(raw, "original"), (summary, "summary")]:
        result = reader.call("search_knowledge", {"query": "expenses"}, reader.manifest)
        assert result["ok"] and result["chunks"] and result["representation"] == representation
        original = reader.call("read_state", {"trajectory_id": "observed", "state_index": 0, "page": 0}, reader.manifest)
        assert original["chunks"][0]["text"] == "Expense policy: retain linked expenses."
        assert original["representation"] == "original"
        reader.close()


async def test_hosted_cloud_read_is_separate_from_local_write_ledger(tmp_path):
    settings = initialize(tmp_path)
    path = tmp_path / "archive.sqlite"
    archive_file(path)
    reader = FrozenKnowledgeReader(EvidenceArchive(path, "history", readonly=True))
    initial = seed()
    actions = [("search_history", {"query": "expenses", "match_all": True}), *expense_actions(initial)]
    app = create_app(tmp_path / "cloud", settings, model=SequenceFixture(actions),
                     readers={"workflow-raw": reader})
    with ThreadServer(app) as server:
        client = CloudClient(f"http://127.0.0.1:{server.port}", settings["trainer_token"])
        try:
            binding = await client.request("POST", "/v1/bindings", json={"endpoint": "http://127.0.0.1/v1",
                "token": "fixture-only-not-a-secret", "model": "fixture", "policy_epoch": "test"})
            identity = uuid4()
            request = RunRequest(run_id=identity, idempotency_key=str(identity), profile="training",
                target={"kind": "sandbox"}, binding_id=binding["binding_id"], release="workflow-raw",
                prompt="Read the history and perform the scoped expense cleanup.", workflow_seed=initial)
            receipt = await submit(client, request)
            assert receipt["termination"] == "completed", receipt
            assert len(receipt["knowledge_receipts"]) == 1
            assert len(receipt["operation_receipts"]) == 3
            assert evaluate_workflow(initial.model_dump(mode="json"), receipt["result"], criteria())["score"] == 1
            doc = app.state.store.load(str(identity))
            messages = app.state.releases.runtimes.resolve(doc["release"]).messages(doc["runtime_state"])
            read = next(json.loads(m["content"]) for m in messages if m["role"] == "tool")
            assert read["chunks"][0]["text"] == "Expense policy: retain linked expenses."
            assert receipt["knowledge_receipts"][0]["result_digest"] == digest(read)
            assert receipt["knowledge_receipts"][0]["snapshot_digest"] == digest(reader.manifest)
            assert not receipt["raw_trace_candidate"]
        finally:
            await client.close()


async def test_uncheckpointed_read_replays_without_duplicate_observation(tmp_path, monkeypatch):
    settings = initialize(tmp_path)
    path = tmp_path / "archive.sqlite"
    archive_file(path)
    reader = FrozenKnowledgeReader(EvidenceArchive(path, "history", readonly=True))
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False,
                     readers={"workflow-raw": reader})
    store, engine = app.state.store, app.state.engine
    release = app.state.releases.resolve("workflow-raw")
    runtime = app.state.releases.runtimes.resolve(release)
    call = {"id": "read-1", "type": "function", "function": {"name": "search_history",
            "arguments": canonical({"query": "expenses", "match_all": True})}}
    state = runtime.initial("Find historical expense policy.", release)
    state = runtime.accept_model(state, {"choices": [{"message": {
        "role": "assistant", "content": None, "tool_calls": [call]}}]})
    doc = {"id": "read-recovery", "owner": "test", "release": release,
           "request": {"profile": "training"}, "runtime_state": state, "state": "RUNNING", "pending": {}}
    store.create(doc, {"idempotency_key": "read-recovery", "profile": "training"})
    original = store.save

    def interrupted(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(store, "save", interrupted)
    with pytest.raises(asyncio.CancelledError):
        await engine.tool_step(store.load(doc["id"]), runtime, call)
    recovered = store.load(doc["id"])
    assert not recovered.get("knowledge_receipts")
    assert runtime.next(recovered["runtime_state"], release, 100).call == call
    monkeypatch.setattr(store, "save", original)
    await engine.tool_step(recovered, runtime, call)
    saved = store.load(doc["id"])
    assert len(saved["knowledge_receipts"]) == 1
    assert len([m for m in runtime.messages(saved["runtime_state"]) if m["role"] == "tool"]) == 1
    assert not saved.get("operation_receipts")
    await engine.close()
    store.close()
