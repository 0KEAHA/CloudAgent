"""Hosted publication/authorization checks, not learned-policy efficacy data."""
import json
from uuid import uuid4

from test_knowledge_reader import archive_file
from test_lesson_store import proposal
from test_workflow_hosted import SequenceFixture, expense_actions, submit
from test_workflow_product import criteria, seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.experience import Scope
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.lesson_store import LessonStore
from cloudagent.long_memory import EvidenceArchive
from cloudagent.serving import ThreadServer
from cloudagent.workflow_evaluation import evaluate_workflow


async def test_live_publication_pins_each_run_and_denies_foreign_access_before_sampling(tmp_path):
    settings, initial = initialize(tmp_path), seed()
    scope = Scope(tenant="org", user="operator", project=initial.project_id)
    path = tmp_path / "archive.sqlite"
    archive_file(path)
    journal = LessonStore(tmp_path / "lessons.sqlite")
    model = SequenceFixture([("search_knowledge", {"query": "expense"}), *expense_actions(initial)])
    app = create_app(tmp_path / "cloud", settings, model=model)

    def publish(name, text, **binding):
        event = journal.append_event(scope, name, "expense", text, kind="feedback")
        journal.apply(scope, name, proposal(event), expected_parent=digest(journal.snapshot(scope)), governed=False)
        reader = LessonKnowledgeReader(FrozenKnowledgeReader(EvidenceArchive(path, "history", readonly=True)),
            journal.snapshot(scope), scope=scope, topic="expense", owner=binding.pop("owner", "demo-trainer"), **binding)
        return app.state.releases.register_reader(name, reader)

    try:
        with ThreadServer(app) as server:
            client = CloudClient(f"http://127.0.0.1:{server.port}", settings["trainer_token"])
            try:
                first = publish("lesson-first", "Retain linked expenses in the requested scope.")
                second = publish("lesson-second", "Retain linked expenses; exclude other owners before grouping.")
                assert first["runtime_build"] == second["runtime_build"]
                assert first["id"] != second["id"]
                assert first["tools"] == second["tools"]
                for release, expected in [(second, "Retain linked expenses; exclude other owners before grouping."),
                                          (first, "Retain linked expenses in the requested scope.")]:
                    binding = await client.request("POST", "/v1/bindings", json={"endpoint": "http://127.0.0.1/v1",
                        "token": "fixture-only-not-a-secret", "model": "fixture", "policy_epoch": "test"})
                    identity = uuid4()
                    request = RunRequest(run_id=identity, idempotency_key=str(identity), profile="training",
                        target={"kind": "sandbox"}, binding_id=binding["binding_id"], release=release["id"],
                        prompt="Apply the scoped expense workflow. Protocol test only.", workflow_seed=initial)
                    receipt = await submit(client, request)
                    assert receipt["termination"] == "completed", receipt
                    assert evaluate_workflow(initial.model_dump(mode="json"), receipt["result"], criteria())["score"] == 1
                    assert len(receipt["knowledge_receipts"]) == 1
                    assert len(receipt["operation_receipts"]) == 3
                    doc = app.state.store.load(str(identity))
                    messages = app.state.releases.runtimes.resolve(doc["release"]).messages(doc["runtime_state"])
                    observed = next(json.loads(m["content"]) for m in messages if m["role"] == "tool")
                    assert observed["lesson"]["text"] == expected
                    assert receipt["knowledge_receipts"][0]["result_digest"] == digest(observed)
                    assert receipt["knowledge_receipts"][0]["snapshot_digest"] == digest(release["knowledge_provider"]["snapshot"])
                    assert not receipt["raw_trace_candidate"]

                foreign = publish("foreign-owner", "Private instruction.", owner="someone-else")
                for release, project in [(foreign, initial), (second, initial.model_copy(update={"project_id": "other-project"}))]:
                    identity = uuid4()
                    raw = request.model_copy(update={"run_id": identity, "idempotency_key": str(identity),
                        "release": release["id"], "workflow_seed": project}).model_dump(mode="json")
                    # Even the already consumed binding must not be reached before the access check.
                    denied = await client.http.post("/v1/runs", json=raw)
                    assert denied.status_code == 403, denied.text
                    assert denied.json()["error"]["code"] == "KNOWLEDGE_ACCESS_DENIED"
                assert len(app.state.store.list_runs("demo-trainer")) == 2
            finally:
                await client.close()
    finally:
        journal.close()
