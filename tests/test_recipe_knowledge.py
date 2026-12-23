"""Reference materialization and hosted delivery, not learned-policy efficacy."""
import asyncio
import json
from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from test_knowledge_reader import archive_file
from test_recipe_reader import bundle, publish
from test_workflow_hosted import submit
from test_workflow_product import seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, canonical, digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.device import create_device_app
from cloudagent.experience import Scope
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.lesson_store import LessonStore
from cloudagent.long_memory import EvidenceArchive
from cloudagent.recipe_contracts import RecipeReference
from cloudagent.recipe_dispatch import ConditionalRecipe, RecipeObservation, select_recipe
from cloudagent.recipe_reader import RecipeBundle, RecipeKnowledgeReader
from cloudagent.serving import ThreadServer
from cloudagent.tool_procedure import ToolProcedure, bind_procedure
from cloudagent.workflow_contracts import workflow_tools
from cloudagent.workflow_product import WorkflowProduct


def scoped_reader(path, store, scope, artifact, *, generation=None, owner="demo-user"):
    base = LessonKnowledgeReader(FrozenKnowledgeReader(EvidenceArchive(path, "history", readonly=True)),
        store.snapshot(scope), scope=scope, topic="parser", owner=owner, generation=generation)
    return RecipeKnowledgeReader(base, artifact, expected_bundle_hash=digest(artifact.model_dump()))


def test_materialization_preserves_publication_scope_and_revocation(tmp_path):
    path = tmp_path / "archive.sqlite"
    archive_file(path)
    store = LessonStore(tmp_path / "lesson.sqlite")
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    publish(store, scope, "publish", artifact.policy)
    original = scoped_reader(path, store, scope, artifact)
    readers = [original]
    try:
        result = original.call("search_knowledge", {"query": "procedure"}, original.manifest)
        assert result["recipe_bundle"] == artifact.model_dump()
        assert result["check_context"]["description"] is None
        assert original.manifest["schema"] == "recipe-knowledge/2"
        assert result["recipe_bundle_hash"] == digest(artifact.model_dump())
        assert result["knowledge_snapshot"] == digest(original.manifest)
        result["recipe_bundle"]["leaves"].clear()
        assert original.call("search_knowledge", {"query": "again"}, original.manifest)["recipe_bundle"]["leaves"]
        publish(store, scope, "revoke", artifact.policy, action="revoke")
        revoked = scoped_reader(path, store, scope, artifact)
        foreign = scoped_reader(path, store, scope.model_copy(update={"user": "other"}), artifact)
        readers.extend([revoked, foreign])
        for view in (revoked, foreign):
            assert "recipe_bundle" not in view.call("search_knowledge", {"query": "procedure"}, view.manifest)
        assert original.call("search_knowledge", {"query": "procedure"}, original.manifest)["recipe_bundle"]
        with pytest.raises(DomainError, match="reader changed"):
            original.call("search_knowledge", {"query": "procedure"}, revoked.manifest)
        assert "recipe_bundle" not in original.call("search_knowledge", {"query": 5}, original.manifest)
        assert "recipe_bundle" not in original.call("search_history", {"query": "expenses"}, original.manifest)
        alternate = artifact.policy.model_copy(update={"branches": []})
        publish(store, scope, "replacement", alternate)
        stale = scoped_reader(path, store, scope, artifact)
        readers.append(stale)
        with pytest.raises(DomainError) as error:
            stale.call("search_knowledge", {"query": "procedure"}, stale.manifest)
        assert error.value.code == "PUBLISHED_RECIPE_CHANGED"
    finally:
        for view in readers:
            view.close()
        store.close()


class RecipeConsumerFixture:
    """Protocol fixture binds only the program received over search_knowledge.

    Current arguments and observations are explicit fixture inputs, not inferred
    business decisions. No program or correct action is cached in this object.
    """

    def __init__(self):
        self.requests = []

    async def sample(self, binding, body, call_id):
        self.requests.append(deepcopy(body))
        messages = body["messages"]
        observations = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        call = None
        if not observations:
            call = {"name": "search_knowledge", "arguments": {"query": "published procedure"}}
        elif len(observations) == 1 and observations[0].get("recipe_bundle"):
            task = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
            bundle = RecipeBundle.model_validate(observations[0]["recipe_bundle"])
            observation = RecipeObservation.model_validate(task["observation"])
            selection = select_recipe(bundle.policy, observation)
            assert observation.environment_hash == bundle.environment_hash
            procedure = ToolProcedure.model_validate(bundle.leaves[selection["selected_recipe"]["recipe_hash"]])
            schema = next(t["function"]["parameters"] for t in body["tools"]
                          if t["function"]["name"] == procedure.tool)
            calls = bind_procedure(procedure, task["arguments"], tool=procedure.tool, schema_hash=digest(schema))
            assert len(calls) == 1  # This protocol fixture covers one local write per run.
            call = calls[0]
        message = {"role": "assistant", "content": "Protocol fixture ended; inspect the actual receipts."}
        if call:
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": f"fixture_{len(observations)}",
                "type": "function", "function": {"name": call["name"], "arguments": canonical(call["arguments"])}}]}
        response = {"choices": [{"message": message}]}
        return response, {"call_id": call_id, "kind": "fixture", "response_digest": digest(response),
                          "raw_trace_available": False}

    async def close(self):
        pass


async def test_new_interactive_sessions_consume_published_content_through_local_authorization(tmp_path):
    settings, initial = initialize(tmp_path), seed()
    path = tmp_path / "archive.sqlite"
    archive_file(path)
    journal_path = tmp_path / "lessons.sqlite"
    journal = LessonStore(journal_path)
    scope = Scope(tenant="org", user="operator", project=initial.project_id)
    schema = next(t["function"]["parameters"] for t in workflow_tools()
                  if t["function"]["name"] == "workflow_update")
    procedure = ToolProcedure(tool="workflow_update", schema_hash=digest(schema),
        argument_fields=["record", "expected_revision"], shared_fields=["expected_revision"],
        steps=[["record", "expected_revision"]])
    reference = RecipeReference(format=procedure.kind, recipe_hash=digest(procedure.model_dump()))
    artifact = RecipeBundle(environment_hash=digest("workflow-test/1"),
        policy=ConditionalRecipe(observer_hash=digest("explicit-protocol-fixture/1"), fallback=reference),
        leaves={reference.recipe_hash: procedure.model_dump()})
    publish(journal, scope, "published", artifact.policy)
    journal.close()
    journal = LessonStore(journal_path)
    core = WorkflowProduct(tmp_path / "local" / "project", initial)
    model = RecipeConsumerFixture()
    app = create_app(tmp_path / "cloud", settings, model=model)
    reader = scoped_reader(path, journal, scope, artifact, generation=core.generation)
    release = app.state.releases.register_reader("published-program", reader)
    dropped = []
    try:
        with ThreadServer(app) as cloud:
            settings["cloud_url"] = f"http://127.0.0.1:{cloud.port}"
            local = create_device_app(tmp_path / "local", settings, product=core)
            device = local.state.device

            def lose_reply(command, result):
                if command.capability == "workflow.update" and result.get("ok") and not dropped:
                    dropped.append(command.operation_id)
                    device.lose_next_reply = True

            device.mcp.after_execute = lose_reply
            with ThreadServer(local):
                for _ in range(100):
                    if device.connected:
                        break
                    await asyncio.sleep(.05)
                assert device.connected
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    for index, (identity, allow_write) in enumerate([("job", True), ("change", True), ("job", False)]):
                        session = await client.request("POST", "/v1/sessions", json={"release": release["id"],
                            "session_id": str(uuid4()), "device_id": settings["device_id"], "generation": core.generation})
                        run_id = uuid4()
                        args = {"record": {**next(r for r in initial.model_dump(mode="json")["records"]
                                                  if r["id"] == identity), "status": "in_progress"},
                                "expected_revision": min(index, 2)}
                        observation = RecipeObservation(input_hash=digest(args), environment_hash=artifact.environment_hash,
                            observer_hash=artifact.policy.observer_hash, values={})
                        request = RunRequest(run_id=run_id, idempotency_key=str(run_id), release=release["id"],
                            session_id=session["session_id"], profile="interactive",
                            prompt=canonical({"arguments": args, "observation": observation.model_dump()}),
                            target={"kind": "device", "device_id": settings["device_id"],
                                "generation": core.generation, "grant_id": core.grant(str(run_id), allow_write)})
                        receipt = await submit(client, request)
                        assert receipt["termination"] == "completed", receipt
                        assert not receipt["raw_trace_candidate"]
                        assert len(receipt["knowledge_receipts"]) == 1
                        doc = app.state.store.load(str(run_id))
                        messages = app.state.releases.runtimes.resolve(doc["release"]).messages(doc["runtime_state"])
                        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
                        assert results[0]["recipe_bundle"] == artifact.model_dump()
                        rendered = results[0]["execution_contract"]["ordered_calls_by_recipe"][reference.recipe_hash]
                        assert rendered == [{"tool": "workflow_update", "include_current_fields": procedure.steps[0],
                                             "omit_fields": []}]
                        assert receipt["knowledge_receipts"][0]["result_digest"] == digest(results[0])
                        assert receipt["knowledge_receipts"][0]["snapshot_digest"] == digest(reader.manifest)
                        if allow_write:
                            assert results[1]["ok"] and len(receipt["operation_receipts"]) == 1
                            if index == 0:
                                events = await client.request("GET", f"/v1/runs/{run_id}/events")
                                assert "device.awaiting_receipt" in [e["kind"] for e in events["events"]]
                        else:
                            assert results[1]["error"]["code"] == "PERMISSION_DENIED"
                        assert core.inspect()["revision"] == min(index + 1, 2)
                    assert dropped
                    assert len(core.inspect()["workflow"]["changes"]) == 2
                    first_requests = [r for r in model.requests if not any(m["role"] == "tool" for m in r["messages"])]
                    assert len(first_requests) == 3
                    assert all(len([m for m in r["messages"] if m["role"] == "user"]) == 1 for r in first_requests)
                    # Model-facing program contains field names, never these current record IDs.
                    assert "job" not in canonical(artifact.model_dump())
                    assert "change" not in canonical(artifact.model_dump())
                    foreign = scoped_reader(path, journal, scope, artifact,
                        generation=core.generation, owner="another-user")
                    denied_release = app.state.releases.register_reader("private-program", foreign)
                    count = len(model.requests)
                    raw = request.model_dump(mode="json")
                    denied_id = str(uuid4())
                    raw.update(run_id=denied_id, idempotency_key=denied_id, session_id=None,
                               release=denied_release["id"])
                    denied = await client.http.post("/v1/runs", json=raw)
                    assert denied.status_code == 403
                    assert denied.json()["error"]["code"] == "KNOWLEDGE_ACCESS_DENIED"
                    assert len(model.requests) == count

                    publish(journal, scope, "revoked", artifact.policy, action="revoke")
                    revoked = scoped_reader(path, journal, scope, artifact, generation=core.generation)
                    revoked_release = app.state.releases.register_reader("revoked-program", revoked)
                    session = await client.request("POST", "/v1/sessions", json={"release": revoked_release["id"],
                        "session_id": str(uuid4()), "device_id": settings["device_id"], "generation": core.generation})
                    revoked_id = uuid4()
                    revoked_request = request.model_copy(update={"run_id": revoked_id,
                        "idempotency_key": str(revoked_id), "release": revoked_release["id"],
                        "session_id": UUID(session["session_id"]), "target": request.target.model_copy(update={
                            "grant_id": core.grant(str(revoked_id), True)})})
                    receipt = await submit(client, revoked_request)
                    assert receipt["termination"] == "completed"
                    assert receipt["operation_receipts"] == []
                    assert len(receipt["knowledge_receipts"]) == 1
                    assert core.inspect()["revision"] == 2
                finally:
                    await client.close()
    finally:
        journal.close()
