"""HTTP/device completion -> background learning -> next session consumption.

Actions are explicit fixtures. This proves service integration, not agent value.
"""
import asyncio
import json
from uuid import uuid4

from test_knowledge_reader import archive_file
from test_lesson_deployment import connected, program, source_at
from test_recipe_knowledge import RecipeConsumerFixture
from test_workflow_hosted import SequenceFixture, submit
from test_workflow_product import seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import canonical, digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.device import create_device_app
from cloudagent.experience import Scope
from cloudagent.lesson_store import LessonStore
from cloudagent.recipe_contracts import RecipeCheckDescription, RecipeReference
from cloudagent.recipe_dispatch import RecipeObservation
from cloudagent.recipe_scope import ScopeExample
from cloudagent.run_feedback import RunFeedbackSubscription
from cloudagent.serving import ThreadServer
from cloudagent.workflow_product import WorkflowProduct


async def test_actual_device_completion_activates_next_session_experience(tmp_path):
    settings, initial = initialize(tmp_path), seed()
    archive_file(tmp_path / "archive.sqlite")
    journal = LessonStore(tmp_path / "lessons.sqlite")
    core = WorkflowProduct(tmp_path / "local/project", initial)
    artifact = program("workflow_update")
    leaf = next(iter(artifact.leaves.values()))
    source = source_at(tmp_path, journal, Scope(tenant="org", user="operator", project=initial.project_id),
                       artifact.environment_hash, core.generation)
    task = next(r for r in initial.model_dump(mode="json")["records"] if r["id"] == "job")
    arguments = {"record": {**task, "status": "in_progress"}, "expected_revision": 0}
    first_id = str(uuid4())
    check = digest("fixture verifies one requested record update/1")
    observation = RecipeObservation(input_hash=digest(arguments), environment_hash=artifact.environment_hash,
        observer_hash=digest("fixture-update/1"), values={"tool": "workflow_update"})

    def observe(run):
        if run["id"] != first_id:
            return None  # This test adapter admits only its explicit fixture contract.
        snapshot = run["receipt"]["result"]["snapshot"]
        assert snapshot["workflow"]["project_id"] == source.scope.project
        rows = snapshot["workflow"]["records"]
        assert next(r for r in rows if r["id"] == "job") == arguments["record"]
        assert snapshot["revision"] == 1 and len(run["operation_receipts"]) == 1
        return [ScopeExample(recipe=RecipeReference(format=leaf["kind"], recipe_hash=digest(leaf)),
            check_contract_hash=check, observation=observation,
            execution_evidence_hash=digest(run["receipt"]), outcome="passed")]

    def verify(run, row):
        assert observe(run) == [row]

    sub = RunFeedbackSubscription(source, leaf, ["tool"],
        RecipeCheckDescription(contract_hash=check, assertions=["Explicit fixture record was updated"],
            not_established=["General business success", "Other tasks"]), digest("fixture-adapter/1"), observe, verify)
    app = create_app(tmp_path / "cloud", settings, model=SequenceFixture([("workflow_update", arguments)]),
        lesson_sources={"live-experience": source}, feedback_subscriptions={"updates": sub})
    old = app.state.releases.resolve("live-experience")
    try:
        with ThreadServer(app) as server:
            settings["cloud_url"] = f"http://127.0.0.1:{server.port}"
            local = create_device_app(tmp_path / "local", settings, product=core)
            with ThreadServer(local):
                await connected(local.state.device)
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    first = RunRequest(run_id=first_id, idempotency_key=first_id, release="workflow",
                        profile="interactive", prompt="Fixture: update job to in_progress.",
                        target={"kind": "device", "device_id": settings["device_id"], "generation": core.generation,
                                "grant_id": core.grant(first_id, True)})
                    receipt = await submit(client, first)
                    assert receipt["termination"] == "completed"
                    for _ in range(100):
                        activation = await client.request("GET", f"/v1/runs/{first_id}/experience-feedback")
                        if activation["subscriptions"]["updates"]["state"] == "published":
                            break
                        await asyncio.sleep(.02)
                    assert activation["subscriptions"]["updates"] == {"state": "published", "action": "upsert", "version": 1}
                    foreign = await client.http.get(f"/v1/runs/{first_id}/experience-feedback",
                        headers={"Authorization": "Bearer " + settings["trainer_token"]})
                    assert foreign.status_code == 404
                    assert journal.snapshot(source.scope)["version"] == 1
                    worker = app.state.feedback_workers["updates"]
                    assert worker.last_error is None
                    new = app.state.releases.resolve("live-experience")
                    assert new["id"] != old["id"]
                    old_reader = app.state.releases.readers[old["knowledge_provider"]["key"]]
                    assert "recipe_bundle" not in old_reader.call("search_knowledge", {"query": "x"}, old_reader.manifest)
                    # The next protocol fixture can act only on the program
                    # fetched from the newly published experience release.
                    model = RecipeConsumerFixture()
                    app.state.engine.model = model
                    second_id = str(uuid4())
                    next_args = {**arguments, "expected_revision": 1}
                    second = RunRequest(run_id=second_id, idempotency_key=second_id, release="live-experience",
                        profile="interactive", prompt=canonical({"arguments": next_args,
                            "observation": observation.model_copy(update={"input_hash": digest(next_args)}).model_dump()}),
                        target={"kind": "device", "device_id": settings["device_id"], "generation": core.generation,
                                "grant_id": core.grant(second_id, True)})
                    consumed = await submit(client, second)
                    assert consumed["termination"] == "completed" and len(consumed["operation_receipts"]) == 1
                    assert consumed["release_id"] == new["id"]
                    bodies = [json.loads(m["content"]) for q in model.requests for m in q["messages"] if m["role"] == "tool"]
                    assert any("recipe_bundle" in b for b in bodies)
                finally:
                    await client.close()
    finally:
        journal.close()
