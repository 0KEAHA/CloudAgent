from uuid import uuid4

from fastapi.testclient import TestClient

from cloudagent.cloud import create_app
from cloudagent.common import now
from cloudagent.config import initialize


def new_training_run(client, token, binding_id):
    run_id = str(uuid4())
    return client.post("/v1/runs", headers={"Authorization": "Bearer " + token}, json={
        "run_id": run_id, "idempotency_key": run_id, "prompt": "test", "profile": "training",
        "target": {"kind": "sandbox"}, "binding_id": binding_id})


def test_episode_binding_cannot_be_shared_between_independent_runs(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer " + settings["trainer_token"]}
        binding = client.post("/v1/bindings", headers=headers, json={"endpoint": "http://127.0.0.1:12345/v1",
            "token": "ephemeral-test-token", "model": "test", "policy_epoch": "1"}).json()["binding_id"]
        assert new_training_run(client, settings["trainer_token"], binding).status_code == 201
        duplicate = new_training_run(client, settings["trainer_token"], binding)
        assert duplicate.status_code == 409
        assert duplicate.json()["error"]["code"] == "BINDING_ALREADY_USED"


async def test_unknown_model_request_on_restart_is_not_resampled(tmp_path, monkeypatch):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    engine, store = app.state.engine, app.state.store
    # Direct control-store setup models the durable boundary immediately before a
    # process dies during inference; no synthetic model answer is fabricated.
    run_id = str(uuid4())
    manifest = app.state.releases.resolve("stable")
    request = {"idempotency_key": run_id, "profile": "training", "orders": None,
               "execution_seconds": 60, "max_calls": 12}
    doc = {"id": run_id, "owner": "demo-trainer", "request": request, "release": manifest,
           "target": {"kind": "sandbox"}, "state": "RUNNING", "call_count": 1,
           "operation_count": 0, "model_receipts": [], "history": [], "tool_queue": [],
           "pending": {"kind": "model", "id": "uncertain-call"}, "started_at": None,
           "deadline": now()+60, "created_at": now()}
    core = engine.executions["sandbox"].product(doc)
    doc["started_at"] = now()
    doc["target"].update(generation=core.generation, grant_id=core.grant(run_id, True))
    store.create(doc, request)

    async def forbidden(*args, **kwargs):
        raise AssertionError("An uncertain generation must never be replaced by a new one")

    monkeypatch.setattr(engine.model, "sample", forbidden)
    try:
        engine.recover()
        await engine.drive(run_id)
        result = store.load(run_id)
        assert result["state"] == "SEALED"
        assert result["receipt"]["error"] == "UNCERTAIN_MODEL_AFTER_RESTART"
        assert not result["receipt"]["raw_trace_candidate"]
        assert not result["receipt"]["call_set_complete"]
    finally:
        await engine.close()
        store.close()
