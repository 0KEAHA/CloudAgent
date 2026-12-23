import asyncio
import json
import re
from uuid import uuid4

import httpx
import pytest

from cloudagent.bridge import fixture_app
from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError
from cloudagent.config import initialize
from cloudagent.contracts import DEFAULT_PROMPT
from cloudagent.device import create_device_app
from cloudagent.evaluation import evaluate
from cloudagent.serving import ThreadServer
from cloudagent.training import remote_episode


@pytest.fixture
def hosted(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings)
    with ThreadServer(app) as server:
        settings["cloud_url"] = f"http://127.0.0.1:{server.port}"
        yield settings, app, tmp_path


async def local_headers(client):
    html = (await client.get("/")).text
    token = re.search(r'name="local-token" content="([^"]+)"', html)[1]
    return {"X-Local-Token": token}


async def poll(predicate, timeout=15):
    for _ in range(int(timeout * 20)):
        result = await predicate()
        if result:
            return result
        await asyncio.sleep(0.05)
    raise TimeoutError("Predicate did not become true")


async def test_local_real_effect_survives_lost_commit_ack(hosted):
    settings, app, directory = hosted
    device_app = create_device_app(directory / "local", settings, drop_commit_ack_once=True)
    with ThreadServer(device_app) as device:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
            headers = await local_headers(local)
            r = await local.post("/api/runs", headers=headers, json={"prompt": DEFAULT_PROMPT, "allow_write": True})
            assert r.status_code == 200, r.text
            run_id = r.json()["run_id"]
            cloud = CloudClient(settings["cloud_url"], settings["user_token"])
            try:
                final = await cloud.wait(run_id, 20)
                assert final["receipt"]["termination"] == "completed"
                assert final["receipt"]["call_set_complete"]
                assert not final["receipt"]["raw_trace_candidate"]
                state = (await local.get("/api/project", headers=headers)).json()
                assert state["fault_injected"]
                assert state["revision"] == 1
                assert len(state["views"]) == 1
                assert len(state["reports"]) == 1
                assert evaluate(final["receipt"])["reward"] == 1
                events = await cloud.request("GET", f"/v1/runs/{run_id}/events")
                assert events["cursor"] == final["receipt"]["event_cursor"]
                assert "device.awaiting_receipt" in [e["kind"] for e in events["events"]]
                # Raw order IDs occur only on the local UI surface, not cloud observations.
                assert '"order_id"' not in json.dumps(events, ensure_ascii=False)
                tail = await cloud.request("GET", f"/v1/runs/{run_id}/events", params={"after": events["cursor"]})
                assert tail["events"] == []
            finally:
                await cloud.close()


@pytest.mark.parametrize("variant,expected", [("good", 1), ("wrong_metric", 0), ("malformed_once", 1)])
async def test_hosted_training_adapter_with_external_evaluation(hosted, variant, expected):
    settings, app, directory = hosted
    config = {"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"]}
    with ThreadServer(fixture_app(variant)) as upstream:
        receipt = await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=directory / "episode",
            upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="fixture-only-token",
            model="fixture", max_calls=12, max_tokens=1024, policy_epoch="test-fixture", allow_fixture=True)
    assert evaluate(receipt)["reward"] == expected
    assert receipt["call_set_complete"]
    assert not receipt["raw_trace_candidate"]
    manifest = json.loads((directory / "episode" / "sampling-manifest.json").read_text())
    assert manifest["sealed"]
    assert not manifest["raw_trace_complete"]
    if variant == "malformed_once":
        events = app.state.store.events(receipt["run_id"])
        assert any(e["data"].get("error") == "INVALID_ARGUMENTS" for e in events)


async def test_group_larger_than_capacity_finishes_in_waves(hosted):
    settings, app, directory = hosted
    config = {"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"]}
    with ThreadServer(fixture_app()) as upstream:
        async def sample(index):
            return await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=directory / f"episode-{index}",
                upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="fixture-only-token",
                model="fixture", max_calls=12, max_tokens=1024, policy_epoch="same-fixture-epoch", allow_fixture=True)
        receipts = await asyncio.gather(*(sample(i) for i in range(4)))
    assert app.state.engine.slots["training"] == 2
    assert len({r["result"]["snapshot"]["generation"] for r in receipts}) == 4
    assert all(evaluate(r)["reward"] == 1 for r in receipts)
    assert all(r["result"]["snapshot"]["revision"] == 1 for r in receipts)


async def test_action_budget_is_valid_low_reward_not_infrastructure_error(hosted):
    settings, app, directory = hosted
    config = {"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"]}
    with ThreadServer(fixture_app()) as upstream:
        receipt = await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=directory / "short",
            upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="fixture-only-token",
            model="fixture", max_calls=1, max_tokens=1024, policy_epoch="fixture", allow_fixture=True)
    assert receipt["termination"] == "call_budget"
    assert evaluate(receipt)["reward"] == 0


async def test_real_training_entry_rejects_fixture_sampling(hosted):
    settings, app, directory = hosted
    config = {"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"],
              "release": app.state.releases.resolve("v1")["id"]}
    with ThreadServer(fixture_app()) as upstream:
        with pytest.raises(DomainError) as rejected:
            await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=directory / "not-training",
                upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="fixture-only-token",
                model="fixture", max_calls=12, max_tokens=1024, policy_epoch="fixture", allow_fixture=False)
        assert rejected.value.code == "TRACE_SET_MISMATCH"
        saved = json.loads((directory / "not-training" / "cloudagent-result.json").read_text())
        assert saved["error"] == "MODEL_UNAVAILABLE_OR_UNCERTAIN"


async def test_auth_idempotency_scope_and_release_pinning(hosted):
    settings, app, directory = hosted
    user = CloudClient(settings["cloud_url"], settings["user_token"])
    trainer = CloudClient(settings["cloud_url"], settings["trainer_token"])
    admin = CloudClient(settings["cloud_url"], settings["admin_token"])
    try:
        run_id = str(uuid4())
        body = {"run_id": run_id, "idempotency_key": run_id, "prompt": "test", "profile": "interactive",
                "target": {"kind": "device", "device_id": settings["device_id"], "generation": "g", "grant_id": "grant"}}
        first = await user.create(body)
        await admin.request("POST", "/v1/releases/stable/v2")
        retry = await user.create(body)
        assert retry["release_id"] == first["release_id"]
        assert app.state.store.load(run_id)["release"]["name"] == "v1"
        app.state.releases.aliases["stable"] = "temporarily-unavailable"
        assert (await user.create(body))["release_id"] == first["release_id"]
        app.state.releases.aliases["stable"] = app.state.releases.aliases["v2"]
        with pytest.raises(httpx.HTTPStatusError) as bad:
            await user.create({**body, "prompt": "different"})
        assert bad.value.response.status_code == 409
        with pytest.raises(httpx.HTTPStatusError) as denied:
            await trainer.request("GET", f"/v1/runs/{run_id}")
        assert denied.value.response.status_code == 404
        with pytest.raises(httpx.HTTPStatusError) as role:
            await trainer.create({**body, "run_id": str(uuid4()), "idempotency_key": str(uuid4())})
        assert role.value.response.status_code == 403
        public = await user.request("GET", "/v1/releases")
        assert "system_prompt" not in json.dumps(public)
    finally:
        await user.close()
        await trainer.close()
        await admin.close()


async def test_local_browser_origin_and_nonce_are_checked(hosted):
    settings, app, directory = hosted
    with ThreadServer(create_device_app(directory / "local", settings)) as device:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as client:
            assert (await client.get("/api/project")).status_code == 403
            headers = await local_headers(client)
            assert (await client.get("/api/project", headers=headers)).status_code == 200
            assert (await client.post("/api/runs", headers={**headers, "Origin": "https://attacker.example"}, json={})).status_code == 403
            assert (await client.get("/", headers={"Host": "attacker.example"})).status_code == 403


async def test_training_reward_revalidates_synthetic_raw_journal_and_submitted_identity(hosted):
    """Synthetic tokens exercise evidence plumbing, NOT an actual learned policy."""
    import sqlite3

    from fastapi import FastAPI, Request

    from cloudagent.common import canonical
    from cloudagent.evaluation import lightning_reward
    from cloudagent.models import fixture_response

    settings, app, directory = hosted
    upstream_app = FastAPI()

    @upstream_app.post("/v1/chat/completions")
    async def generate(request: Request):
        raw = fixture_response(await request.json())
        raw.pop("fixture")
        raw["prompt_token_ids"] = [101, 102]
        raw["choices"][0].update(token_ids=[103, 104], logprobs={"content": [{"logprob": -.4}, {"logprob": -.7}]})
        return raw

    config = {"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"],
              "release": app.state.releases.resolve("v3")["id"]}
    workspace = directory / "synthetic-raw"
    with ThreadServer(upstream_app) as upstream:
        receipt = await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=workspace,
            upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="synthetic-token",
            model="test-model", max_calls=12, max_tokens=1024, policy_epoch="synthetic-test-only")
    assert receipt["runtime_id"] == "transcript/1"
    assert lightning_reward({"workspace": str(workspace)})["reward"] == 1
    # A recomputed final snapshot digest cannot launder a different submitted run.
    submitted_path = workspace / "cloudagent-run.json"
    submitted = json.loads(submitted_path.read_text())
    submitted_path.write_text(canonical({**submitted, "release_id": "wrong"}))
    with pytest.raises(DomainError) as rejected:
        lightning_reward({"workspace": str(workspace)})
    assert rejected.value.code == "RUN_RECEIPT_MISMATCH"
    submitted_path.write_text(canonical(submitted))
    # Corrupt raw evidence AFTER successful sealing, leaving receipts untouched.
    db = sqlite3.connect(workspace / "sampling.sqlite")
    try:
        call_id, body = db.execute("SELECT id,response FROM samples ORDER BY rowid LIMIT 1").fetchone()
        raw = json.loads(body)
        raw["choices"][0]["token_ids"] = [999, 999]
        db.execute("UPDATE samples SET response=? WHERE id=?", (canonical(raw), call_id))
        db.commit()
    finally:
        db.close()
    with pytest.raises(DomainError) as rejected:
        lightning_reward({"workspace": str(workspace)})
    assert rejected.value.code == "TRACE_JOURNAL_CORRUPT"


async def test_lost_create_response_cancels_while_bridge_is_still_listening(hosted, monkeypatch):
    from urllib.parse import urlsplit
    settings, app, directory = hosted
    original_create, original_request = CloudClient.create, CloudClient.request
    attempted = []
    cleanup_connected = []

    async def lose_response(self, body):
        result = await original_create(self, body)
        attempted.append(result["run_id"])
        raise TimeoutError("Injected lost create response after durable admission")

    async def observe_cancel(self, method, path, **kwargs):
        if path.endswith("/cancel"):
            doc = app.state.store.load(attempted[0])
            binding = app.state.store.binding(doc["binding_id"], doc["owner"])
            url = urlsplit(binding["endpoint"])
            reader, writer = await asyncio.open_connection(url.hostname, url.port)
            cleanup_connected.append(True)
            writer.close()
            await writer.wait_closed()
        return await original_request(self, method, path, **kwargs)

    monkeypatch.setattr(CloudClient, "create", lose_response)
    monkeypatch.setattr(CloudClient, "request", observe_cancel)
    with ThreadServer(fixture_app()) as upstream:
        with pytest.raises(TimeoutError, match="lost create"):
            await remote_episode({"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"]},
                prompt=DEFAULT_PROMPT, workspace=directory / "ambiguous-create",
                upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="fixture-token",
                model="fixture", max_calls=12, max_tokens=1024, policy_epoch="fixture", allow_fixture=True)
    assert cleanup_connected == [True]
    assert app.state.store.load(attempted[0])["cancel_requested"]


async def test_training_rejects_floating_release_before_starting_an_attempt(tmp_path):
    with pytest.raises(DomainError) as rejected:
        await remote_episode({"release": "stable"}, prompt="task", workspace=tmp_path,
            upstream="http://unused/v1", upstream_token="unused", model="unused",
            max_calls=1, max_tokens=32, policy_epoch="unused")
    assert rejected.value.code == "IMMUTABLE_RELEASE_REQUIRED"
    assert not (tmp_path / "sampling.sqlite").exists()


async def test_attempt_workspace_cannot_silently_start_another_run(tmp_path):
    (tmp_path / "cloudagent-run.json").write_text('{"run_id":"existing"}')
    with pytest.raises(DomainError) as rejected:
        await remote_episode({}, prompt="task", workspace=tmp_path,
            upstream="http://unused/v1", upstream_token="unused", model="unused",
            max_calls=1, max_tokens=32, policy_epoch="unused", allow_fixture=True)
    assert rejected.value.code == "ATTEMPT_WORKSPACE_REUSED"
