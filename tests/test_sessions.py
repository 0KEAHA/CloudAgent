"""Conversations survive process lifetimes without inheriting execution authority."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from collections import Counter
from copy import deepcopy
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from test_end_to_end import local_headers, poll

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import digest, now
from cloudagent.config import initialize
from cloudagent.contracts import Command
from cloudagent.device import create_device_app
from cloudagent.models import fixture_response
from cloudagent.product import Product
from cloudagent.serving import ThreadServer
from cloudagent.sessions import normalize_turn
from cloudagent.tunnel import decode_body


class RecordingModel:
    def __init__(self):
        self.requests = []

    async def sample(self, binding, body, call_id):
        self.requests.append(deepcopy(body))
        reply = fixture_response(body)
        return reply, {"call_id": call_id, "kind": "protocol_fixture", "response_digest": digest(reply),
                       "policy_epoch": "fixture", "raw_trace_available": False}

    async def close(self):
        pass


async def run_local(local, settings, prompt, **kwargs):
    headers = await local_headers(local)
    response = await local.post("/api/runs", headers=headers,
                                json={"prompt": prompt, "allow_write": True, **kwargs})
    assert response.status_code == 200, response.text
    client = CloudClient(settings["cloud_url"], settings["user_token"])
    try:
        return await client.wait(response.json()["run_id"], 20)
    finally:
        await client.close()


@pytest.mark.parametrize("release", ["v1", "v3"])
async def test_completed_conversation_survives_cloud_device_and_page_restart(tmp_path, release):
    settings = initialize(tmp_path)
    model = RecordingModel()
    with ThreadServer(create_app(tmp_path / "cloud", settings, model=model)) as cloud:
        port = cloud.port
        settings["cloud_url"] = f"http://127.0.0.1:{port}"
        with ThreadServer(create_device_app(tmp_path / "local", settings)) as device:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
                headers = await local_headers(local)
                session = (await local.post("/api/sessions", headers=headers,
                    json={"release": release, "title": "HARBOR-17"})).json()
                first = await run_local(local, settings, "记住项目代号 HARBOR-17，完成地区净收入分析。")
                assert first["termination"] == "completed"
                saved = (await local.get("/api/sessions/current", headers=headers)).json()
                assert saved["version"] == 1 and saved["active_run_id"] is None
                assert saved["last_run_id"] == first["run_id"]

    # Both backend processes and the browser client are new instances.
    model2 = RecordingModel()
    with ThreadServer(create_app(tmp_path / "cloud", settings, model=model2), port=port):
        with ThreadServer(create_device_app(tmp_path / "local", settings)) as device:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
                headers = await local_headers(local)
                restored = (await local.get("/api/sessions/current", headers=headers)).json()
                assert restored["session_id"] == session["session_id"]
                assert restored["turns"][0]["prompt"].startswith("记住项目代号 HARBOR-17")
                second = await run_local(local, settings, "继续分析并另存一个视图。")
                assert second["termination"] == "completed"
                assert second["session_id"] == first["session_id"]
                actual_input = model2.requests[0]["messages"]
                assert "HARBOR-17" in json.dumps(actual_input, ensure_ascii=False)
                assert any(m["role"] == "tool" for m in actual_input)
                assert any("【执行系统记录】" in (m.get("content") or "") for m in actual_input)
                assert actual_input[-1]["content"] == "继续分析并另存一个视图。"
                state = (await local.get("/api/project", headers=headers)).json()
                assert state["revision"] == 2 and len(state["views"]) == 2
                restored = (await local.get("/api/sessions/current", headers=headers)).json()
                assert restored["version"] == 2 and len(restored["turns"]) == 2
                assert restored["release_name"] == release


async def test_device_connection_reuses_mcp_and_refreshes_without_rediscovery(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings)
    methods = []
    original = app.state.hub.call

    async def observe(device_id, request, timeout=3):
        methods.append(json.loads(decode_body(request.body))["method"])
        return await original(device_id, request, timeout)

    app.state.hub.call = observe
    with ThreadServer(app) as cloud:
        settings["cloud_url"] = f"http://127.0.0.1:{cloud.port}"
        with ThreadServer(create_device_app(tmp_path / "local", settings)) as device:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
                first = await run_local(local, settings, "第一次分析")
                second = await run_local(local, settings, "第二次分析")
                assert first["termination"] == second["termination"] == "completed"
                assert Counter(methods) == {"server/discover": 1, "tools/list": 1, "tools/call": 12}
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    await client.request("POST", "/v1/devices/desktop-1/tools/refresh")
                    assert Counter(methods)["tools/list"] == 2
                    assert Counter(methods)["server/discover"] == 1
                    # Reconnection creates a new epoch/actor. Do NOT reuse the
                    # SDK client from the previous socket or retry its call.
                    old = app.state.hub.connections["desktop-1"]
                    future = asyncio.run_coroutine_threadsafe(old.close(code=1012),
                                                              app.state.scheduler_task.get_loop())
                    await asyncio.wrap_future(future)

                    async def reconnected():
                        return (app.state.hub.connections.get("desktop-1") not in (None, old)
                                and Counter(methods)["tools/list"] >= 3)

                    await poll(reconnected)
                    third = await run_local(local, settings, "重连后的分析")
                    assert third["termination"] == "completed"
                    assert Counter(methods)["server/discover"] == 2
                    assert Counter(methods)["tools/list"] == 3
                    peer = app.state.engine.executions["device"].pool.peers["desktop-1"][1]
                    peer.catalog_at = 0  # advance beyond TTL without a wall-clock sleep
                    fourth = await run_local(local, settings, "目录到期后的分析")
                    assert fourth["termination"] == "completed"
                    assert Counter(methods)["server/discover"] == 2
                    assert Counter(methods)["tools/list"] == 4
                finally:
                    await client.close()


async def test_history_and_catalog_cache_never_reuse_previous_write_grant(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings)
    with ThreadServer(app) as cloud:
        settings["cloud_url"] = f"http://127.0.0.1:{cloud.port}"
        device_app = create_device_app(tmp_path / "local", settings)
        with ThreadServer(device_app) as device:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
                first = await run_local(local, settings, "第一次允许写入")
                denied = await run_local(local, settings, "这次只读", allow_write=False)
                assert first["termination"] == "completed"
                assert denied["termination"] == "call_budget"
                assert device_app.state.device.product.inspect()["revision"] == 1
                rows = device_app.state.device.product.db.execute(
                    "SELECT id,run_id,allow_write,revoked FROM grants ORDER BY rowid").fetchall()
                assert rows[0]["id"] != rows[1]["id"]
                assert rows[0]["revoked"] == rows[1]["revoked"] == 1
                assert rows[1]["allow_write"] == 0
                peer = app.state.engine.executions["device"].pool.peers["desktop-1"][1]
                assert peer.discoveries == peer.catalog_reads == 1


def setup_queued(client, settings):
    headers = {"Authorization": "Bearer " + settings["user_token"]}
    session = {"session_id": str(uuid4()), "device_id": "desktop-1", "generation": "generation"}
    response = client.post("/v1/sessions", headers=headers, json=session)
    assert response.status_code == 201
    run_id = str(uuid4())
    body = {"run_id": run_id, "idempotency_key": run_id, "prompt": "remember", "profile": "interactive",
            "session_id": session["session_id"], "target": {"kind": "device", "device_id": "desktop-1",
                "generation": "generation", "grant_id": "grant"}}
    assert client.post("/v1/runs", headers=headers, json=body).status_code == 201
    return headers, session, body


def test_session_serializes_turns_preserves_idempotency_and_scopes(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    with TestClient(app) as client:
        headers, session, body = setup_queued(client, settings)
        assert client.post("/v1/runs", headers=headers, json=body).status_code == 200
        other = {**body, "run_id": str(uuid4()), "idempotency_key": "other"}
        denied = client.post("/v1/runs", headers=headers, json=other)
        assert denied.status_code == 409 and denied.json()["error"]["code"] == "SESSION_BUSY"
        trainer = {"Authorization": "Bearer " + settings["trainer_token"]}
        assert client.get("/v1/sessions/"+session["session_id"], headers=trainer).status_code == 403
        forged = client.post("/v1/runs", headers=trainer, json={**other, "profile": "training",
            "target": {"kind": "sandbox"}, "binding_id": "binding"})
        assert forged.status_code == 422
        session_state = app.state.store.sessions.load(session["session_id"], "demo-user")
        assert session_state["version"] == 0 and session_state["active_run_id"] == body["run_id"]


def test_session_history_and_run_sealing_are_one_atomic_transaction(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    with TestClient(app) as client:
        _, session, body = setup_queued(client, settings)
        store = app.state.store
        run = store.load(body["run_id"])
        run.update(state="SEALED", answer="done", session_turn_messages=[{"role": "user", "content": "remember"}],
                   receipt={"termination": "completed", "raw_trace_candidate": False, "result": None})
        store.db.execute("CREATE TRIGGER fail_session_commit BEFORE UPDATE ON sessions "
            "WHEN json_extract(NEW.document,'$.active_run_id') IS NULL BEGIN SELECT RAISE(ABORT,'injected'); END")
        with pytest.raises(sqlite3.IntegrityError):
            store.save(run, "run.sealed")
        assert store.load(run["id"])["state"] == "QUEUED"
        assert store.sessions.turns(session["session_id"], "demo-user") == []
        assert store.sessions.load(session["session_id"], "demo-user")["version"] == 0
        store.db.execute("DROP TRIGGER fail_session_commit")
        store.save(run, "run.sealed")
        assert store.sessions.load(session["session_id"], "demo-user")["version"] == 1
        messages = store.sessions.messages(session["session_id"], "demo-user", limit=1)
        assert messages["cursor"] == 1
        assert len(store.sessions.messages(session["session_id"], "demo-user", after=1)["messages"]) == 1


def test_incomplete_tool_history_is_explicit_and_ids_are_namespaced():
    turn = [{"role": "user", "content": "change"}, {"role": "assistant", "content": None,
        "tool_calls": [{"id": "duplicate", "type": "function", "function": {"name": "change_commit", "arguments": "{}"}}]}]
    saved = normalize_turn("run-a", turn)
    other = normalize_turn("run-b", turn)
    assert saved[1]["tool_calls"][0]["id"] != other[1]["tool_calls"][0]["id"]
    assert saved[2]["role"] == "tool"
    assert json.loads(saved[2]["content"])["error"]["code"] == "RESULT_UNOBSERVED"
    assert turn[1]["tool_calls"][0]["id"] == "duplicate"
    repeated = deepcopy(turn)
    repeated[1]["tool_calls"] = [deepcopy(turn[1]["tool_calls"][0]) for _ in range(2)]
    repeated.extend([{"role": "tool", "tool_call_id": "duplicate", "content": "first"},
                     {"role": "tool", "tool_call_id": "duplicate", "content": "second"}])
    normalized = normalize_turn("run-c", repeated)
    ids = [call["id"] for call in normalized[1]["tool_calls"]]
    assert len(set(ids)) == 2
    assert [m["tool_call_id"] for m in normalized[2:]] == ids


def test_prior_view_requires_same_local_conversation_and_fresh_grant(tmp_path):
    product = Product(tmp_path / "project")
    try:
        grant = product.grant("first", True, session_id="conversation-a")
        base = Command(operation_id="prepare", run_id="first", generation=product.generation, grant_id=grant,
            capability="change.prepare", args={"title": "saved", "query": {}, "expected_revision": 0}, expires_at=now()+60)
        plan = product.execute(base)
        commit = base.model_copy(update={"operation_id": "commit", "capability": "change.commit",
            "args": {"plan_id": plan["plan_id"], "expected_revision": 0}})
        view = product.execute(commit)
        product.finish_local("first", grant, product.generation)
        for session, expected in [("conversation-a", True), ("conversation-b", False)]:
            run_id = str(uuid4())
            current = product.grant(run_id, True, session_id=session)
            export = base.model_copy(update={"operation_id": "export_"+session, "run_id": run_id,
                "grant_id": current, "capability": "report.export",
                "args": {"view_id": view["view_id"], "expected_revision": 1}})
            result = product.execute(export)
            assert result["ok"] is expected
            if not expected:
                assert result["error"]["code"] == "VIEW_NOT_FOUND"
    finally:
        product.close()


async def test_pending_session_creation_retries_same_identity_and_missing_confirmed_session_is_explicit(tmp_path):
    from cloudagent.device import Device

    settings = initialize(tmp_path)
    device = Device(tmp_path / 'local', settings)
    calls, saved = [], {}

    async def request(method, path, **kwargs):
        calls.append((method, path, kwargs.get('json')))
        if method == 'POST':
            saved.update(kwargs['json'])
            if len([c for c in calls if c[0] == 'POST']) == 1:
                raise httpx.ReadTimeout('response lost after commit')
            return saved
        if not saved:
            response = httpx.Response(404, request=httpx.Request(method, 'http://cloud'+path))
            raise httpx.HTTPStatusError('missing', request=response.request, response=response)
        return saved

    device.cloud.request = request
    try:
        with pytest.raises(httpx.ReadTimeout):
            await device.new_session('remember')
        pending = device.selection()['create_request']
        saved.clear()  # request may also have failed before the cloud commit
        restored = await device.current_session()
        assert calls[-2][2] == pending
        assert restored['session_id'] == pending['session_id']
        assert 'create_request' not in device.selection()
        saved.clear()
        with pytest.raises(httpx.HTTPStatusError):
            await device.current_session()
        assert device.selection()['session_id'] == pending['session_id']
        assert len([c for c in calls if c[0] == 'POST']) == 2
    finally:
        await device.cloud.close()
        device.product.close()


def test_session_allows_compatible_release_upgrade_and_rejects_schema_change(tmp_path):
    from cloudagent.common import DomainError

    settings = initialize(tmp_path)
    app = create_app(tmp_path / 'cloud', settings, run_scheduler=False)
    with TestClient(app) as client:
        headers, session, body = setup_queued(client, settings)
        store = app.state.store
        run = store.load(body['run_id'])
        run.update(state='SEALED', answer='previous answer',
                   session_turn_messages=[{'role': 'user', 'content': 'remember'},
                                          {'role': 'assistant', 'content': 'previous answer'}],
                   receipt={'termination': 'completed', 'raw_trace_candidate': False, 'result': None})
        store.save(run, 'run.sealed')
        new = {**body, 'run_id': str(uuid4()), 'idempotency_key': 'next', 'release': 'v3'}
        response = client.post('/v1/runs', headers=headers, json=new)
        assert response.status_code == 201, response.text
        loaded = store.load(new['run_id'])
        runtime = app.state.releases.runtimes.resolve(loaded['release'])
        assert any(m.get('content') == 'previous answer' for m in runtime.messages(loaded['runtime_state']))
        assert loaded['release']['name'] == 'v3'
        loaded.update(state='SEALED', answer='next', session_turn_messages=[{'role': 'user', 'content': 'next'}],
                      receipt={'termination': 'completed', 'raw_trace_candidate': False, 'result': None})
        store.save(loaded, 'run.sealed')
        broken = {**loaded, 'id': str(uuid4()), 'session_version': 2,
                  'release': {**loaded['release'], 'product_schema': 999}}
        with pytest.raises(DomainError, match='migration'):
            store.create(broken, {**new, 'idempotency_key': 'broken'})
        assert store.sessions.load(session['session_id'], 'demo-user')['active_run_id'] is None
