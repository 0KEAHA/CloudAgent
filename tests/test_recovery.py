import json
import os
import subprocess
import sys

import httpx
import pytest
from test_end_to_end import local_headers, poll

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, now
from cloudagent.config import initialize
from cloudagent.contracts import DEFAULT_PROMPT, Command
from cloudagent.device import create_device_app
from cloudagent.models import validate_endpoint
from cloudagent.product import Product
from cloudagent.serving import ThreadServer


def test_process_death_between_sql_effect_and_receipt_rolls_back(tmp_path):
    product = Product(tmp_path / "project")
    grant = product.grant("run", True)
    plan_cmd = Command(operation_id="plan-op", run_id="run", generation=product.generation, grant_id=grant,
                       capability="change.prepare", args={"title": "test", "query": {}, "expected_revision": 0}, expires_at=now()+60)
    plan = product.execute(plan_cmd)
    commit = plan_cmd.model_copy(update={"operation_id": "commit-op", "capability": "change.commit",
                                        "args": {"plan_id": plan["plan_id"], "expected_revision": 0}})
    code = """
import json,os,sys
from pathlib import Path
from cloudagent.product import Product
from cloudagent.contracts import Command
p=Product(Path(sys.argv[1]))
original=p._dispatch
def die(command):
    result=original(command)
    os._exit(17)
p._dispatch=die
p.execute(Command.model_validate(json.load(sys.stdin)))
"""
    completed = subprocess.run([sys.executable, "-c", code, str(product.directory)],
                               input=commit.model_dump_json(), text=True, capture_output=True, timeout=10)
    assert completed.returncode == 17, completed.stderr
    assert product.inspect()["revision"] == 0
    assert product.inspect()["views"] == []
    assert product.execute(commit)["ok"]
    assert product.inspect()["revision"] == 1
    product.close()


async def test_cloud_restart_resends_same_pending_operation(tmp_path):
    settings = initialize(tmp_path)
    cloud = ThreadServer(create_app(tmp_path / "cloud", settings))
    cloud.__enter__()
    port = cloud.port
    settings["cloud_url"] = f"http://127.0.0.1:{port}"
    device_app = create_device_app(tmp_path / "local", settings, drop_commit_ack_once=True)
    replacement = None
    try:
        with ThreadServer(device_app) as device:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
                headers = await local_headers(local)
                run_id = (await local.post("/api/runs", headers=headers, json={"prompt": DEFAULT_PROMPT, "allow_write": True})).json()["run_id"]

                async def committed():
                    state = (await local.get("/api/project", headers=headers)).json()
                    return state["revision"] == 1 and state["fault_injected"]

                await poll(committed)
                # Restart while cloud is awaiting the deliberately lost ack.
                cloud.close()
                replacement = ThreadServer(create_app(tmp_path / "cloud", settings), port=port)
                replacement.__enter__()
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    final = await client.wait(run_id, 20)
                    assert final["receipt"]["termination"] == "completed"
                    assert len(final["receipt"]["result"]["snapshot"]["views"]) == 1
                    events = await client.request("GET", f"/v1/runs/{run_id}/events")
                    assert any(e["kind"] == "run.recovery_pending_operation" for e in events["events"])
                    session = await client.request("GET", f"/v1/sessions/{final['session_id']}")
                    assert session["version"] == 1 and len(session["turns"]) == 1
                    assert session["active_run_id"] is None and session["last_run_id"] == run_id
                finally:
                    await client.close()
    finally:
        cloud.close()
        if replacement:
            replacement.close()


async def test_cancel_after_commit_keeps_effect_and_closes_grant(tmp_path):
    settings = initialize(tmp_path)
    with ThreadServer(create_app(tmp_path / "cloud", settings)) as cloud:
        settings["cloud_url"] = f"http://127.0.0.1:{cloud.port}"
        device_app = create_device_app(tmp_path / "local", settings, drop_commit_ack_once=True)
        with ThreadServer(device_app) as device:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{device.port}", trust_env=False) as local:
                headers = await local_headers(local)
                run_id = (await local.post("/api/runs", headers=headers, json={"prompt": DEFAULT_PROMPT, "allow_write": True})).json()["run_id"]

                async def committed():
                    return (await local.get("/api/project", headers=headers)).json()["revision"] == 1

                await poll(committed)
                assert (await local.post(f"/api/runs/{run_id}/cancel", headers=headers)).status_code == 200
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    final = await client.wait(run_id, 20)
                    assert final["receipt"]["termination"] == "cancelled"
                    assert len(final["receipt"]["result"]["snapshot"]["views"]) == 1
                    assert not final["receipt"]["raw_trace_candidate"]
                    assert final["receipt"]["result"]["grant_closed"]
                finally:
                    await client.close()


@pytest.mark.parametrize("url", ["http://169.254.169.254/latest/v1", "https://unregistered.example/v1",
                                 "https://trusted.example/v1?token=x", "https://user:pass@trusted.example/v1"])
def test_model_binding_routes_are_operator_constrained(url):
    with pytest.raises(DomainError):
        validate_endpoint(url, allowed_origins=["https://trusted.example"], development_loopback=False)


def test_deployment_configs_do_not_put_cloud_secrets_on_device(tmp_path):
    settings = initialize(tmp_path)
    device = json.loads((tmp_path / "local" / "device-settings.json").read_text())
    assert "admin_token" not in device
    assert "trainer_token" not in device
    assert "token" not in device["production_model"]
    assert device["device_token"] == settings["device_token"]
    assert os.stat(tmp_path / "local" / "device-settings.json").st_mode & 0o077 == 0
