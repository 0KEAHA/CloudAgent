import asyncio
import json
from copy import deepcopy
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from cloudagent.bridge import fixture_app
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, digest
from cloudagent.config import initialize
from cloudagent.contracts import DEFAULT_ORDERS, DEFAULT_PROMPT, Order
from cloudagent.evaluation import evaluate
from cloudagent.evidence import validate_training_result
from cloudagent.serving import ThreadServer
from cloudagent.training import remote_episode


async def test_remote_training_devices_isolate_inputs_and_reuse_slots(tmp_path):
    settings = initialize(tmp_path)
    settings["training_devices"] = {"train-0": "first-device-token", "train-1": "second-device-token"}
    app = create_app(tmp_path / "cloud", settings)
    with ThreadServer(app) as cloud, ThreadServer(fixture_app()) as upstream:
        config = {"cloud_url": f"http://127.0.0.1:{cloud.port}",
                  "trainer_token": settings["trainer_token"],
                  "device_pool_directory": str(tmp_path / "leases"),
                  "devices": [{"device_id": k, "device_token": v}
                              for k, v in settings["training_devices"].items()]}

        async def sample(index):
            workspace = tmp_path / f"sample-{index}"
            workspace.mkdir()
            orders = [o.model_dump() for o in DEFAULT_ORDERS]
            for order in orders:
                order["amount_cents"] *= index + 1
            (workspace / "cloudagent-input.json").write_text(json.dumps({"orders": orders}))
            return await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=workspace,
                upstream=f"http://127.0.0.1:{upstream.port}/v1", upstream_token="fixture-only-token",
                model="fixture", max_calls=12, max_tokens=1024, policy_epoch="fixture", allow_fixture=True)

        receipts = await asyncio.gather(*(sample(i) for i in range(4)))
    assert all(r["execution_target"]["kind"] == "device" for r in receipts)
    assert all(r["result"]["frozen"] for r in receipts)
    for index, receipt in enumerate(receipts):
        data = json.loads((tmp_path / f"sample-{index}" / "cloudagent-input.json").read_text())
        assert evaluate(receipt, [Order.model_validate(o) for o in data["orders"]])["reward"] == 1
    assert len({r["execution_target"]["generation"] for r in receipts}) == 4
    assert len({r["execution_target"]["input_digest"] for r in receipts}) == 4
    assert not (tmp_path / "cloud" / "environments").exists()
    assert len(list(tmp_path.glob("sample-*/device/project/project.sqlite"))) == 4
    expected = json.loads((tmp_path / "sample-0" / "cloudagent-run.json").read_text())
    altered = deepcopy(receipts[0])
    altered["execution_target"]["device_id"] = "different-device"
    with pytest.raises(DomainError, match="submitted training input"):
        validate_training_result(altered, expected)


def test_training_cannot_target_production_device_or_false_initial_state(tmp_path):
    settings = initialize(tmp_path)
    settings["training_devices"] = {"train-0": "training-device-secret"}
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    headers = {"Authorization": "Bearer " + settings["trainer_token"]}
    with TestClient(app) as client:
        binding = client.post("/v1/bindings", headers=headers, json={
            "endpoint": "http://127.0.0.1:18401/v1", "token": "model-sampler-secret",
            "model": "test", "policy_epoch": "test"}).json()["binding_id"]
        run_id = str(uuid4())
        body = {"run_id": run_id, "idempotency_key": run_id, "prompt": DEFAULT_PROMPT,
                "profile": "training", "binding_id": binding,
                "target": {"kind": "device", "device_id": settings["device_id"],
                           "generation": "test", "grant_id": "test",
                           "input_digest": digest([o.model_dump() for o in DEFAULT_ORDERS])}}
        assert client.post("/v1/runs", headers=headers, json=body).status_code == 403
        body["target"].update(device_id="train-0", input_digest="wrong")
        response = client.post("/v1/runs", headers=headers, json=body)
        assert response.json()["error"]["code"] == "INPUT_SNAPSHOT_MISMATCH"
        body.update(profile="interactive", binding_id=None)
        response = client.post("/v1/runs", headers={"Authorization": "Bearer " + settings["user_token"]}, json=body)
        assert response.status_code == 403
