"""Real hosted effects with explicitly scripted actions, not LLM efficacy data."""
import asyncio
from uuid import uuid4

import pytest
from test_workflow_product import criteria, seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import canonical, digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.device import create_device_app
from cloudagent.serving import ThreadServer
from cloudagent.workflow_contracts import WorkflowSeed
from cloudagent.workflow_evaluation import evaluate_workflow
from cloudagent.workflow_product import WorkflowProduct


class SequenceFixture:
    """Only verifies transport/checkpoints; never present it as memory or RL quality."""
    def __init__(self, actions):
        self.actions = actions

    async def sample(self, binding, body, call_id):
        index = int(call_id.rsplit("_", 1)[-1]) - 1
        message = {"role": "assistant", "content": "Scripted protocol check finished."}
        if index < len(self.actions):
            name, args = self.actions[index]
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": f"tool{index}",
                "type": "function", "function": {"name": name, "arguments": canonical(args)}}]}
        response = {"choices": [{"message": message}]}
        return response, {"call_id": call_id, "kind": "fixture", "response_digest": digest(response),
                          "raw_trace_available": False}

    async def close(self):
        pass


def expense_actions(initial):
    task = next(r for r in initial.model_dump(mode="json")["records"] if r["id"] == "job")
    return [("workflow_query", {"kind": "expense"}),
            ("workflow_delete", {"id": "unlinked", "expected_revision": 0}),
            ("workflow_update", {"record": {**task, "status": "closed_complete"}, "expected_revision": 1})]


async def submit(client, request):
    await client.request("POST", "/v1/runs", json=request.model_dump(mode="json"))
    return (await client.wait(str(request.run_id), 20))["receipt"]


async def test_device_workflow_survives_lost_delete_reply_through_cloud_mcp(tmp_path):
    settings = initialize(tmp_path)
    initial = seed()
    model = SequenceFixture(expense_actions(initial))
    cloud_app = create_app(tmp_path / "cloud", settings, model=model)
    core = WorkflowProduct(tmp_path / "local" / "project", initial)
    with ThreadServer(cloud_app) as server:
        settings["cloud_url"] = f"http://127.0.0.1:{server.port}"
        device_app = create_device_app(tmp_path / "local", settings, product=core)
        device = device_app.state.device
        dropped = []

        def lose_reply(command, result):
            if command.capability == "workflow.delete" and result.get("ok") and not dropped:
                dropped.append(command.operation_id)
                device.lose_next_reply = True

        device.mcp.after_execute = lose_reply
        with ThreadServer(device_app):
            for _ in range(100):
                if device.connected:
                    break
                await asyncio.sleep(.05)
            assert device.connected
            client = CloudClient(settings["cloud_url"], settings["user_token"])
            run_id = uuid4()
            grant = core.grant(str(run_id), True)
            request = RunRequest(run_id=run_id, idempotency_key=str(run_id), release="workflow",
                prompt="Apply the current scoped expense workflow to job. This is a protocol test.",
                profile="interactive", target={"kind": "device", "device_id": settings["device_id"],
                    "generation": core.generation, "grant_id": grant})
            try:
                receipt = await submit(client, request)
                assert receipt["termination"] == "completed", receipt
                assert not receipt["raw_trace_candidate"]
                assert dropped
                assert receipt["result"]["snapshot"]["revision"] == 2
                assert len(receipt["operation_receipts"]) == 3
                assert evaluate_workflow(initial.model_dump(mode="json"), receipt["result"], criteria())["score"] == 1
                events = await client.request("GET", f"/v1/runs/{run_id}/events")
                assert "device.awaiting_receipt" in [r["kind"] for r in events["events"]]
            finally:
                await client.close()


async def test_training_reuses_same_hosted_workflow_and_seals_real_onboarding_state(tmp_path):
    settings = initialize(tmp_path)
    user = {"name": "Nora Chen", "email": "nora@example.invalid"}
    asset = {"model": 'Apple MacBook Air 13"', "asset_tag": "A-917", "serial_number": "S-917",
             "vendor": "Apple", "model_category": "Computer", "depreciation": "SL 5 Years",
             "acquisition_method": "Purchase", "expenditure_type": "Opex", "asset_function": "Primary"}
    task = {"kind": "task", "id": "job", "owner": "operator", "family": "onboarding",
            "description": "Onboard Nora Chen with the specified account and asset parameters."}
    initial = WorkflowSeed.model_validate({"project_id": "new-site", "records": [task,
        {"kind": "catalog", "id": "mac-pro", "name": 'Apple MacBook Pro 15"'}]})
    task = initial.model_dump(mode="json")["records"][0]
    records = [{"kind": "user", "id": "new-user", **user},
               {"kind": "request", "id": "new-request", "item_id": "mac-pro", "user_id": "new-user",
                "quantity": 1, "status": "submitted"},
               {"kind": "asset", "id": "new-asset", "user_id": "new-user", **asset}]
    actions = [("workflow_query", {"kind": "catalog"})]
    actions.extend(("workflow_create", {"record": r, "expected_revision": i}) for i, r in enumerate(records))
    actions.append(("workflow_update", {"record": {**task, "status": "closed_complete"}, "expected_revision": 3}))
    app = create_app(tmp_path / "cloud", settings, model=SequenceFixture(actions))
    with ThreadServer(app) as server:
        client = CloudClient(f"http://127.0.0.1:{server.port}", settings["trainer_token"])
        try:
            binding = await client.request("POST", "/v1/bindings", json={"endpoint": "http://127.0.0.1:1/v1",
                "token": "not-used-by-scripted-fixture", "model": "protocol-fixture", "policy_epoch": "test"})
            run_id = uuid4()
            request = RunRequest(run_id=run_id, idempotency_key=str(run_id), release="workflow", prompt="Onboard job.",
                profile="training", target={"kind": "sandbox"}, binding_id=binding["binding_id"], workflow_seed=initial)
            receipt = await submit(client, request)
            assert receipt["termination"] == "completed", receipt
            assert receipt["result"]["frozen"]
            assert receipt["execution_target"]["input_digest"] == digest(initial.model_dump(mode="json"))
            spec = {"family": "onboarding", "task_id": "job", "user": user,
                    "request": {"item_id": "mac-pro", "quantity": 1}, "asset": asset}
            assert evaluate_workflow(initial.model_dump(mode="json"), receipt["result"], spec)["score"] == 1
            assert len(receipt["operation_receipts"]) == 5
            assert receipt["call_set_complete"] and not receipt["raw_trace_candidate"]
            # Same workflow input cannot silently execute under the analytics release.
            invalid = request.model_copy(update={"run_id": uuid4(), "idempotency_key": "wrong-product", "release": "stable"})
            import httpx

            with pytest.raises(httpx.HTTPStatusError) as error:
                await submit(client, invalid)
            assert error.value.response.status_code == 422
        finally:
            await client.close()
