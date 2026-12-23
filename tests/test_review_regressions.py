"""Counterexamples from the architecture review, not implementation-mirroring tests."""
import shutil
from uuid import uuid4

import httpx
import pytest
from test_bridge import make_bridge, synthetic_raw_reply
from test_product import prepared

from cloudagent.bridge import SamplingBridge
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, canonical, digest
from cloudagent.config import initialize
from cloudagent.models import sample
from cloudagent.product import Product
from cloudagent.runtime import Releases


def test_final_local_receipt_is_immutable_across_other_runs_and_reopen(tmp_path):
    core = Product(tmp_path / "project")
    first = prepared(core)
    core.execute(first)
    closed = core.finish_local(first.run_id, first.grant_id, first.generation)
    second = prepared(core, run="other", revision=1)
    core.execute(second)
    core.close()
    reopened = Product(tmp_path / "project")
    try:
        assert reopened.finish_local(first.run_id, first.grant_id, first.generation) == closed
    finally:
        reopened.close()


async def test_started_environment_must_not_be_recreated_when_storage_is_lost(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    engine = app.state.engine
    doc = {"id": str(uuid4()), "request": {"orders": None}, "target": {"kind": "sandbox"}}
    core = engine.executions["sandbox"].product(doc)
    doc["target"].update(generation=core.generation, input_digest=core.inspect()["input_digest"])
    doc["started_at"] = 1
    core.close()
    engine.executions["sandbox"].environments.clear()
    shutil.rmtree(tmp_path / "cloud" / "environments" / doc["id"])
    try:
        with pytest.raises(DomainError) as error:
            engine.executions["sandbox"].product(doc)
        assert error.value.code == "ENVIRONMENT_LOST"
    finally:
        for p in engine.executions["sandbox"].environments.values():
            p.close()
        await engine.close()
        app.state.store.close()


async def test_sampler_seal_survives_process_reopen(tmp_path):
    bridge, _ = await make_bridge(tmp_path, synthetic_raw_reply())
    result = await bridge.sample("call-a", {"messages": []})
    manifest = await bridge.seal([result["_cloudagent"]])
    await bridge.close()
    reopened = SamplingBridge(tmp_path / "sample.sqlite", "http://upstream/v1", "test-key", "test-model", "epoch-7")
    try:
        with pytest.raises(DomainError) as error:
            await reopened.sample("call-b", {"messages": []})
        assert error.value.code == "SAMPLER_SEALED"
        assert await reopened.seal([result["_cloudagent"]]) == manifest
    finally:
        await reopened.close()


async def test_seal_rehashes_raw_reply_not_just_stored_metadata(tmp_path):
    bridge, _ = await make_bridge(tmp_path, synthetic_raw_reply())
    try:
        result = await bridge.sample("call-a", {"messages": []})
        corrupt = synthetic_raw_reply()
        corrupt["choices"][0]["token_ids"] = [999, 999]
        bridge.db.execute("UPDATE samples SET response=? WHERE id='call-a'", (canonical(corrupt),))
        with pytest.raises(DomainError) as error:
            await bridge.seal([result["_cloudagent"]])
        assert error.value.code == "TRACE_JOURNAL_CORRUPT"
    finally:
        await bridge.close()


async def test_model_boundary_binds_receipt_to_actual_request_body():
    raw = synthetic_raw_reply()
    receipt = {"call_id": "call-a", "policy_epoch": "epoch-7", "response_digest": digest(raw),
               "wire_request_digest": digest({"different": "request"}), "raw_trace_available": True,
               "kind": "lightning_raw_tokens"}
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
            200, json={**raw, "_cloudagent": receipt}))) as client:
        binding = {"kind": "bridge", "expires_at": 10**12, "token": "key", "endpoint": "https://bridge/v1",
                   "model": "test-model", "policy_epoch": "epoch-7"}
        with pytest.raises(DomainError) as error:
            await sample(binding, {"messages": []}, "call-a", client)
        assert error.value.code == "SAMPLING_RECEIPT_MISMATCH"


async def test_cancel_is_checked_at_atomic_seal_boundary(tmp_path):
    app = create_app(tmp_path / "cloud", initialize(tmp_path), run_scheduler=False)
    store = app.state.store
    doc = {"id": "run", "owner": "owner", "state": "RUNNING", "release": {"id": "release"},
           "receipt": {"termination": "completed", "raw_trace_candidate": True}}
    store.create(doc, {"idempotency_key": "run", "profile": "interactive"})
    store.cancel("run", "owner")
    doc["state"] = "SEALED"
    store.save(doc, "run.sealed", {})
    try:
        assert store.load("run")["receipt"]["termination"] == "cancelled"
        assert not store.load("run")["receipt"]["raw_trace_candidate"]
    finally:
        await app.state.engine.close()
        store.close()


@pytest.mark.parametrize("release_name,state_key", [("v1", "history"), ("v3", "dialogue")])
async def test_different_runtimes_recover_committed_effect_without_coordinator_changes(tmp_path, release_name, state_key):
    import asyncio

    from cloudagent.common import now
    from cloudagent.evaluation import evaluate
    from cloudagent.execution import SandboxExecution

    class LoseCommittedReply(SandboxExecution):
        async def execute(self, doc, command):
            result = await super().execute(doc, command)
            if command.capability == "change.commit":
                assert result["ok"]
                raise asyncio.CancelledError()  # worker disappears after commit, before observation
            return result

    settings = initialize(tmp_path)
    root = tmp_path / "cloud"
    first = create_app(root, settings, run_scheduler=False, executions={"sandbox": LoseCommittedReply(root)})
    run_id = str(uuid4())
    first.state.store.bind({"id": "fixture-binding", "owner": "demo-trainer", "kind": "fixture", "expires_at": now()+600})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=first), base_url="http://test") as client:
        response = await client.post("/v1/runs", headers={"Authorization": "Bearer " + settings["trainer_token"]}, json={
            "run_id": run_id, "idempotency_key": run_id, "prompt": "task", "release": release_name,
            "profile": "training", "target": {"kind": "sandbox"}, "binding_id": "fixture-binding"})
        assert response.status_code == 201
    try:
        with pytest.raises(asyncio.CancelledError):
            await first.state.engine.drive(run_id)
        before = first.state.store.load(run_id)
        pending_id = before["pending"]["command"]["operation_id"]
        assert state_key in before["runtime_state"]
        assert "tool_queue" not in before and "history" not in before
    finally:
        await first.state.engine.close()
        first.state.store.close()
    # New execution adapter instance and process-local model client, same durable state.
    second = create_app(root, settings, run_scheduler=False)
    try:
        second.state.engine.recover()
        await second.state.engine.drive(run_id)
        final = second.state.store.load(run_id)
        assert final["state"] == "SEALED", final.get("error")
        assert final["receipt"]["termination"] == "completed"
        snapshot = final["receipt"]["result"]["snapshot"]
        assert snapshot["revision"] == 1 and len(snapshot["views"]) == 1
        assert sum(r["id"] == pending_id for r in snapshot["operations"]) == 1
        assert evaluate(final["receipt"])["reward"] == 1
        assert any(e["kind"] == "run.recovery_pending_operation" for e in second.state.store.events(run_id))
    finally:
        await second.state.engine.close()
        second.state.store.close()


def test_finalization_closes_all_run_grants_and_prevents_reopening(tmp_path):
    core = Product(tmp_path / "project")
    try:
        first = prepared(core)
        second_grant = core.grant(first.run_id, True)
        core.finish_local(first.run_id, first.grant_id, first.generation)
        denied = core.execute(first.model_copy(update={"grant_id": second_grant}))
        assert denied["error"]["code"] == "PERMISSION_DENIED"
        with pytest.raises(DomainError) as rejected:
            core.grant(first.run_id, True)
        assert rejected.value.code == "ENV_FROZEN"
    finally:
        core.close()


@pytest.mark.parametrize("mutation", ["request", "order", "context"])
async def test_sampler_rejects_request_corruption_reordered_calls_and_changed_context(tmp_path, mutation):
    bridge, _ = await make_bridge(tmp_path, synthetic_raw_reply())
    try:
        a = await bridge.sample("a", {"messages": []})
        b = await bridge.sample("b", {"messages": []})
        expected = [a["_cloudagent"], b["_cloudagent"]]
        if mutation == "request":
            bridge.db.execute("UPDATE samples SET request='{}' WHERE id='a'")
        elif mutation == "order":
            expected.reverse()
        else:
            with pytest.raises(DomainError) as rejected:
                SamplingBridge(tmp_path / "sample.sqlite", "http://upstream/v1", "test-key", "different", "epoch-7")
            assert rejected.value.code == "SAMPLER_CONTEXT_MISMATCH"
            return
        with pytest.raises(DomainError) as rejected:
            await bridge.seal(expected)
        assert rejected.value.code == ("TRACE_JOURNAL_CORRUPT" if mutation == "request" else "TRACE_SET_MISMATCH")
    finally:
        await bridge.close()


async def test_production_binding_remains_pinned_when_service_configuration_changes(tmp_path):
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    run_id = str(uuid4())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/v1/runs", headers={"Authorization": "Bearer " + settings["user_token"]}, json={
            "run_id": run_id, "idempotency_key": run_id, "prompt": "task", "profile": "interactive",
            "target": {"kind": "device", "device_id": settings["device_id"], "generation": "g", "grant_id": "g"}})
        assert response.status_code == 201
    original = app.state.store.binding(app.state.store.load(run_id)["binding_id"], "demo-user")
    await app.state.engine.close()
    app.state.store.close()
    settings["production_model"] = {**settings["production_model"], "kind": "production", "model": "new-model"}
    reopened = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    try:
        doc = reopened.state.store.load(run_id)
        assert reopened.state.store.binding(doc["binding_id"], "demo-user") == original
        assert original["kind"] == "fixture"
    finally:
        await reopened.state.engine.close()
        reopened.state.store.close()


async def test_offline_queued_cancellation_does_not_wait_for_capacity(tmp_path):
    import asyncio

    from cloudagent.common import now
    settings = initialize(tmp_path)
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    engine, store = app.state.engine, app.state.store
    engine.slots["interactive"] = 0
    run_id = str(uuid4())
    request = {"idempotency_key": run_id, "profile": "interactive"}
    doc = {"id": run_id, "owner": "demo-user", "request": request, "release": app.state.releases.resolve("v1"),
           "target": {"kind": "device", "device_id": "offline"}, "state": "QUEUED", "call_count": 0,
           "model_receipts": [], "started_at": None, "queue_deadline": now()+300}
    store.create(doc, request)
    store.cancel(run_id, "demo-user")
    task = asyncio.create_task(engine.scheduler())
    try:
        for _ in range(20):
            if store.load(run_id)["state"] == "SEALED":
                break
            await asyncio.sleep(.01)
        result = store.load(run_id)
        assert result["state"] == "SEALED"
        assert result["receipt"]["termination"] == "cancelled"
        assert result["receipt"]["result"] is None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        store.close()


def test_release_catalog_is_enforced_at_execution_boundary():
    from cloudagent.runtime import parse_tool
    call = {"id": "call", "function": {"name": "change_commit", "arguments": "{}"}}
    with pytest.raises(DomainError) as rejected:
        parse_tool(call, [])
    assert rejected.value.code == "UNKNOWN_TOOL"


@pytest.mark.parametrize("mutation", ["generation", "input", "run", "operation"])
def test_valid_hash_is_not_sufficient_final_evidence(tmp_path, mutation):
    from cloudagent.evidence import operation_fact, verify_final
    core = Product(tmp_path / "project")
    try:
        command = prepared(core)
        result = core.execute(command)
        frozen = core.freeze(command.run_id)
        doc = {"id": command.run_id, "termination": "completed", "target": {
            "generation": core.generation, "input_digest": core.inspect()["input_digest"]},
            "operation_receipts": [operation_fact(command, result)]}
        # prepared() already executed a prepare command; include its accepted fact.
        doc["operation_receipts"] = list(frozen["snapshot"]["operations"])
        if mutation == "operation":
            frozen["snapshot"]["operations"] = []
        else:
            key = {"generation": "generation", "input": "input_digest", "run": "run_id"}[mutation]
            frozen["snapshot"][key] = "wrong"
        frozen["digest"] = digest(frozen["snapshot"])
        with pytest.raises(DomainError):
            verify_final(doc, frozen)
    finally:
        core.close()


@pytest.mark.parametrize("mutation", ["replacement", "input"])
async def test_recovery_checks_environment_identity_and_actual_input(tmp_path, mutation):
    from cloudagent.execution import SandboxExecution
    port = SandboxExecution(tmp_path)
    doc = {"id": "run", "request": {"orders": None, "execution_seconds": 60},
           "release": Releases().resolve("stable"), "target": {"kind": "sandbox"}}
    doc["target"] = await port.prepare(doc)
    doc["started_at"] = 1
    port.close()
    path = tmp_path / "environments" / "run"
    if mutation == "replacement":
        shutil.rmtree(path)
        replacement = Product(path)
        replacement.close()
    else:
        core = Product(path, create=False)
        core.db.execute("UPDATE orders SET amount_cents=amount_cents+1")
        core.close()
    try:
        with pytest.raises(DomainError) as rejected:
            await port.finalize(doc)
        assert rejected.value.code == ("STALE_GENERATION" if mutation == "replacement" else "INPUT_SNAPSHOT_MISMATCH")
    finally:
        port.close()


async def test_live_environment_does_not_follow_replaced_database_path(tmp_path):
    from cloudagent.execution import SandboxExecution
    port = SandboxExecution(tmp_path)
    doc = {"id": "run", "request": {"orders": None, "execution_seconds": 60},
           "release": Releases().resolve("stable"), "target": {"kind": "sandbox"}}
    doc["target"] = await port.prepare(doc)
    doc["started_at"] = 1
    path = tmp_path / "environments" / "run"
    # Simulate an operator swapping the whole directory while the process holds an fd.
    path.rename(tmp_path / "old-database")
    replacement = Product(path)
    replacement.close()
    try:
        with pytest.raises(DomainError) as rejected:
            await port.finalize(doc)
        assert rejected.value.code == "ENVIRONMENT_LOST"
    finally:
        port.close()


def test_successful_looking_result_must_bind_to_original_command(tmp_path):
    from cloudagent.evidence import operation_fact
    core = Product(tmp_path / "project")
    try:
        command = prepared(core)
        result = core.execute(command)
        result["revision"] = 999  # leave successful status and attestation untouched
        with pytest.raises(DomainError) as rejected:
            operation_fact(command, result)
        assert rejected.value.code == "INVALID_OPERATION_RECEIPT"
    finally:
        core.close()
