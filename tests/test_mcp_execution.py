"""Interoperability and failure semantics across the real MCP endpoint."""
import json
from uuid import uuid4

import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from cloudagent.common import DomainError, now
from cloudagent.config import initialize
from cloudagent.contracts import Command
from cloudagent.device import create_device_app
from cloudagent.mcp_tools import EXECUTION_META, FINALIZE_TOOL, ProductMCP, product_session, validate_catalog
from cloudagent.product import Product
from cloudagent.runtime import Releases, tool_specs
from cloudagent.serving import ThreadServer
from cloudagent.tunnel import HTTPRequest, decode_body, encode_body, forward_http


def context(core, run="run", operation="op", write=True):
    return Command(operation_id=operation, run_id=run, generation=core.generation,
        grant_id=core.grant(run, write), capability="project.describe", expires_at=now()+60
        ).model_dump(exclude={"args", "capability"})


async def test_standard_sdk_directly_discovers_and_operates_device(tmp_path):
    settings = initialize(tmp_path)
    settings["cloud_url"] = "http://127.0.0.1:1"
    app = create_device_app(tmp_path / "device", settings)
    with ThreadServer(app) as server:
        async with httpx2.AsyncClient(headers={"Authorization": "Bearer " + settings["device_token"]},
                                     trust_env=False) as http:
            # Deliberately use only the public SDK, not CloudAgent's MCP helper
            # or reverse tunnel, to verify external interoperability.
            async with streamable_http_client(f"http://127.0.0.1:{server.port}/mcp", http_client=http) as (read, write):
                async with ClientSession(read, write) as client:
                    discovered = await client.discover()
                    assert "2026-07-28" in discovered.supported_versions
                    tools = {t.name: t for t in (await client.list_tools()).tools}
                    assert set(tools) == {t["function"]["name"] for t in tool_specs(include_review=True)} - {"metric_lookup"} | {FINALIZE_TOOL}
                    assert "grant_id" not in json.dumps(tools["change_commit"].input_schema)
                    core = app.state.device.product
                    meta = context(core)
                    result = await client.call_tool("project_describe", {}, meta={EXECUTION_META: meta})
                    assert result.structured_content["ok"]
                    assert result.structured_content["row_count"] == 6
                    meta["operation_id"] = "aggregate"
                    result = await client.call_tool("data_aggregate", {"metric": "net_revenue"},
                                                    meta={EXECUTION_META: meta})
                    assert result.structured_content["ok"]
                    assert {r["dimension"]: r["value"] for r in result.structured_content["rows"]}["华东"] == 160000


async def test_mcp_requires_transport_credential_and_local_browser_origin(tmp_path):
    app = create_device_app(tmp_path / "device", {**initialize(tmp_path), "cloud_url": "http://127.0.0.1:1"})
    with ThreadServer(app) as server:
        async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{server.port}", trust_env=False) as http:
            assert (await http.post("/mcp", json={})).status_code == 401
            invalid = await http.post("/mcp", headers=[(b"authorization", b"Bearer \xff")], json={})
            assert invalid.status_code == 401
            headers = {"Authorization": "Bearer " + app.state.device.settings["device_token"],
                       "Origin": "https://malicious.example"}
            assert (await http.post("/mcp", headers=headers, json={})).status_code == 403


async def test_mcp_missing_context_and_model_supplied_authority_do_not_grant_access(tmp_path):
    core = Product(tmp_path / "project")
    service = ProductMCP(core, "secret")
    try:
        async with service.http_app.router.lifespan_context(service.http_app):
            async with product_session(httpx2.ASGITransport(app=service.app), "secret") as session:
                denied = await session.call_tool("change_commit", {"grant_id": "invented"})
                assert denied.is_error
                assert denied.structured_content["error"]["code"] == "EXECUTION_CONTEXT_REQUIRED"
                meta = context(core, write=False)
                denied = await session.call_tool("change_prepare", {"title": "test", "query": {}, "expected_revision": 0},
                                                 meta={EXECUTION_META: meta})
                assert denied.structured_content["error"]["code"] == "PERMISSION_DENIED"
                assert core.inspect()["revision"] == 0
    finally:
        core.close()


async def test_mcp_commit_replay_conflict_and_revocation_keep_product_semantics(tmp_path):
    core = Product(tmp_path / "project")
    service = ProductMCP(core, "secret")
    try:
        async with service.http_app.router.lifespan_context(service.http_app):
            async with product_session(httpx2.ASGITransport(app=service.app), "secret") as client:
                meta = context(core)
                prepared = await client.call_tool("change_prepare",
                    {"title": "test", "query": {}, "expected_revision": 0}, meta={EXECUTION_META: meta})
                args = {"plan_id": prepared.structured_content["plan_id"], "expected_revision": 0}
                meta["operation_id"] = "commit"
                first = await client.call_tool("change_commit", args, meta={EXECUTION_META: meta})
                replay = await client.call_tool("change_commit", args, meta={EXECUTION_META: meta})
                assert replay.structured_content == first.structured_content
                assert len(core.inspect()["views"]) == 1
                conflict = await client.call_tool("change_commit", {**args, "expected_revision": 1},
                                                  meta={EXECUTION_META: meta})
                assert conflict.structured_content["error"]["code"] == "IDEMPOTENCY_CONFLICT"
                core.revoke("run")
                denied = await client.call_tool("change_commit", args, meta={EXECUTION_META: meta})
                assert denied.structured_content["error"]["code"] == "PERMISSION_DENIED"
    finally:
        core.close()


async def test_mcp_finalization_cannot_freeze_unrelated_run_and_is_immutable(tmp_path):
    core = Product(tmp_path / "project")
    service = ProductMCP(core, "secret", sandbox=True)
    meta = context(core)
    identity = {k: meta[k] for k in ("run_id", "generation", "grant_id")}
    try:
        async with service.http_app.router.lifespan_context(service.http_app):
            async with product_session(httpx2.ASGITransport(app=service.app), "secret") as client:
                denied = await client.call_tool(FINALIZE_TOOL, {},
                    meta={EXECUTION_META: {**identity, "run_id": "another-run"}})
                assert denied.structured_content["error"]["code"] == "CONTROL_SCOPE_MISMATCH"
                assert not core.inspect()["frozen"]
                closed = await client.call_tool(FINALIZE_TOOL, {}, meta={EXECUTION_META: identity})
                replay = await client.call_tool(FINALIZE_TOOL, {}, meta={EXECUTION_META: identity})
                assert closed.structured_content["frozen"]
                assert replay.structured_content == closed.structured_content
    finally:
        core.close()


async def test_pinned_release_rejects_mcp_schema_drift(tmp_path):
    core = Product(tmp_path / "project")
    service = ProductMCP(core, "secret")
    service.catalog["data_aggregate"].input_schema = {"type": "object"}
    try:
        async with service.http_app.router.lifespan_context(service.http_app):
            with pytest.raises(DomainError, match="Device tool schema differs"):
                async with product_session(httpx2.ASGITransport(app=service.app), "secret") as client:
                    await validate_catalog(client, Releases().resolve("stable"))
    finally:
        core.close()


async def test_reverse_tunnel_is_not_an_arbitrary_local_http_proxy():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx2.Response(200, json={"result": "ok"})

    async with httpx2.AsyncClient(base_url="http://127.0.0.1", transport=httpx2.MockTransport(handler)) as client:
        response = await forward_http(client, HTTPRequest(id=uuid4().hex, method="POST",
            path="http://169.254.169.254/metadata", headers={}, body=encode_body(b"{}")))
        assert response.status == 403
        assert not calls
        response = await forward_http(client, HTTPRequest(id=uuid4().hex, method="POST", path="/mcp",
            headers={"mcp-name": "change_commit", "authorization": "Bearer secret", "cookie": "private"},
            body=encode_body(b"{}")))
        assert calls[0].headers["mcp-name"] == "change_commit"
        assert "cookie" not in calls[0].headers
        assert json.loads(decode_body(response.body))["result"] == "ok"


async def test_sandbox_catalog_error_keeps_domain_classification(tmp_path, monkeypatch):
    import cloudagent.execution as execution

    def incompatible(*args, **kwargs):
        service = ProductMCP(*args, **kwargs)
        service.catalog.pop("data_aggregate")
        return service

    monkeypatch.setattr(execution, "ProductMCP", incompatible)
    port = execution.SandboxExecution(tmp_path)
    doc = {"id": "run", "request": {"orders": None, "execution_seconds": 60},
           "release": Releases().resolve("stable"), "target": {"kind": "sandbox"}}
    try:
        with pytest.raises(DomainError) as error:
            await port.prepare(doc)
        assert error.value.code == "MCP_CATALOG_MISMATCH"
    finally:
        port.close()
