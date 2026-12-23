"""Standard MCP tools around the product kernel; business authority stays local."""
from __future__ import annotations

import secrets
from contextlib import asynccontextmanager, nullcontext
from typing import Callable

import httpx2
from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client
from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ValidationError
from starlette.responses import JSONResponse

from .common import DomainError, canonical, digest
from .contracts import Command, Contract
from .product import Product
from .runtime import tool_specs

EXECUTION_META = "io.cloudagent/execution"
FINALIZE_TOOL = "environment_finalize"
MCP_PATH = "/mcp"


class Finalize(Contract):
    run_id: str
    generation: str
    grant_id: str


def product_tools(specs=None) -> list[types.Tool]:
    tools = [types.Tool(name=f["name"], description=f["description"], inputSchema=f["parameters"])
             for entry in (tool_specs(include_review=True) if specs is None else specs)
             if (f := entry["function"])["name"] != "metric_lookup"]
    tools.append(types.Tool(name=FINALIZE_TOOL,
        description="Coordinator-only: close this run and obtain immutable final evidence.",
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False}))
    return tools


class ProductMCP:
    def __init__(self, product: Product, token: str, *, sandbox: bool = False,
                 after_execute: Callable | None = None):
        self.product, self.token, self.sandbox = product, token, sandbox
        self.after_execute = after_execute
        tools = product_tools(product.model_tools() if hasattr(product, "model_tools") else None)
        self.catalog = {t.name: t for t in tools}
        self.server = Server("cloudagent-product", version="0.4.0",
            on_list_tools=self.list_tools, on_call_tool=self.call_tool,
            get_tool_input_schema=lambda name: self.catalog[name].input_schema if name in self.catalog else None)
        # SDK owns JSON-RPC, version discovery, schemas and Streamable HTTP.
        # Product operations are bounded and return one JSON response (no SSE).
        self.http_app = self.server.streamable_http_app(json_response=True, stateless_http=True,
            transport_security=TransportSecuritySettings(
                allowed_hosts=["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*", "testserver"],
                allowed_origins=["http://127.0.0.1:*", "http://localhost:*"]))
        self.app = BearerApp(self.http_app, token)

    async def list_tools(self, ctx, params):
        return types.ListToolsResult(tools=self.current_catalog())

    def current_catalog(self):
        """Opt-in product port: semantic identity changes even if JSON Schema does not."""
        if not hasattr(self.product, "tool_contracts"):
            return list(self.catalog.values())
        from copy import deepcopy

        from .environment_memory import CONTRACT_META, ToolContract
        if not hasattr(self.product, "lock"):
            raise DomainError("TOOL_CONTRACT_MISMATCH", "Versioned product needs an atomic execution lock")
        with self.product.lock:
            description = deepcopy(self.product.tool_contracts())
        if set(description["tools"]) != set(self.catalog) - {FINALIZE_TOOL}:
            raise DomainError("TOOL_CONTRACT_MISMATCH", "Product must describe every executable tool")
        tools = []
        for name, tool in self.catalog.items():
            if name == FINALIZE_TOOL:
                tools.append(tool)
                continue
            entry = description["tools"][name]
            contract = ToolContract(implementation=entry["implementation"], semantic_version=entry["semantic_version"],
                schema_hash=digest(tool.input_schema), documentation_hash=digest(entry["documentation"]))
            tools.append(tool.model_copy(update={"meta": {CONTRACT_META: {"sequence": description["sequence"],
                "contract": contract.model_dump(), "documentation": entry["documentation"]}}}))
        return tools

    async def call_tool(self, ctx, params):
        try:
            if params.name not in self.catalog:
                raise DomainError("UNKNOWN_TOOL", "Tool is absent from this product catalog", 400)
            context = (ctx.meta or {}).get(EXECUTION_META)
            if not isinstance(context, dict):
                raise DomainError("EXECUTION_CONTEXT_REQUIRED", "Trusted execution metadata is required", 403)
            args = params.arguments or {}
            if params.name == FINALIZE_TOOL:
                if args:
                    raise DomainError("INVALID_ARGUMENTS", "Finalization takes no model arguments", 400)
                identity = Finalize.model_validate(context)
                # Freeze checks the same original run authorization/identity as
                # local close. The sandbox has a single run, allocated by cloud.
                if self.sandbox:
                    result = self.product.freeze(identity.run_id, grant_id=identity.grant_id,
                                                 generation=identity.generation)
                else:
                    result = self.product.finish_local(identity.run_id, identity.grant_id, identity.generation)
            else:
                guard = nullcontext()
                if hasattr(self.product, "tool_contracts"):
                    # Opt-in products use the same reentrant lock for upgrades,
                    # contract checks and execute(). No check/write race.
                    if not hasattr(self.product, "lock"):
                        raise DomainError("TOOL_CONTRACT_MISMATCH", "Versioned product needs an atomic execution lock")
                    guard = self.product.lock
                with guard:
                    result = self.execute_bound(params.name, args, context)
        except DomainError as error:
            result = error.as_dict()
        except ValidationError:
            result = {"ok": False, "error": {"code": "BAD_COMMAND", "message": "Invalid execution context"}}
        return types.CallToolResult(content=[types.TextContent(type="text", text=canonical(result))],
                                    structuredContent=result, isError=result.get("ok") is False)

    def execute_bound(self, name, args, context):
        from .environment_memory import CONTRACT_META
        # Recheck against the product, not the client's cached catalog.
        current = next(t for t in self.current_catalog() if t.name == name)
        contract = (current.meta or {}).get(CONTRACT_META, {}).get("contract")
        expected = context.get("tool_contract_hash")
        if (contract is not None or expected is not None) and (contract is None or expected != digest(contract)):
            raise DomainError("TOOL_ENVIRONMENT_CHANGED", "Pinned tool semantics no longer match; admit a new task")
        context = {k: v for k, v in context.items() if k != "tool_contract_hash"}
        if "args" in context or "capability" in context:
            raise DomainError("BAD_COMMAND", "Execution metadata cannot replace the named tool or arguments")
        command = Command.model_validate({**context, "capability": name.replace("_", ".", 1), "args": args})
        result = self.product.execute(command)
        if self.after_execute:
            self.after_execute(command, result)
        return result


class BearerApp:
    """Explicit bootstrap credential auth; deployment may replace it with OAuth.

    Kept outside SDK routing so it protects discovery as well as tool execution.
    This is a pre-provisioned device secret, not an OAuth authorization server.
    """
    def __init__(self, app, token):
        self.wrapped, self.token = app, token
        self.router = app.router

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope.get("headers", []))
            token = headers.get(b"authorization", b"").removeprefix(b"Bearer ")
            if not token or not secrets.compare_digest(token, self.token.encode()):
                await JSONResponse({"error": "Device MCP credential required"}, status_code=401)(scope, receive, send)
                return
        await self.wrapped(scope, receive, send)


@asynccontextmanager
async def product_session(transport: httpx2.AsyncBaseTransport, token: str):
    try:
        async with httpx2.AsyncClient(transport=transport, headers={"Authorization": "Bearer " + token},
                timeout=10, trust_env=False, follow_redirects=False) as http:
            async with streamable_http_client("http://127.0.0.1" + MCP_PATH, http_client=http) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=10) as session:
                    await session.discover()
                    yield session
    except ExceptionGroup as error:
        # AnyIO wraps handler errors on context exit. Restore a single original
        # domain/protocol error so Engine can classify it without losing meaning.
        leaf = single_exception(error)
        if leaf is not error:
            raise leaf from error
        raise


def single_exception(error):
    while isinstance(error, ExceptionGroup) and len(error.exceptions) == 1:
        error = error.exceptions[0]
    return error


async def call_product(session, name: str, args: dict, context: dict) -> dict:
    result = await session.call_tool(name, args, meta={EXECUTION_META: context})
    if not isinstance(result, types.CallToolResult) or not isinstance(result.structured_content, dict):
        raise DomainError("INVALID_MCP_RESULT", "Product MCP must return a structured object")
    if result.is_error != (result.structured_content.get("ok") is False):
        raise DomainError("INVALID_MCP_RESULT", "MCP error flag disagrees with the product result")
    return result.structured_content


async def validate_catalog(session, release: dict):
    validate_tools((await session.list_tools()).tools, release)


def validate_tools(tools, release: dict):
    from .environment_memory import CONTRACT_META
    actual = {t.name: t for t in tools}
    for entry in release["tools"]:
        f = entry["function"]
        if f["name"] == "metric_lookup" or f["name"] in release.get("cloud_tools", []):
            continue  # Pinned cloud reads are not capabilities of the local product.
        tool = actual.get(f["name"])
        if tool is None or tool.input_schema != f["parameters"]:
            raise DomainError("MCP_CATALOG_MISMATCH", "Device tool schema differs from the pinned release")
        if f["name"] in release.get("tool_environment", {}):
            contract = (tool.meta or {}).get(CONTRACT_META, {}).get("contract")
            if contract is None or digest(contract) != release["tool_environment"][f["name"]]:
                raise DomainError("TOOL_ENVIRONMENT_CHANGED", "Device semantics differ from the pinned release")
    if FINALIZE_TOOL not in actual:
        raise DomainError("MCP_CATALOG_MISMATCH", "Coordinator finalization tool is unavailable")
