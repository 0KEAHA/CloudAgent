"""Execution location adapters. Coordinator code does not import the product kernel."""
from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from typing import Protocol

import httpx2

from .common import DomainError, digest
from .contracts import DEFAULT_ORDERS, Command, Order
from .mcp_pool import MCPPool
from .mcp_tools import (
    FINALIZE_TOOL,
    ProductMCP,
    product_session,
    single_exception,
)
from .product import Product
from .tunnel import DeviceHub as DeviceHub
from .tunnel import DeviceUnavailable as DeviceUnavailable
from .tunnel import TunnelTransport
from .workflow_contracts import WorkflowSeed
from .workflow_product import WorkflowProduct


class ExecutionPort(Protocol):
    kind: str
    def available(self, target: dict) -> bool: ...
    async def prepare(self, doc: dict) -> dict: ...
    async def execute(self, doc: dict, command: Command) -> dict: ...
    async def finalize(self, doc: dict) -> dict: ...
    def release(self, run_id: str): ...
    def close(self): ...


class SandboxExecution:
    kind = "sandbox"

    def __init__(self, directory: Path):
        self.directory = directory
        self.environments: dict[str, Product] = {}
        self.files = {}
        self.token = secrets.token_urlsafe(32)
        self.pool = MCPPool(lambda: DomainError("MCP_CONNECTION_CLOSED", "Sandbox MCP connection closed"))

    def available(self, target):
        return True

    def product(self, doc):
        path = self.directory / "environments" / doc["id"]
        if doc.get("started_at") and not (path / "project.sqlite").is_file():
            self.release(doc["id"])
            raise DomainError("ENVIRONMENT_LOST", "Assigned environment disappeared; restore it, never recreate it")
        if doc["id"] in self.environments:
            stat = (path / "project.sqlite").stat()
            if self.files[doc["id"]] != (stat.st_dev, stat.st_ino):
                self.release(doc["id"])
                raise DomainError("ENVIRONMENT_LOST", "Database file was replaced while its environment was active")
        if doc["id"] not in self.environments:
            if doc.get("release", {}).get("product_kind") == "workflow":
                seed = WorkflowSeed.model_validate(doc["request"]["workflow_seed"])
                self.environments[doc["id"]] = WorkflowProduct(path, seed, create=not bool(doc.get("started_at")))
            else:
                orders = [Order.model_validate(o) for o in doc["request"].get("orders") or []] or DEFAULT_ORDERS
                self.environments[doc["id"]] = Product(path, orders, create=not bool(doc.get("started_at")))
            stat = (path / "project.sqlite").stat()
            self.files[doc["id"]] = (stat.st_dev, stat.st_ino)
        core = self.environments[doc["id"]]
        if doc.get("started_at"):
            core.verify_identity(doc["target"]["generation"], doc["target"].get("input_digest"))
        return core

    @asynccontextmanager
    async def session(self, doc):
        service = ProductMCP(self.product(doc), self.token, sandbox=True)
        try:
            async with service.http_app.router.lifespan_context(service.http_app):
                async with product_session(httpx2.ASGITransport(app=service.app), self.token) as session:
                    yield session
        except ExceptionGroup as error:
            leaf = single_exception(error)
            if leaf is not error:
                raise leaf from error
            raise

    def peer(self, doc):
        core = self.product(doc)
        return self.pool.get(doc["id"], core.generation, lambda: self.session(doc))

    async def prepare(self, doc):
        core = self.product(doc)
        initial = doc["request"].get("workflow_seed") if doc["release"].get("product_kind") == "workflow" else (
            doc["request"].get("orders") or [o.model_dump() for o in DEFAULT_ORDERS])
        expected = digest(initial)
        core.verify_identity(core.generation, expected)
        await self.peer(doc).request(doc["release"])
        return {"kind": self.kind, "generation": core.generation, "input_digest": expected,
                "grant_id": core.grant(doc["id"], True, doc["request"]["execution_seconds"] + 60)}

    async def execute(self, doc, command):
        return await self.peer(doc).request(doc["release"], command.capability.replace(".", "_"), command.args,
                                            command.model_dump(exclude={"capability", "args"}))

    async def finalize(self, doc):
        return await self.peer(doc).request(doc["release"], FINALIZE_TOOL, {}, final_context(doc))

    def release(self, run_id):
        self.pool.discard(run_id)
        self.files.pop(run_id, None)
        if core := self.environments.pop(run_id, None):
            core.close()

    async def aclose(self):
        await self.pool.close()
        self.close()

    def close(self):
        self.pool.stop()
        for run_id in list(self.environments):
            self.release(run_id)


def final_context(doc):
    return {"run_id": doc["id"], "generation": doc["target"]["generation"],
            "grant_id": doc["target"]["grant_id"]}


def transport_failed(error):
    if isinstance(error, BaseExceptionGroup):
        return any(transport_failed(e) for e in error.exceptions)
    return isinstance(error, (httpx2.TransportError, DeviceUnavailable, TimeoutError))


class DeviceExecution:
    kind = "device"

    def __init__(self, hub: DeviceHub, token: str | dict[str, str]):
        self.hub, self.token = hub, token
        self.pool = MCPPool(DeviceUnavailable)
        hub.listeners.append(self.connection_changed)

    def connection_changed(self, device_id, connected):
        self.pool.discard(device_id)
        if connected:
            self.peer({"target": {"device_id": device_id}})

    def peer(self, doc):
        device = doc["target"]["device_id"]
        return self.pool.get(device, self.hub.epochs.get(device, 0), lambda: self.session(doc))

    def available(self, target):
        return self.hub.online(target["device_id"])

    async def read_catalog(self, device_id):
        """Authenticated automatic discovery port for environment-aware admission."""
        if not self.hub.online(device_id):
            raise DomainError("DEVICE_OFFLINE", "Cannot observe the assigned device", 503)
        peer = self.peer({"target": {"device_id": device_id}})
        try:
            await peer.request(None, refresh=True)
        except DeviceUnavailable as error:
            raise DomainError("DEVICE_OFFLINE", "Device disconnected during discovery", 503) from error
        return deepcopy(peer.catalog)

    @asynccontextmanager
    async def session(self, doc):
        transport = TunnelTransport(self.hub, doc["target"]["device_id"])
        token = self.token[doc["target"]["device_id"]] if isinstance(self.token, dict) else self.token
        try:
            async with product_session(transport, token) as session:
                yield session
        except Exception as error:
            if transport.unavailable or transport_failed(error):
                raise DeviceUnavailable() from error
            raise

    async def prepare(self, doc):
        await self.peer(doc).request(doc["release"])
        return doc["target"]

    async def execute(self, doc, command):
        return await self.peer(doc).request(doc["release"], command.capability.replace(".", "_"), command.args,
                                            command.model_dump(exclude={"capability", "args"}))

    async def finalize(self, doc):
        return await self.peer(doc).request(doc["release"], FINALIZE_TOOL, {}, final_context(doc))

    def release(self, run_id):
        pass

    async def aclose(self):
        await self.pool.close()

    def close(self):
        self.pool.stop()
