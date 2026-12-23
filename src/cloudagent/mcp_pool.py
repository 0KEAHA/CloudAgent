"""Task-owned MCP connections: SDK contexts enter/exit in one actor task."""
from __future__ import annotations

import asyncio
from time import monotonic

from mcp import types

from .common import DomainError
from .mcp_tools import FINALIZE_TOOL, call_product, single_exception, validate_tools


class MCPPeer:
    def __init__(self, session_factory, unavailable_error, refresh_seconds=60):
        self.factory, self.unavailable_error = session_factory, unavailable_error
        self.refresh_seconds = refresh_seconds
        self.queue = asyncio.Queue()
        self.error = None
        self.catalog = None
        self.catalog_at = 0.0
        self.discoveries = 0
        self.catalog_reads = 0
        self.task = asyncio.create_task(self.run())

    async def request(self, release, name=None, args=None, context=None, *, refresh=False):
        if self.task.done():
            raise self.error or self.unavailable_error()
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((future, release, name, args, context, refresh))
        return await future

    async def run(self):
        current = None
        try:
            # The session factory performs SDK discovery exactly once. Keeping
            # its scopes in this task avoids cross-task AnyIO cancellation bugs.
            async with self.factory() as session:
                self.discoveries += 1
                await self.read_catalog(session)
                while True:
                    item = await self.queue.get()
                    current, release, name, args, context, refresh = item
                    if current.cancelled():
                        current = None
                        continue
                    try:
                        if refresh or monotonic() - self.catalog_at >= self.refresh_seconds:
                            await self.read_catalog(session)
                        if release is not None:
                            # Reconciliation must still retrieve old operation
                            # receipts after a semantic upgrade. It never issues
                            # a fresh business operation under the new contract.
                            checked = ({k: v for k, v in release.items() if k != "tool_environment"}
                                       if name == FINALIZE_TOOL else release)
                            validate_tools(self.catalog, checked)
                        metadata = dict(context or {})
                        if name in (release or {}).get("tool_environment", {}):
                            metadata["tool_contract_hash"] = release["tool_environment"][name]
                        result = await call_product(session, name, args or {}, metadata) if name else None
                    except DomainError as error:
                        if not current.done():
                            current.set_exception(error)
                    else:
                        if not current.done():
                            current.set_result(result)
                    current = None
        except asyncio.CancelledError:
            self.error = self.unavailable_error()
            raise
        except Exception as error:
            self.error = single_exception(error)
        finally:
            error = self.error or self.unavailable_error()
            if current is not None and not current.done():
                current.set_exception(error)
            while not self.queue.empty():
                future, *_ = self.queue.get_nowait()
                if not future.done():
                    future.set_exception(error)

    async def read_catalog(self, session):
        tools, cursor, seen = [], None, set()
        while True:
            page = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
            tools.extend(page.tools)
            cursor = page.next_cursor
            if cursor is None:
                break
            if cursor in seen:
                raise DomainError("MCP_CATALOG_INVALID", "Repeated tool-list pagination cursor")
            seen.add(cursor)
        if len({tool.name for tool in tools}) != len(tools):
            raise DomainError("MCP_CATALOG_INVALID", "Duplicate names in the tool catalog")
        self.catalog = tools
        self.catalog_at = monotonic()
        self.catalog_reads += 1


class MCPPool:
    def __init__(self, unavailable_error, refresh_seconds=60):
        self.unavailable_error, self.refresh_seconds = unavailable_error, refresh_seconds
        self.peers = {}
        self.tasks = set()

    def get(self, key, epoch, factory):
        prior = self.peers.get(key)
        if prior and prior[0] == epoch and not prior[1].task.done():
            return prior[1]
        self.discard(key)
        peer = MCPPeer(factory, self.unavailable_error, self.refresh_seconds)
        self.peers[key] = (epoch, peer)
        self.tasks.add(peer.task)
        peer.task.add_done_callback(self.tasks.discard)
        return peer

    def discard(self, key):
        if prior := self.peers.pop(key, None):
            prior[1].task.cancel()

    def stop(self):
        for key in list(self.peers):
            self.discard(key)

    async def close(self):
        self.stop()
        await asyncio.gather(*list(self.tasks), return_exceptions=True)
