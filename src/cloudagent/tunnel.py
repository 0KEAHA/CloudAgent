"""Bounded HTTP reverse tunnel. It never interprets MCP methods or tools."""
from __future__ import annotations

import asyncio
import base64
from typing import Literal
from uuid import uuid4

import httpx2
from pydantic import Field

from .contracts import Contract

MAX_BODY = 4 * 1024 * 1024
MAX_FRAME = 6 * 1024 * 1024
# Only request-scoped protocol/HTTP headers cross the tunnel. Destination and
# Host are fixed locally; there is no arbitrary URL proxy or cookie forwarding.
REQUEST_HEADERS = {"authorization", "accept", "content-type", "mcp-protocol-version",
                   "mcp-method", "mcp-session-id", "mcp-client-info", "mcp-client-capabilities"}
RESPONSE_HEADERS = {"content-type", "mcp-session-id", "mcp-protocol-version", "www-authenticate"}


class HTTPRequest(Contract):
    kind: Literal["http.request"] = "http.request"
    id: str
    method: str
    path: str
    headers: dict[str, str]
    body: str = Field(max_length=MAX_FRAME)


class HTTPResponse(Contract):
    kind: Literal["http.response"] = "http.response"
    id: str
    status: int = Field(ge=100, le=599)
    headers: dict[str, str]
    body: str = Field(max_length=MAX_FRAME)


def encode_body(body: bytes) -> str:
    if len(body) > MAX_BODY:
        raise ValueError("HTTP tunnel body exceeds configured 4 MiB bound")
    return base64.b64encode(body).decode("ascii")


def decode_body(body: str) -> bytes:
    value = base64.b64decode(body, validate=True)
    if len(value) > MAX_BODY:
        raise ValueError("HTTP tunnel body exceeds configured 4 MiB bound")
    return value


class DeviceUnavailable(Exception):
    pass


class DeviceHub:
    def __init__(self):
        self.connections = {}
        self.waiters = {}
        self.epochs = {}
        self.listeners = []

    def online(self, device_id):
        return device_id in self.connections

    async def attach(self, device_id, ws):
        previous = self.connections.get(device_id)
        self.connections[device_id] = ws
        self.epochs[device_id] = self.epochs.get(device_id, 0) + 1
        for listener in self.listeners:
            listener(device_id, True)
        if previous:
            await previous.close(code=1012)

    def detach(self, device_id, ws):
        if self.connections.get(device_id) is ws:
            self.connections.pop(device_id, None)
            self.epochs[device_id] = self.epochs.get(device_id, 0) + 1
            for listener in self.listeners:
                listener(device_id, False)
            for (device, _), future in list(self.waiters.items()):
                if device == device_id and not future.done():
                    future.set_exception(DeviceUnavailable())

    async def call(self, device_id: str, request: HTTPRequest, timeout: float = 3) -> HTTPResponse:
        ws = self.connections.get(device_id)
        if ws is None:
            raise DeviceUnavailable()
        key = (device_id, request.id)
        future = asyncio.get_running_loop().create_future()
        self.waiters[key] = future
        try:
            await ws.send_json(request.model_dump())
            return await asyncio.wait_for(future, timeout)
        except (TimeoutError, RuntimeError, OSError) as e:
            raise DeviceUnavailable() from e
        finally:
            self.waiters.pop(key, None)

    def receive(self, device_id, ws, data):
        if self.connections.get(device_id) is not ws:
            return  # a superseded connection cannot complete a new request
        response = HTTPResponse.model_validate(data)
        future = self.waiters.get((device_id, response.id))
        if future and not future.done():
            future.set_result(response)


class TunnelTransport(httpx2.AsyncBaseTransport):
    def __init__(self, hub: DeviceHub, device_id: str):
        self.hub, self.device_id = hub, device_id
        self.unavailable = False

    async def handle_async_request(self, request):
        if request.url.path != "/mcp" or request.method not in {"POST", "GET", "DELETE"}:
            raise httpx2.RequestError("Only the product MCP endpoint can cross this tunnel", request=request)
        message = HTTPRequest(id="http_" + uuid4().hex, method=request.method, path="/mcp",
            headers={k: v for k, v in request.headers.items() if k.lower() in REQUEST_HEADERS or k.lower().startswith("mcp-")},
            body=encode_body(await request.aread()))
        try:
            response = await self.hub.call(self.device_id, message)
        except DeviceUnavailable as error:
            self.unavailable = True
            raise httpx2.ConnectError("Device reverse tunnel is unavailable", request=request) from error
        return httpx2.Response(response.status, headers=response.headers,
                               content=decode_body(response.body), request=request)


async def forward_http(client: httpx2.AsyncClient, request: HTTPRequest) -> HTTPResponse:
    # The frame cannot ask the device to contact another machine or local port.
    if request.path != "/mcp" or request.method not in {"POST", "GET", "DELETE"}:
        return HTTPResponse(id=request.id, status=403, headers={}, body=encode_body(b"Endpoint denied"))
    response = await client.request(request.method, request.path,
        headers={k: v for k, v in request.headers.items() if k.lower() in REQUEST_HEADERS or k.lower().startswith("mcp-")},
        content=decode_body(request.body))
    return HTTPResponse(id=request.id, status=response.status_code,
        headers={k: v for k, v in response.headers.items() if k.lower() in RESPONSE_HEADERS},
        body=encode_body(response.content))
