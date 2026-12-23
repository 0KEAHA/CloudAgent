from __future__ import annotations

import asyncio
import json
import random
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import httpx2
import websockets
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from .client import CloudClient
from .common import DomainError, atomic_json
from .contracts import DEFAULT_PROMPT, RunRequest, SessionRequest
from .mcp_tools import ProductMCP
from .product import Product
from .tunnel import MAX_FRAME, HTTPRequest, forward_http


class Device:
    def __init__(self, directory: Path, settings: dict, *, drop_commit_ack_once: bool = False,
                 orders=None, freeze_on_finish: bool = False, product=None):
        self.product = product if product is not None else Product(directory / "project", orders)
        self.settings = settings
        self.cloud = CloudClient(settings["cloud_url"], settings["user_token"])
        self.connected = False
        self.model_mode = "unknown"
        self.drop_commit_ack_once = drop_commit_ack_once
        self.fault_injected = False
        self.local_token = secrets.token_urlsafe(32)
        self.selection_path = directory / "session-selection.json"
        self.selection_lock = asyncio.Lock()
        self.lose_next_reply = False
        self.mcp = ProductMCP(self.product, settings["device_token"], sandbox=freeze_on_finish,
                              after_execute=self.after_execute)

    def selection(self):
        return json.loads(self.selection_path.read_text()) if self.selection_path.exists() else None

    def check_session(self, session):
        if session["device_id"] != self.settings["device_id"] or session["generation"] != self.product.generation:
            raise DomainError("SESSION_TARGET_CHANGED", "Project instance changed; start a new conversation")

    async def _new_session_locked(self, title="新会话", release="stable"):
        request = SessionRequest(session_id=uuid4(), device_id=self.settings["device_id"],
            generation=self.product.generation, title=title, release=release).model_dump(mode="json")
        selection = {"session_id": request["session_id"], "generation": request["generation"], "create_request": request}
        atomic_json(self.selection_path, selection)
        session = await self.cloud.request("POST", "/v1/sessions", json=request)
        atomic_json(self.selection_path, {k: selection[k] for k in ("session_id", "generation")})
        return session

    async def new_session(self, title="新会话", release="stable"):
        async with self.selection_lock:
            return await self._new_session_locked(title, release)

    async def current_session(self, requested_id=None):
        async with self.selection_lock:
            selection = self.selection()
            if selection is None and requested_id is None:
                await self._new_session_locked()
                selection = self.selection()
            session_id = requested_id or selection["session_id"]
            if not requested_id and selection["generation"] != self.product.generation:
                raise DomainError("SESSION_TARGET_CHANGED", "Project instance changed; start a new conversation")
            try:
                session = await self.cloud.request("GET", f"/v1/sessions/{session_id}")
            except httpx.HTTPStatusError as error:
                pending = selection and selection.get("create_request")
                if error.response.status_code != 404 or requested_id or not pending:
                    raise
                await self.cloud.request("POST", "/v1/sessions", json=pending)
                session = await self.cloud.request("GET", f"/v1/sessions/{session_id}")
            self.check_session(session)
            atomic_json(self.selection_path, {"session_id": session_id, "generation": session["generation"]})
            return session

    def after_execute(self, command, result):
        if self.drop_commit_ack_once and command.capability == "change.commit" and result.get("ok"):
            self.drop_commit_ack_once = False
            self.fault_injected = True
            self.lose_next_reply = True

    async def connect(self):
        base = self.settings["cloud_url"].replace("https://", "wss://").replace("http://", "ws://")
        url = base + f"/v1/devices/{self.settings['device_id']}/connect"
        delay = 0.4
        while True:
            try:
                async with websockets.connect(url, additional_headers={
                    "Authorization": "Bearer " + self.settings["device_token"]}, max_size=MAX_FRAME, proxy=None, ping_interval=20, ping_timeout=20) as ws:
                    self.connected = True
                    try:
                        health = await self.cloud.request("GET", "/health")
                        self.model_mode = health["model_mode"]
                    except httpx.HTTPError:
                        self.model_mode = "unknown"
                    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=self.mcp.app),
                            base_url="http://127.0.0.1", trust_env=False) as local_http:
                        async for raw in ws:
                            message = json.loads(raw)
                            if message.get("kind") != "http.request":
                                continue
                            try:
                                request = HTTPRequest.model_validate(message)
                                response = await forward_http(local_http, request)
                            except (ValueError, ValidationError, httpx2.HTTPError):
                                await ws.close(code=1008)
                                break
                            if self.lose_next_reply:
                                self.lose_next_reply = False
                                await ws.close()
                                break  # effect committed; the HTTP response is deliberately lost
                            await ws.send(response.model_dump_json())
                            delay = 0.4  # successful protocol traffic resets outage backoff
            except (OSError, websockets.WebSocketException):
                pass
            finally:
                self.connected = False
            await asyncio.sleep(delay * random.uniform(0.8, 1.2))
            delay = min(30, delay * 2)


def create_device_app(directory: Path, settings: dict, *, drop_commit_ack_once: bool = False,
                      orders=None, freeze_on_finish: bool = False, product=None) -> FastAPI:
    device = Device(directory, settings, drop_commit_ack_once=drop_commit_ack_once,
                    orders=orders, freeze_on_finish=freeze_on_finish, product=product)

    @asynccontextmanager
    async def lifespan(app):
        async with device.mcp.http_app.router.lifespan_context(device.mcp.http_app):
            task = asyncio.create_task(device.connect())
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                await device.cloud.close()
                device.product.close()

    app = FastAPI(title="Local workbench", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.device = device

    @app.middleware("http")
    async def protect_local(request: Request, call_next):
        # Loopback binding alone is not a browser-origin defense. Reject DNS
        # rebinding Hosts and foreign origins; API calls need a page-scoped nonce.
        host = request.headers.get("host", "").split(":")[0]
        origin = request.headers.get("origin")
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"error": "Invalid local Host"}, status_code=403)
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return JSONResponse({"error": "Foreign origin"}, status_code=403)
        if request.url.path.startswith("/api/") and not secrets.compare_digest(
                request.headers.get("x-local-token", ""), device.local_token):
            return JSONResponse({"error": "Local page token required"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
        return response

    @app.exception_handler(DomainError)
    async def local_domain_error(request, error):
        return JSONResponse(error.as_dict(), status_code=error.status)

    @app.exception_handler(ValidationError)
    async def local_validation_error(request, error):
        return JSONResponse({"error": str(error)}, status_code=422)

    @app.exception_handler(httpx.HTTPError)
    async def remote_error(request, e):
        detail = e.response.text if isinstance(e, httpx.HTTPStatusError) else "Cloud connection unavailable"
        return JSONResponse({"error": detail}, status_code=e.response.status_code if isinstance(e, httpx.HTTPStatusError) else 502)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html = (Path(__file__).parent / "static" / "index.html").read_text()
        return html.replace("__LOCAL_NONCE__", device.local_token)

    @app.get("/health")
    async def health():
        return {"status": "ok", "connected": device.connected}

    @app.get("/api/project")
    async def project():
        return {**device.product.inspect(), "connected": device.connected,
                "fault_injected": device.fault_injected, "device_id": settings["device_id"],
                "model_mode": device.model_mode}

    @app.get("/api/sessions")
    async def sessions():
        return await device.cloud.request("GET", "/v1/sessions", params={"device_id": settings["device_id"]})

    @app.get("/api/sessions/current")
    async def current_session():
        return await device.current_session()

    @app.post("/api/sessions")
    async def new_session(request: Request):
        data = await request.json()
        return await device.new_session(data.get("title", "新会话"), data.get("release", "stable"))

    @app.post("/api/sessions/{session_id}/select")
    async def select_session(session_id: str):
        return await device.current_session(session_id)

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str):
        return await device.cloud.request("GET", f"/v1/sessions/{session_id}")

    @app.get("/api/runs")
    async def runs():
        return await device.cloud.request("GET", "/v1/runs")

    @app.post("/api/runs")
    async def create(request: Request):
        data = await request.json()
        session = await device.current_session(data.get("session_id"))
        run_id = str(uuid4())
        grant_id = device.product.grant(run_id, data.get("allow_write") is True, session_id=session["session_id"])
        try:
            body = RunRequest.model_validate({
                "run_id": run_id, "idempotency_key": run_id, "prompt": data.get("prompt", DEFAULT_PROMPT),
                "profile": "interactive", "release": data.get("release", session["release_selector"]), "session_id": session["session_id"],
                "target": {"kind": "device", "device_id": settings["device_id"],
                           "generation": device.product.generation, "grant_id": grant_id},
            })
        except ValidationError as e:
            device.product.revoke(run_id)
            return JSONResponse({"error": str(e)}, status_code=422)
        # A network ambiguity keeps this grant until expiry: retrying create inside
        # CloudClient uses the SAME run/key. Never revoke while an unknown run may be active.
        try:
            return await device.cloud.create(body.model_dump(mode="json"))
        except httpx.HTTPStatusError:
            device.product.revoke(run_id)  # a definitive rejection created no unknown run
            raise

    @app.get("/api/runs/{run_id}")
    async def run(run_id: str):
        return await device.cloud.request("GET", f"/v1/runs/{run_id}")

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, after: int = 0):
        return await device.cloud.request("GET", f"/v1/runs/{run_id}/events", params={"after": after})

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel(run_id: str):
        # Immediate local stop, even if the cloud request fails. Already committed
        # effects remain visible and will be included in final reconciliation.
        device.product.revoke(run_id)
        return await device.cloud.request("POST", f"/v1/runs/{run_id}/cancel")

    @app.get("/api/reports/{artifact_id}")
    async def report(artifact_id: str):
        for item in device.product.inspect()["reports"]:
            if item["artifact_id"] == artifact_id:
                return JSONResponse(item["content"], headers={"Content-Disposition": f'attachment; filename="{artifact_id}.json"'})
        return JSONResponse({"error": "Not found"}, status_code=404)

    app.mount("/", device.mcp.app)  # standard /mcp endpoint, after local UI routes
    return app
