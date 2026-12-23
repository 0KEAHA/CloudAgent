from __future__ import annotations

import asyncio
import fcntl
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .common import DomainError, digest, now, private_dir
from .contracts import DEFAULT_ORDERS, BindingRequest, RunRequest, SessionRequest
from .engine import DeviceHub, Engine
from .execution import DeviceUnavailable
from .knowledge_reader import authorize_knowledge
from .models import validate_endpoint
from .run_feedback import RunFeedbackWorker
from .runtime import Releases
from .store import RunStore


def public_run(doc: dict) -> dict:
    return {"run_id": doc["id"], "state": doc["state"], "profile": doc["request"]["profile"],
            "release_id": doc["release"]["id"], "release_name": doc["release"]["name"],
            "call_count": doc["call_count"], "operation_count": doc["operation_count"],
            "cancel_requested": doc.get("cancel_requested", False), "created_at": doc["created_at"],
            "termination": doc.get("termination"), "error": doc.get("error"), "answer": doc.get("answer"),
            "receipt": doc.get("receipt"), "session_id": doc.get("session_id"),
            "prompt": doc["request"]["prompt"]}


def create_app(directory: Path, settings: dict, *, run_scheduler: bool = True, runtimes=None, executions=None, model=None,
               readers=None, lesson_sources=None, feedback_subscriptions=None) -> FastAPI:
    private_dir(directory)
    store = RunStore(directory / "control.sqlite")
    releases, hub = Releases(runtimes, readers=readers, lesson_sources=lesson_sources), DeviceHub()
    if pinned_alias := store.get_config("stable_release"):
        releases.aliases["stable"] = pinned_alias
    production_binding = dict(settings["production_model"])
    training_devices = settings.get("training_devices", {})
    if settings["device_id"] in training_devices:
        raise ValueError("Training devices must be separate from the production device")
    device_tokens = {settings["device_id"]: settings["device_token"], **training_devices}
    if key_env := production_binding.pop("token_env", None):
        production_binding["token"] = os.environ[key_env]
    engine = Engine(store, releases, hub, directory,
                    settings.get("interactive_slots", 1), settings.get("training_slots", 2),
                    executions=executions, model=model, device_token=device_tokens)
    feedback_workers = {name: RunFeedbackWorker(store, name, sub)
                        for name, sub in (feedback_subscriptions or {}).items()}

    @asynccontextmanager
    async def lifespan(app):
        if any(w.subscription.source not in releases.lesson_sources.values() for w in feedback_workers.values()):
            raise ValueError("Register each feedback source as a consumable lesson release before startup")
        lock = (directory / "scheduler.lock").open("a")
        try:
            # Fail loudly instead of accidentally running two unfenced schedulers.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            lock.close()
            raise RuntimeError("One scheduler per control database; do not use uvicorn --workers > 1") from e
        task = asyncio.create_task(engine.scheduler()) if run_scheduler else None
        app.state.scheduler_task = task
        feedback_tasks = [asyncio.create_task(w.serve()) for w in feedback_workers.values()] if run_scheduler else []
        try:
            yield
        finally:
            for feedback_task in feedback_tasks:
                feedback_task.cancel()
            await asyncio.gather(*feedback_tasks, return_exceptions=True)
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            else:
                await engine.close()
            store.close()
            lock.close()

    app = FastAPI(title="CloudAgent hosted run service", version="0.4.0", lifespan=lifespan)
    app.state.store, app.state.engine, app.state.releases, app.state.hub = store, engine, releases, hub
    app.state.feedback_workers = feedback_workers

    @app.exception_handler(DomainError)
    async def domain_error(request, error: DomainError):
        return JSONResponse(error.as_dict(), status_code=error.status)

    def principal(request: Request) -> dict:
        provided = request.headers.get("authorization", "").removeprefix("Bearer ")
        roles = [("user", "demo-user"), ("trainer", "demo-trainer"), ("admin", "operator")]
        for role, subject in roles:
            if provided and secrets.compare_digest(provided, settings[role + "_token"]):
                return {"role": role, "subject": subject}
        raise DomainError("UNAUTHENTICATED", "A scoped service credential is required", 401)

    @app.get("/health")
    async def health():
        if run_scheduler and (getattr(app.state, "scheduler_task", None) is None or app.state.scheduler_task.done()):
            raise DomainError("SCHEDULER_UNAVAILABLE", "Scheduler is not running", 503)
        return {"status": "ok", "service": "cloudagent", "scheduler": "single-process",
                "model_mode": settings["production_model"]["kind"]}

    @app.get("/v1/releases")
    async def release_list(actor=Depends(principal)):
        fields = ("id", "name", "runtime_build", "checkpoint_schema", "product_schema", "tool_schema", "model_capabilities", "runtime_id", "runtime_state_schema", "execution_protocol", "mcp_tool_schema", "memory_policy")
        return {"aliases": releases.aliases,
                "releases": [{k: item[k] for k in fields} for item in releases.items.values()]}

    @app.get("/v1/runs/{run_id}/experience-feedback")
    async def experience_feedback(run_id: str, actor=Depends(principal)):
        doc = store.load(run_id, actor["subject"])
        statuses = {name: value for name, worker in feedback_workers.items()
                    if (value := worker.status(doc)) is not None}
        return {"run_id": run_id, "subscriptions": statuses,
                "consistency": "Experience publication is asynchronous; new runs use the committed version at admission."}

    @app.post("/v1/releases/stable/{name}")
    async def move_alias(name: str, actor=Depends(principal)):
        if actor["role"] != "admin":
            raise DomainError("FORBIDDEN", "Only the operator can change a release alias", 403)
        releases.aliases["stable"] = releases.resolve(name)["id"]
        store.set_config("stable_release", releases.aliases["stable"])
        return {"stable": releases.aliases["stable"]}

    @app.post("/v1/bindings", status_code=201)
    async def bind(request: BindingRequest, actor=Depends(principal)):
        if actor["role"] != "trainer":
            raise DomainError("FORBIDDEN", "Only training clients can bind a policy", 403)
        validate_endpoint(request.endpoint, allowed_origins=settings.get("allowed_model_origins", []),
                          development_loopback=settings.get("development_loopback_models", False))
        binding = {**request.model_dump(exclude={"ttl_seconds"}), "id": "binding_" + uuid4().hex,
                   "owner": actor["subject"], "kind": "bridge", "expires_at": now() + request.ttl_seconds}
        store.bind(binding)
        return {"binding_id": binding["id"], "expires_at": binding["expires_at"]}

    def conversation_actor(actor):
        if actor["role"] != "user":
            raise DomainError("FORBIDDEN", "Only users can access interactive conversations", 403)

    def public_session(session):
        return {k: v for k, v in session.items() if k not in {"owner", "messages"}}

    async def resolve_for_target(selector, owner, target, run_id=None):
        source = releases.lesson_sources.get(selector)
        if source is not None and getattr(source, "requires_environment_refresh", False):
            await source.refresh_for(owner, target)
        return releases.resolve(selector, run_id=run_id)

    @app.post("/v1/sessions")
    async def create_session(request: SessionRequest, actor=Depends(principal)):
        conversation_actor(actor)
        if request.device_id != settings["device_id"]:
            raise DomainError("TARGET_FORBIDDEN", "Device is not assigned to this principal", 403)
        raw = request.model_dump(mode="json")
        if existing := store.sessions.existing(actor["subject"], raw):
            return public_session(existing)
        manifest = await resolve_for_target(request.release, actor["subject"],
            {"kind": "device", "device_id": request.device_id, "generation": request.generation})
        session, created = store.sessions.create(actor["subject"], raw, manifest)
        return JSONResponse(public_session(session), status_code=201 if created else 200)

    @app.get("/v1/sessions")
    async def list_sessions(device_id: str | None = None, actor=Depends(principal)):
        conversation_actor(actor)
        return {"sessions": [public_session(s) for s in store.sessions.list(actor["subject"], device_id)]}

    @app.get("/v1/sessions/{session_id}")
    async def get_session(session_id: str, actor=Depends(principal)):
        conversation_actor(actor)
        session = store.sessions.load(session_id, actor["subject"])
        return {**public_session(session), "turns": store.sessions.turns(session_id, actor["subject"])}

    @app.get("/v1/sessions/{session_id}/messages")
    async def session_messages(session_id: str, after: int = Query(0, ge=0),
                               limit: int = Query(200, ge=1, le=500), actor=Depends(principal)):
        conversation_actor(actor)
        return store.sessions.messages(session_id, actor["subject"], after, limit)

    @app.post("/v1/runs")
    async def create_run(request: RunRequest, actor=Depends(principal)):
        expected_role = "trainer" if request.profile == "training" else "user"
        if actor["role"] != expected_role:
            raise DomainError("PROFILE_FORBIDDEN", "Credential cannot use this execution profile", 403)
        if request.target.kind == "device":
            allowed = training_devices if request.profile == "training" else {settings["device_id"]}
            if request.target.device_id not in allowed:
                raise DomainError("TARGET_FORBIDDEN", "Device is not assigned to this principal", 403)
            if request.profile == "training":
                orders = request.orders if request.orders is not None else DEFAULT_ORDERS
                if request.target.input_digest != digest([o.model_dump() for o in orders]):
                    raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Device input differs from the training task")
        raw = request.model_dump(mode="json")
        if existing := store.existing_create(actor["subject"], raw):
            return JSONResponse(public_run(existing), status_code=200)
        session = None
        if request.session_id:
            session = store.sessions.load(str(request.session_id), actor["subject"], include_messages=True)
            selector = request.release if "release" in request.model_fields_set else session["release_selector"]
            manifest = await resolve_for_target(selector, actor["subject"], request.target.model_dump(), str(request.run_id))
        else:
            manifest = await resolve_for_target(request.release, actor["subject"], request.target.model_dump(), str(request.run_id))
        if request.target.kind not in manifest.get("execution_targets", ["device", "sandbox"]):
            raise DomainError("EXECUTION_TARGET_UNSUPPORTED", "Release has no adapter for this execution target", 422)
        if request.profile == "training" and ((request.workflow_seed is not None)
                                               != (manifest.get("product_kind") == "workflow")):
            raise DomainError("PRODUCT_INPUT_MISMATCH", "Product release and submitted input schema differ", 422)
        authorize_knowledge(manifest, actor["subject"], raw)
        pinned_binding = None
        binding_id = request.binding_id
        if request.profile == "interactive":
            binding_id = "production_" + str(request.run_id)
            pinned_binding = {**production_binding, "id": binding_id, "owner": actor["subject"],
                              "run_id": str(request.run_id)}
        runtime = releases.runtimes.resolve(manifest)
        initial_state = runtime.initial(request.prompt, manifest, session["messages"]) if session else runtime.initial(request.prompt, manifest)
        doc = {"id": str(request.run_id), "owner": actor["subject"], "request": raw,
               "release": manifest, "state": "QUEUED", "created_at": now(),
               "queue_deadline": now() + request.queue_seconds, "started_at": None,
               "target": request.target.model_dump(), "checkpoint_schema": 2, "binding_id": binding_id,
               "runtime_state": initial_state, "operation_receipts": [],
               "pending": {}, "model_receipts": [], "call_count": 0, "operation_count": 0}
        if session:
            doc.update(session_id=session["session_id"], session_version=session["version"],
                       session_context_length=len(runtime.messages(initial_state)) - 1)
        result, created = store.create(doc, raw, pinned_binding)
        return JSONResponse(public_run(result), status_code=201 if created else 200)

    @app.get("/v1/runs")
    async def list_runs(actor=Depends(principal)):
        return {"runs": [public_run(d) for d in store.list_runs(actor["subject"])]}

    @app.get("/v1/runs/{run_id}")
    async def get_run(run_id: str, actor=Depends(principal)):
        return public_run(store.load(run_id, actor["subject"]))

    @app.get("/v1/runs/{run_id}/events")
    async def get_events(run_id: str, after: int = 0, actor=Depends(principal)):
        store.load(run_id, actor["subject"])
        events = store.events(run_id, after)
        return {"events": events, "cursor": events[-1]["sequence"] if events else after}

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel(run_id: str, actor=Depends(principal)):
        store.cancel(run_id, actor["subject"])
        return public_run(store.load(run_id, actor["subject"]))

    @app.post("/v1/devices/{device_id}/tools/refresh")
    async def refresh_device_tools(device_id: str, actor=Depends(principal)):
        if actor["role"] not in {"user", "admin"} or device_id != settings["device_id"]:
            raise DomainError("FORBIDDEN", "Credential cannot refresh this device catalog", 403)
        if not hub.online(device_id):
            raise DomainError("DEVICE_OFFLINE", "Device is not connected", 503)
        port = engine.executions["device"]
        peer = port.peer({"target": {"device_id": device_id}})
        try:
            await peer.request(None, refresh=True)
        except DeviceUnavailable as error:
            raise DomainError("DEVICE_OFFLINE", "Device disconnected during catalog refresh", 503) from error
        return {"tools": [tool.model_dump(by_alias=True) for tool in peer.catalog]}

    @app.websocket("/v1/devices/{device_id}/connect")
    async def connect_device(ws: WebSocket, device_id: str):
        token = ws.headers.get("authorization", "").removeprefix("Bearer ")
        if device_id not in device_tokens or not token or not secrets.compare_digest(token, device_tokens[device_id]):
            await ws.close(code=1008)
            return
        await ws.accept()
        await hub.attach(device_id, ws)
        try:
            while True:
                data = await ws.receive_json()
                if data.get("kind") == "http.response":
                    hub.receive(device_id, ws, data)
        except (WebSocketDisconnect, RuntimeError, ValidationError, ValueError):
            pass
        finally:
            hub.detach(device_id, ws)

    return app
