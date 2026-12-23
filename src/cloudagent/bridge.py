"""Episode-local sampler adapter, owned by the trainer, NOT an agent runtime.

The journal commits the actual upstream reply before exposing it to the cloud.
An interrupted pending call is ambiguous and is never silently resampled.
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .common import DomainError, canonical, connect, digest, transaction
from .models import fixture_response


def raw_trace_available(response: dict) -> bool:
    if not isinstance(response, dict) or response.get("fixture"):
        return False
    try:
        if len(response.get("choices", [])) != 1:
            return False
        choice = response["choices"][0]
        prompt = response.get("prompt_token_ids") or choice.get("prompt_token_ids")
        generated = choice["token_ids"]
        probs = choice["logprobs"]["content"]
        return (isinstance(prompt, list) and bool(prompt) and isinstance(generated, list) and bool(generated)
                and all(type(t) is int and t >= 0 for t in prompt + generated)
                and len(probs) == len(generated)
                and all(type(p["logprob"]) in (int, float) and math.isfinite(p["logprob"]) for p in probs))
    except (KeyError, TypeError, IndexError):
        return False


def verify_sample_row(row, model, policy_epoch, allow_fixture):
    try:
        raw, receipt = json.loads(row["response"]), json.loads(row["receipt"])
        request, upstream = json.loads(row["request"]), json.loads(row["upstream_request"])
        trace_ok = raw_trace_available(raw)
        expected = {"call_id": row["id"], "wire_request_digest": digest(request),
            "upstream_request_digest": digest(upstream), "response_digest": digest(raw),
            "policy_epoch": policy_epoch, "kind": "lightning_raw_tokens" if trace_ok else "protocol_fixture",
            "raw_trace_available": trace_ok}
        if (row["state"] != "complete" or receipt != expected or row["request_digest"] != digest(request)
                or upstream != {**request, "model": model}
                or not (trace_ok or (allow_fixture and raw.get("fixture") is True))):
            raise ValueError("journal mismatch")
        return receipt
    except (ValueError, TypeError, KeyError) as e:
        raise DomainError("TRACE_JOURNAL_CORRUPT", "Stored request/reply no longer matches its receipt") from e


class SamplingBridge:
    def __init__(self, path: Path, upstream: str, upstream_token: str, model: str,
                 policy_epoch: str, *, allow_fixture: bool = False):
        self.db = connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS samples(
                id TEXT PRIMARY KEY, request_digest TEXT NOT NULL, state TEXT NOT NULL,
                response TEXT, receipt TEXT);
        """)
        self.upstream, self.upstream_token, self.model = upstream, upstream_token, model
        self.policy_epoch, self.allow_fixture = policy_epoch, allow_fixture
        self.token = secrets.token_urlsafe(32)
        self.lock = asyncio.Lock()
        columns = {r[1] for r in self.db.execute("PRAGMA table_info(samples)")}
        for column in ("request", "upstream_request"):
            if column not in columns:
                self.db.execute(f"ALTER TABLE samples ADD COLUMN {column} TEXT")
        self.db.execute("CREATE TABLE IF NOT EXISTS session(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        identity = digest({"upstream": upstream, "model": model, "epoch": policy_epoch, "fixture": allow_fixture})
        row = self.db.execute("SELECT value FROM session WHERE key='identity'").fetchone()
        if row and row[0] != identity:
            self.db.close()
            raise DomainError("SAMPLER_CONTEXT_MISMATCH", "Journal belongs to a different sampling context")
        self.db.execute("INSERT OR IGNORE INTO session VALUES ('identity',?)", (identity,))
        self.db.execute("INSERT OR IGNORE INTO session VALUES ('state','open')")
        self.client = httpx.AsyncClient(timeout=40, trust_env=False, follow_redirects=False)
        self.closed = False

    async def sample(self, call_id: str, body: dict) -> dict:
        async with self.lock:
            if self.db.execute("SELECT value FROM session WHERE key='state'").fetchone()[0] != "open":
                raise DomainError("SAMPLER_SEALED", "No new calls after evidence sealing")
            if body.get("model", self.model) != self.model or body.get("n", 1) != 1 or body.get("stream", False):
                raise DomainError("SAMPLING_REQUEST_UNSUPPORTED", "Pinned model, n=1 and non-streaming are required")
            upstream_body = {**body, "model": self.model}
            fingerprint = digest(body)
            row = self.db.execute("SELECT * FROM samples WHERE id=?", (call_id,)).fetchone()
            if row:
                if row["request_digest"] != fingerprint:
                    raise DomainError("SAMPLING_ID_CONFLICT", "Request ID reused with different model input")
                if row["state"] != "complete":
                    raise DomainError("AMBIGUOUS_SAMPLE", "Previous generation has no committed receipt; abort attempt")
                item = self.verify_row(row)
                return {**json.loads(row["response"]), "_cloudagent": item}
            with transaction(self.db):
                self.db.execute("INSERT INTO samples(id,request_digest,state,request,upstream_request) VALUES (?,?,?,?,?)",
                    (call_id, fingerprint, "pending", canonical(body), canonical(upstream_body)))
            try:
                response = await asyncio.wait_for(self.client.post(self.upstream.rstrip("/") + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.upstream_token}, json=upstream_body), timeout=40)
                response.raise_for_status()
                raw = response.json()
            except (httpx.HTTPError, ValueError, TimeoutError) as e:
                raise DomainError("UPSTREAM_SAMPLE_UNCERTAIN", f"Upstream failed ({type(e).__name__}); no retry") from e
            # Preserve invalid generated argument strings. Parsing/reward happens
            # downstream; do not turn policy mistakes into dropped samples here.
            trace_ok = raw_trace_available(raw)
            if not trace_ok and not (self.allow_fixture and raw.get("fixture") is True):
                with transaction(self.db):
                    self.db.execute("UPDATE samples SET response=?,state='invalid_trace' WHERE id=?", (canonical(raw), call_id))
                raise DomainError("MISSING_RAW_TRACE", "Training requires original token IDs and aligned logprobs")
            receipt = {"call_id": call_id, "wire_request_digest": fingerprint, "upstream_request_digest": digest(upstream_body), "response_digest": digest(raw),
                       "policy_epoch": self.policy_epoch, "kind": "lightning_raw_tokens" if trace_ok else "protocol_fixture",
                       "raw_trace_available": trace_ok}
            with transaction(self.db):
                self.db.execute("UPDATE samples SET state='complete',response=?,receipt=? WHERE id=?",
                                (canonical(raw), canonical(receipt), call_id))
            return {**raw, "_cloudagent": receipt}

    def verify_row(self, row):
        return verify_sample_row(row, self.model, self.policy_epoch, self.allow_fixture)

    async def seal(self, expected: list[dict]) -> dict:
        async with self.lock:
            # Persist closure BEFORE validating. Even a rejected or interrupted
            # seal can never reopen the journal for more samples.
            with transaction(self.db):
                prior = self.db.execute("SELECT value FROM session WHERE key='expected'").fetchone()
                if prior and prior[0] != digest(expected):
                    raise DomainError("TRACE_SET_MISMATCH", "Seal cannot use a different accepted call set")
                self.db.execute("UPDATE session SET value='closing' WHERE key='state'")
                self.db.execute("INSERT OR IGNORE INTO session VALUES ('expected',?)", (digest(expected),))
            rows = self.db.execute("SELECT * FROM samples ORDER BY rowid").fetchall()
            if ([r["id"] for r in rows] != [r.get("call_id") for r in expected]
                    or any(r["state"] != "complete" for r in rows)):
                raise DomainError("TRACE_SET_MISMATCH", "Cloud accepted calls differ from the sampler journal")
            actual = [self.verify_row(row) for row in rows]
            for row, item, wanted in zip(rows, actual, expected):
                if any(wanted.get(field) != value for field, value in item.items()):
                    raise DomainError("TRACE_RECEIPT_MISMATCH", "Accepted request/response differs from sampled evidence")
                # Cloud's logical request precedes the explicit model binding.
                if "request_digest" in wanted:
                    request = json.loads(row["request"])
                    if wanted["request_digest"] != digest({k: v for k, v in request.items() if k != "model"}):
                        raise DomainError("TRACE_RECEIPT_MISMATCH", "Logical runtime request differs from the wire request")
            manifest = {"schema": "sampling-manifest/2", "calls": actual,
                "raw_trace_complete": bool(actual) and all(r["raw_trace_available"] for r in actual),
                "policy_epoch": self.policy_epoch, "model": self.model, "sealed": True, "accepted_digest": digest(expected)}
            with transaction(self.db):
                self.db.execute("UPDATE session SET value='sealed' WHERE key='state'")
                self.db.execute("INSERT OR REPLACE INTO session VALUES ('manifest',?)", (canonical(manifest),))
            return manifest

    async def close(self):
        if self.closed:
            return
        self.closed = True
        await self.client.aclose()
        self.db.close()


def verify_saved_journal(path: Path, manifest: dict, accepted: list[dict]):
    db = connect(path, create=False)
    try:
        state = db.execute("SELECT value FROM session WHERE key='state'").fetchone()
        stored = db.execute("SELECT value FROM session WHERE key='manifest'").fetchone()
        if not state or state[0] != "sealed" or not stored or json.loads(stored[0]) != manifest:
            raise DomainError("TRACE_JOURNAL_CORRUPT", "Manifest is not the durable sealed journal result")
        rows = db.execute("SELECT * FROM samples ORDER BY rowid").fetchall()
        actual = [verify_sample_row(r, manifest["model"], manifest["policy_epoch"], False) for r in rows]
        if (manifest["accepted_digest"] != digest(accepted) or actual != manifest["calls"] or
                [r["call_id"] for r in actual] != [r["call_id"] for r in accepted]):
            raise DomainError("TRACE_JOURNAL_CORRUPT", "Reward evidence differs from the sealed sampling journal")
    finally:
        db.close()


def bridge_app(bridge: SamplingBridge) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.loop = asyncio.get_running_loop()
        try:
            yield
        finally:
            await bridge.close()

    app = FastAPI(title="Episode sampling bridge", lifespan=lifespan)

    @app.exception_handler(DomainError)
    async def domain_error(request, error):
        return JSONResponse(error.as_dict(), status_code=error.status)

    @app.post("/v1/chat/completions")
    async def sample_route(request: Request):
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(token, bridge.token):
            raise DomainError("UNAUTHENTICATED", "Episode token required", 401)
        call_id = request.headers.get("x-cloudagent-call-id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", call_id):
            raise DomainError("CALL_ID_REQUIRED", "Stable per-call identity required", 400)
        return await bridge.sample(call_id, await request.json())

    return app


def fixture_app(variant: str = "good") -> FastAPI:
    app = FastAPI(title="Protocol fixture (not a model)")

    @app.post("/v1/chat/completions")
    async def fixture(request: Request):
        return fixture_response(await request.json(), variant)

    return app
