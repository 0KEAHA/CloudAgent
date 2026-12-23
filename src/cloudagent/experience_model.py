"""Metered evaluation ModelPort. Journals exact public requests, never credentials.

This intentionally records production API evidence, NOT RL token/logprob traces.
An unknown request is retained and charged a conservative reservation; no retry.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx

from .common import DomainError, canonical, connect, digest, transaction
from .context_policy import CONTEXT_LIMIT, enforce_context


def read_env(path: Path) -> dict:
    values = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if sep:
            values[key.strip().removeprefix("export ")] = value.strip().strip("\"'")
    return values


class MeteredModel:
    def __init__(self, directory: Path, env_path: Path, *, model="deepseek-flash", budget=2.0,
                 thinking="disabled"):
        if thinking not in {"enabled", "disabled"}:
            raise ValueError("Explicitly select enabled or disabled thinking for this experiment")
        env = read_env(env_path)
        self.endpoint = env["BASE_URL"].rstrip("/")
        self.token = env.get("DEEPSEEK_APIKEY") or env.get("DEEPSEEK")
        if not self.token:
            raise ValueError("Configure DEEPSEEK_APIKEY (or legacy DEEPSEEK) in the supplied env file")
        self.model, self.budget = model, budget
        self.thinking = thinking
        if self.endpoint not in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
            raise ValueError("This tariff/mode adapter is verified for the official DeepSeek endpoint only")
        self.db = connect(directory / "model-calls.sqlite")
        self.lock = threading.RLock()
        self.phases = {}
        self.db.executescript("""CREATE TABLE IF NOT EXISTS calls(
            id TEXT PRIMARY KEY, phase TEXT NOT NULL, state TEXT NOT NULL,
            request TEXT NOT NULL, response TEXT, reserved REAL NOT NULL,
            cost_low REAL, cost_high REAL, elapsed REAL, error TEXT);
        """)
        self.db.execute("CREATE TABLE IF NOT EXISTS context_checks("
                        "call_id TEXT PRIMARY KEY, preflight TEXT NOT NULL, actual_total INTEGER)")

    def register(self, binding_id: str, phase: str):
        self.phases[binding_id] = phase

    def fatal_provider_error(self):
        with self.lock:
            row = self.db.execute("SELECT error FROM calls WHERE error IN "
                                  "('HTTPStatusError:401','HTTPStatusError:402','HTTPStatusError:403') LIMIT 1").fetchone()
            return row[0] if row else None

    async def call(self, body: dict, phase: str, call_id: str | None = None) -> dict:
        if self.db.execute("SELECT 1 FROM calls WHERE cost_high>reserved LIMIT 1").fetchone():
            raise DomainError("EXPERIMENT_RESERVATION_UNDERESTIMATED", "Actual cost exceeded its reservation; audit before continuing")
        if self.db.execute("SELECT 1 FROM context_checks WHERE actual_total>? LIMIT 1",
                           (CONTEXT_LIMIT,)).fetchone():
            raise DomainError("EXPERIMENT_CONTEXT_LIMIT", "Provider usage exceeded 256k; audit before continuing")
        fatal = self.fatal_provider_error()
        if fatal:
            reason = "Insufficient provider balance" if fatal == "HTTPStatusError:402" else "Authentication failed"
            raise DomainError("EXPERIMENT_PROVIDER_STOPPED", reason + "; preserve this journal and start a linked attempt after recovery")
        call_id = call_id or "aux_" + uuid4().hex
        # The operator freezes the mode; a prompt/body cannot silently change it.
        # max_tokens reserves the complete output, including reasoning tokens.
        # DeepSeek ignores temperature in thinking mode: do not claim determinism.
        wire = {**body, "model": self.model, "thinking": {"type": self.thinking}, "temperature": 0,
                "max_tokens": body.get("max_tokens", 1024), "stream": False}
        text = canonical(wire)
        if "PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT" in text:
            raise ValueError("Oracle canary reached model boundary")
        context = enforce_context(wire)
        # Reuse the pinned vocabulary/framing estimate instead of charging each
        # UTF-8 byte as a token again. The context adapter still falls back to a
        # byte upper bound when the tokenizer is unavailable. Assume ALL miss;
        # the 10% margin is engineering tolerance, never promised cache reuse.
        reserve = (context["estimated_prompt_tokens"] * .30 + wire["max_tokens"] * 1.20) / 1e6 * 1.10
        context["cost_reservation"] = {"input_tokens": context["estimated_prompt_tokens"],
            "output_tokens": wire["max_tokens"], "margin": 1.10, "cache_assumption": "all_miss",
            "usd_high": reserve, "policy": "context-estimate-plus-ten-percent/1"}
        with self.lock, transaction(self.db):
            spent = self.db.execute("SELECT COALESCE(SUM(COALESCE(cost_high,reserved)),0) FROM calls").fetchone()[0]
            if spent + reserve > self.budget:
                raise DomainError("EXPERIMENT_BUDGET", "Stop before the next call; retain partial results")
            self.db.execute("INSERT INTO calls(id,phase,state,request,reserved) VALUES (?,?,?,?,?)",
                            (call_id, phase, "pending", text, reserve))
            self.db.execute("INSERT INTO context_checks VALUES (?,?,NULL)", (call_id, canonical(context)))
        start = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=90, trust_env=False, follow_redirects=False) as client:
                response = await client.post(self.endpoint + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.token}, json=wire)
                response.raise_for_status()
                raw = response.json()
            usage = raw.get("usage", {})
            if not {"prompt_tokens", "completion_tokens"}.issubset(usage):
                raise ValueError("Missing usage; cannot silently price as zero")
            hit = usage.get("prompt_cache_hit_tokens", 0)
            if (any(type(v) is not int or v < 0 for v in (usage["prompt_tokens"], usage["completion_tokens"], hit))
                    or hit > usage["prompt_tokens"]):
                raise ValueError("Invalid token usage; cannot claim known cost")
            miss = usage.get("prompt_cache_miss_tokens", usage["prompt_tokens"] - hit)
            if type(miss) is not int or miss < 0 or hit + miss != usage["prompt_tokens"]:
                raise ValueError("Inconsistent cache usage; cannot claim known cost")
            high = ((usage["prompt_tokens"] - hit) * .30 + hit * .006 + usage["completion_tokens"] * 1.20) / 1e6
            observed_total = usage["prompt_tokens"] + max(wire["max_tokens"], usage["completion_tokens"])
            with self.lock, transaction(self.db):
                self.db.execute("UPDATE calls SET state='complete',response=?,cost_low=?,cost_high=?,elapsed=? WHERE id=?",
                                (canonical(raw), high / 2, high, time.monotonic() - start, call_id))
                self.db.execute("UPDATE context_checks SET actual_total=? WHERE call_id=?",
                                (observed_total, call_id))
        except Exception as exc:
            # No response body, URL query or Authorization in exceptions/journal.
            error = type(exc).__name__
            if isinstance(exc, httpx.HTTPStatusError):
                error += f":{exc.response.status_code}"
            with self.lock, transaction(self.db):
                self.db.execute("UPDATE calls SET state='uncertain',error=?,elapsed=? WHERE id=?",
                                (error, time.monotonic() - start, call_id))
            raise DomainError("MODEL_UNAVAILABLE_OR_UNCERTAIN", error) from None
        if observed_total > CONTEXT_LIMIT:
            # Keep completed usage and cost: this is protocol failure, not an
            # unknown provider outcome or free failed sample.
            raise DomainError("EXPERIMENT_CONTEXT_LIMIT", "Provider usage exceeded 256k; receipt retained")
        if high > reserve:
            raise DomainError("EXPERIMENT_RESERVATION_UNDERESTIMATED", "Actual cost exceeded its reservation; receipt and cost retained")
        return raw

    async def sample(self, binding, body, call_id):
        phase = self.phases[binding["id"]]
        response = await self.call(body, phase, call_id)
        return response, {"call_id": call_id, "kind": "production_api", "response_digest": digest(response),
                          "policy_epoch": response.get("model", self.model), "raw_trace_available": False}

    async def structured(self, prompt: str, payload: dict, schema: dict, phase: str) -> dict:
        raw = await self.call({"messages": [{"role": "system", "content": prompt + "\nJSON schema:\n" + canonical(schema)},
            {"role": "user", "content": canonical(payload)}], "response_format": {"type": "json_object"},
            "max_tokens": 1200}, phase)
        return json.loads(raw["choices"][0]["message"]["content"])

    def costs(self, prefix: str = "", stage: str | None = None) -> dict:
        with self.lock:
            rows = self.db.execute("SELECT * FROM calls WHERE substr(phase,1,?)=?", (len(prefix), prefix)).fetchall()
            if stage:
                rows = [r for r in rows if stage in r["phase"].split("/")]
            return {"calls": len(rows), "usd_low": sum(r["cost_low"] or 0 for r in rows),
                "usd_high": sum(r["cost_high"] or 0 for r in rows),
                "uncertain_calls": sum(r["state"] != "complete" for r in rows),
                "uncertain_reservation_usd": sum(r["reserved"] for r in rows if r["state"] != "complete"),
                "seconds": sum(r["elapsed"] or 0 for r in rows)}

    async def close(self):
        # The evaluator reads the journal after Engine closes. Caller owns DB lifetime.
        pass
