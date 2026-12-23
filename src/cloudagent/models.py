from __future__ import annotations

import json
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from .common import DomainError, digest, now


def validate_endpoint(endpoint: str, *, allowed_origins: list[str], development_loopback: bool):
    parsed = urlsplit(endpoint)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise DomainError("MODEL_ROUTE_DENIED", "Endpoint must not contain credentials, query or fragment", 403)
    is_dev = development_loopback and parsed.hostname == "127.0.0.1" and parsed.scheme == "http"
    if not is_dev and (parsed.scheme != "https" or origin not in allowed_origins):
        raise DomainError("MODEL_ROUTE_DENIED", "Register an HTTPS origin with the service operator first", 403)
    if not parsed.path.endswith("/v1"):
        raise DomainError("MODEL_ROUTE_DENIED", "Expected an explicit Chat API base ending in /v1", 403)


async def sample(binding: dict, body: dict, call_id: str, client: httpx.AsyncClient) -> tuple[dict, dict]:
    if binding["expires_at"] < now():
        raise DomainError("MODEL_BINDING_EXPIRED", "No fallback is permitted after model binding expiry")
    if binding["kind"] == "fixture":
        response = fixture_response(body)
        return response, {"call_id": call_id, "kind": "protocol_fixture", "response_digest": digest(response),
                          "policy_epoch": "fixture", "raw_trace_available": False}
    headers = {"Authorization": "Bearer " + binding["token"], "X-CloudAgent-Call-ID": call_id}
    wire_body = {**body, "model": binding["model"]}
    try:
        # No automatic SDK retries and no redirects: an ambiguous generation is not
        # silently replaced by a second independent sample.
        r = await client.post(binding["endpoint"].rstrip("/") + "/chat/completions", headers=headers,
                              json=wire_body)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise DomainError("MODEL_UNAVAILABLE_OR_UNCERTAIN", f"Model request failed ({type(e).__name__}); no retry/fallback") from e
    metadata = data.pop("_cloudagent", {})
    if binding["kind"] == "bridge":
        if metadata.get("call_id") != call_id or metadata.get("policy_epoch") != binding["policy_epoch"]:
            raise DomainError("SAMPLING_RECEIPT_MISMATCH", "Bridge receipt does not match this call/binding")
        if (metadata.get("wire_request_digest") != digest(wire_body) or
                metadata.get("upstream_request_digest") != digest(wire_body)):
            raise DomainError("SAMPLING_RECEIPT_MISMATCH", "Receipt belongs to a different model request")
        if metadata.get("response_digest") != digest(data):
            raise DomainError("SAMPLING_RECEIPT_MISMATCH", "Bridge response digest mismatch")
        receipt = metadata
    else:
        receipt = {"call_id": call_id, "kind": "production_api", "response_digest": digest(data),
                   "policy_epoch": binding["model"], "raw_trace_available": False}
    return data, receipt


def fixture_response(body: dict, variant: str = "good") -> dict:
    """Deterministic protocol fixture, deliberately no token IDs or logprobs.

    It reads real tool observations. It is NOT a language model or trainable policy.
    """
    messages = body["messages"]
    # The fixture exercises this turn only; prior conversation remains in the
    # actual request and is inspected separately by continuation regressions.
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
    messages = messages[last_user:]
    actions, observations = [], {}
    for message in messages:
        for call in message.get("tool_calls", []):
            actions.append(call)
        if message.get("role") == "tool":
            observations[message["tool_call_id"]] = json.loads(message["content"])
    successes = {}
    for call in actions:
        obs = observations.get(call["id"], {})
        if obs.get("ok"):
            successes[call["function"]["name"].replace("_", ".", 1)] = obs
    name, args = None, {}
    metric = "gross_revenue" if variant == "wrong_metric" else "net_revenue"
    if variant == "malformed_once" and not actions:
        name, args = "data.aggregate", '{"metric":'
    elif "metric.lookup" not in successes:
        name, args = "metric.lookup", {"name": "net_revenue"}
    elif "project.describe" not in successes:
        name = "project.describe"
    elif "data.aggregate" not in successes:
        name, args = "data.aggregate", {"group_by": "region", "metric": metric}
    elif "change.prepare" not in successes:
        name, args = "change.prepare", {"title": "地区净收入分析", "query": {"group_by": "region", "metric": metric},
                                         "expected_revision": successes["project.describe"]["revision"]}
    elif "change.commit" not in successes:
        name, args = "change.commit", {"plan_id": successes["change.prepare"]["plan_id"],
                                       "expected_revision": successes["project.describe"]["revision"]}
    elif "report.export" not in successes:
        name, args = "report.export", {"view_id": successes["change.commit"]["view_id"],
                                       "expected_revision": successes["change.commit"]["revision"]}
    message = {"role": "assistant", "content": "已按工具回执保存视图并导出报告。金额单位为分。"}
    if name:
        message = {"role": "assistant", "content": None, "tool_calls": [{"id": f"call_{len(actions)}",
            "type": "function", "function": {"name": name.replace(".", "_"), "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}]}
    return {"id": f"fixture_{len(messages)}", "object": "chat.completion", "model": "protocol-fixture",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if name else "stop"}],
            "fixture": True}


class ModelPort(Protocol):
    async def sample(self, binding: dict, body: dict, call_id: str) -> tuple[dict, dict]: ...
    async def close(self): ...


class ChatModelPort:
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(45, connect=5), follow_redirects=False, trust_env=False)

    async def sample(self, binding, body, call_id):
        return await sample(binding, body, call_id, self.client)

    async def close(self):
        await self.client.aclose()
