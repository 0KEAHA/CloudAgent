import json

import httpx
import pytest

from cloudagent.bridge import SamplingBridge, raw_trace_available
from cloudagent.common import DomainError, digest


def synthetic_raw_reply(arguments='{"field":'):
    # Synthetic unit-test values only. No model learning result is claimed.
    return {"prompt_token_ids": [101, 102], "choices": [{"token_ids": [103, 104],
        "logprobs": {"content": [{"logprob": -0.4}, {"logprob": -0.7}]},
        "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "tool-1", "type": "function",
            "function": {"name": "data_aggregate", "arguments": arguments}}]}}]}


async def make_bridge(tmp_path, reply):
    bridge = SamplingBridge(tmp_path / "sample.sqlite", "http://upstream/v1", "test-key", "test-model", "epoch-7")
    await bridge.client.aclose()
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    bridge.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return bridge, calls


async def test_bridge_preserves_malformed_generated_args_and_exact_trace(tmp_path):
    raw = synthetic_raw_reply()
    bridge, calls = await make_bridge(tmp_path, raw)
    try:
        result = await bridge.sample("call-a", {"messages": [{"role": "user", "content": "task"}]})
        assert result["choices"] == raw["choices"]
        assert result["_cloudagent"]["raw_trace_available"]
        assert result["_cloudagent"]["response_digest"] == digest(raw)
        manifest = await bridge.seal([result["_cloudagent"]])
        assert manifest["raw_trace_complete"]
    finally:
        await bridge.close()


async def test_sampling_retry_returns_same_receipt_without_resampling(tmp_path):
    bridge, calls = await make_bridge(tmp_path, synthetic_raw_reply())
    try:
        body = {"messages": [{"role": "user", "content": "task"}]}
        first = await bridge.sample("call-a", body)
        assert await bridge.sample("call-a", body) == first
        assert len(calls) == 1
        with pytest.raises(DomainError, match="different model input"):
            await bridge.sample("call-a", {"messages": []})
    finally:
        await bridge.close()


async def test_pending_sample_is_never_blindly_retried(tmp_path):
    bridge, calls = await make_bridge(tmp_path, synthetic_raw_reply())
    try:
        body = {"messages": []}
        bridge.db.execute("INSERT INTO samples(id,request_digest,state) VALUES (?,?,?)", ("call-a", digest(body), "pending"))
        with pytest.raises(DomainError, match="no committed receipt"):
            await bridge.sample("call-a", body)
        assert calls == []
    finally:
        await bridge.close()


async def test_seal_rejects_missing_or_changed_accepted_call(tmp_path):
    bridge, calls = await make_bridge(tmp_path, synthetic_raw_reply())
    try:
        await bridge.sample("call-a", {"messages": []})
        with pytest.raises(DomainError, match="differ"):
            await bridge.seal([])
    finally:
        await bridge.close()


@pytest.mark.parametrize("mutation", ["missing", "length", "nan", "fixture"])
def test_trace_schema_does_not_invent_missing_sampling_facts(mutation):
    reply = synthetic_raw_reply()
    if mutation == "missing":
        reply.pop("prompt_token_ids")
    elif mutation == "length":
        reply["choices"][0]["logprobs"]["content"].pop()
    elif mutation == "nan":
        reply["choices"][0]["logprobs"]["content"][0]["logprob"] = float("nan")
    else:
        reply["fixture"] = True
    assert not raw_trace_available(reply)
