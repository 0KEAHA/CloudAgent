"""Check ordered, single-rank GRPO learner events against independent episode receipts."""

from __future__ import annotations

from math import isfinite


def verify_timeline(events, episodes, steps, group_size):
    """One sync, rollout group and optimizer update per step in this experiment."""
    kinds = ("native_weight_sync_completed", "rollout_batch", "native_optimizer_step")
    ordered = [event for event in events if event["event"] in kinds]
    if steps < 1 or group_size < 1 or [event["event"] for event in ordered] != list(kinds) * steps:
        raise ValueError("Expected sync → rollout → update for each step")
    if len(episodes) != steps * group_size:
        raise ValueError("Incorrect episode count")
    versions = set()
    for i in range(steps):
        sync, rollout, update = ordered[i * 3 : i * 3 + 3]
        version = sync["policy_version"]
        if version in versions or rollout["policy_version"] != version:
            raise ValueError("Stale or unsynchronized rollout version")
        versions.add(version)
        group = [r for r in episodes if r["policy_version"] == version]
        if len(group) != group_size or rollout["episodes"] != group_size:
            raise ValueError("Incomplete group for this policy")
        if sorted(r["reward"] for r in group) != sorted(rollout["rewards"]):
            raise ValueError("Learner rewards differ from saved episode scores")
        if sum(r["calls"] for r in group) != rollout["real_segments"]:
            raise ValueError("Call count differs from rollout")
        if sum(r["sampled_tokens"] for r in group) != rollout["preserved_sampled_tokens"]:
            raise ValueError("Sampled token count differs from rollout")
        if (
            update["step"] != i + 1
            or not update["successful"]
            or not isfinite(update["grad_norm"])
            or update["grad_norm"] <= 0
            or update["changed_parameter_tensors"] <= 0
        ):
            raise ValueError("Missing successful parameter update")


def verify_sampling(calls, replies):
    """Compare trainer exports with the sealed bridge, before any policy recomputation."""
    if not calls or len(calls) != len(replies):
        raise ValueError("Incomplete call journal")
    total = 0
    for index, (call, reply) in enumerate(zip(calls, replies, strict=True)):
        choice = reply["choices"][0]
        prompt = reply.get("prompt_token_ids") or choice.get("prompt_token_ids")
        probs = [p["logprob"] for p in choice["logprobs"]["content"]]
        if (
            call["prompt_ids"] != prompt
            or call["response_ids"] != choice["token_ids"]
            or call["logprobs"] != probs
            or len(probs) != len(call["response_ids"])
        ):
            raise ValueError(f"Trainer export differs from sampling journal at call {index}")
        total += len(probs)
    return total
