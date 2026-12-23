import json
from pathlib import Path

import pytest

from cloudagent.learner_audit import verify_sampling, verify_timeline


def load_run():
    run = json.loads((Path(__file__).resolve().parents[1] / "evidence/grpo.json").read_text())
    return run["timeline"], [dict(r, policy_version=r["version"]) for r in run["episodes"]]


def test_preserved_steps_and_rewards():
    events, episodes = load_run()
    verify_timeline(events, episodes, 2, 4)


@pytest.mark.parametrize("what", ["late_sync", "stale_version", "missing_token", "reward", "update"])
def test_inconsistent_evidence_is_rejected(what):
    events, episodes = load_run()
    if what == "late_sync":
        events[3], events[4] = events[4], events[3]
    elif what == "stale_version":
        events[4]["policy_version"] = events[0]["policy_version"]
    elif what == "missing_token":
        episodes[0]["sampled_tokens"] -= 1
    elif what == "reward":
        episodes[0]["reward"] += 1
    else:
        events[2]["changed_parameter_tensors"] = 0
    with pytest.raises(ValueError):
        verify_timeline(events, episodes, 2, 4)


@pytest.mark.parametrize("key", ["prompt_ids", "response_ids", "logprobs"])
def test_sampling_compares_every_value_not_only_length(key):
    reply = {
        "prompt_token_ids": [12],
        "choices": [{"token_ids": [3, 4], "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -1.2}]}}],
    }
    call = {"prompt_ids": [12], "response_ids": [3, 4], "logprobs": [-0.1, -1.2]}
    assert verify_sampling([call], [reply]) == 2
    call[key][-1] += 1
    with pytest.raises(ValueError):
        verify_sampling([call], [reply])
