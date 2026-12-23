"""Reconcile the distributed, redacted experiment records without a GPU or trainer."""

import json
from pathlib import Path

from cloudagent.learner_audit import verify_timeline

ROOT = Path(__file__).resolve().parents[1] / "evidence"


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    run = json.loads((ROOT / "grpo.json").read_text())
    episodes = [dict(r, policy_version=r["version"]) for r in run["episodes"]]
    verify_timeline(run["timeline"], episodes, 2, 4)
    assert len({r["generation"] for r in episodes}) == len(episodes)
    assert all(r["sealed"] and r["frozen"] and r["raw_trace_complete"] for r in episodes)
    for version in ("0", "1"):
        assert len({r["input"] for r in episodes if r["version"] == version}) == 1
    print(
        "GRPO: 2 updates,",
        len(episodes),
        "episodes,",
        sum(r["calls"] for r in episodes),
        "calls,",
        sum(r["sampled_tokens"] for r in episodes),
        "sampled tokens,",
        sum(r["strict_reward"] == 1 for r in episodes),
        "strict success",
    )
    memory = json.loads((ROOT / "memory.json").read_text())
    print("Priority, final:", {k: sum(v["final"]) for k, v in memory["priority"].items()})
    for domain, arms in memory["settings"].items():
        print(
            domain,
            "(first / final / writes)",
            {k: (v["first_write_correct"], v["final_correct"], v["writes"]) for k, v in arms.items()},
        )
    print("Retention follow-up:", {k: sum(v) for k, v in memory["retention_followup"].items()})
    print("Event publication:", memory["publication"])


if __name__ == "__main__":
    main()
