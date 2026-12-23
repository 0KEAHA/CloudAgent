"""Generate a tiny integration dataset, NOT a generalization benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cloudagent.common import atomic_json
from cloudagent.contracts import DEFAULT_ORDERS, DEFAULT_PROMPT


def build(output: Path):
    if output.exists():
        raise SystemExit("Choose a fresh output directory; existing datasets are not overwritten")
    output.mkdir(parents=True)
    evaluator = output / "evaluator"
    evaluator.mkdir()
    (evaluator / "score.py").write_text(
        "import json, os\nfrom cloudagent.evaluation import lightning_reward\n"
        "print(json.dumps(lightning_reward({'workspace': os.environ['AGL_WORKSPACE']})))\n")
    tasks = []
    for index, split in enumerate(["train", "train", "validation", "test"]):
        workspace = output / "workspaces" / f"regional-{index}"
        data = [o.model_dump() for o in DEFAULT_ORDERS]
        for order in data:
            order["amount_cents"] *= index + 1
            order["refund_cents"] *= index + 1
        atomic_json(workspace / "cloudagent-input.json", {"orders": data})
        tasks.append({"schema_version": 1, "task_id": f"regional-{index}", "prompt": DEFAULT_PROMPT,
                      "workspace": str(workspace.relative_to(output)), "evaluator_root": "evaluator",
                      "evaluator": [sys.executable, "score.py"], "split": split, "timeout_seconds": 30,
                      "metadata": {"purpose": "integration_only_not_generalization", "evaluator_version": "regional-net/1"}})
    (output / "tasks.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n")
    print(f"Created {len(tasks)} integration tasks at {output.resolve()}; evaluator uses {sys.executable}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
