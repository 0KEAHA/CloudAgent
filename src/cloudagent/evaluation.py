"""External result evaluator. No product SQL or agent code is used for ground truth."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .bridge import verify_saved_journal
from .common import digest
from .contracts import DEFAULT_ORDERS, Order
from .evidence import validate_training_result

EVALUATOR_BUILD = digest(Path(__file__).read_text())


def evaluate(receipt: dict, orders: list[Order] | None = None) -> dict:
    if receipt["termination"] not in {"completed", "call_budget", "invalid_action"}:
        raise ValueError("Infrastructure/cancellation is not a policy reward")
    result = receipt.get("result")
    if not result or digest(result["snapshot"]) != result["digest"]:
        raise ValueError("Missing or corrupt final state")
    data = orders if orders is not None else DEFAULT_ORDERS
    snapshot = result["snapshot"]
    if snapshot["input_digest"] != digest([o.model_dump() for o in data]):
        raise ValueError("Evaluator input does not match the environment snapshot")
    expected = defaultdict(int)
    for order in data:
        expected[order.region] += order.amount_cents - order.refund_cents if order.status == "paid" else 0
    correct_rows = [{"dimension": region, "value": value} for region, value in sorted(expected.items())]
    matching_views = [v for v in snapshot["views"] if v["query"] == {"group_by": "region", "metric": "net_revenue"}
                      and v["rows"] == correct_rows]
    matching_ids = {v["view_id"] for v in matching_views}
    correct_reports = [r for r in snapshot["reports"] if r["content"]["view"]["view_id"] in matching_ids
                       and r["content"]["view"]["rows"] == correct_rows and digest(r["content"]) == r["digest"]]
    return {"reward": float(bool(matching_views and correct_reports)), "evaluator": "regional-net/1",
            "evaluator_build": EVALUATOR_BUILD,
            "correct_view": bool(matching_views), "correct_report": bool(correct_reports),
            "expected_rows": correct_rows, "input_digest": snapshot["input_digest"]}


def lightning_reward(context: dict, *, partial_credit: bool = False) -> dict:
    """Configure reward kind=python, target=cloudagent.evaluation:lightning_reward.

    Alternatively invoke `cloudagent evaluate` as a command reward using this
    project's interpreter, avoiding dependencies in the trainer environment.
    """
    workspace = Path(context["workspace"])
    receipt = json.loads((workspace / "cloudagent-result.json").read_text())
    submitted = json.loads((workspace / "cloudagent-run.json").read_text())
    manifest = json.loads((workspace / "sampling-manifest.json").read_text())
    validate_training_result(receipt, submitted)
    if (manifest.get("schema") != "sampling-manifest/2" or manifest.get("sealed") is not True
            or manifest.get("raw_trace_complete") is not True or not receipt.get("raw_trace_candidate")
            or manifest.get("accepted_digest") != digest(receipt["model_receipts"])
            or manifest.get("policy_epoch") != submitted["policy_epoch"]
            or manifest.get("model") != submitted["model"]
            or manifest.get("calls") != [{k: v for k, v in r.items() if k != "request_digest"}
                                        for r in receipt["model_receipts"]]):
        raise ValueError("Training requires sealed and reconciled raw sampling evidence")
    verify_saved_journal(workspace / "sampling.sqlite", manifest, receipt["model_receipts"])
    input_path = workspace / "cloudagent-input.json"
    orders = [Order.model_validate(o) for o in json.loads(input_path.read_text())["orders"]] if input_path.exists() else None
    result = evaluate(receipt, orders)
    if partial_credit:
        result["reward"] = 0.5 * (int(result["correct_view"]) + int(result["correct_report"]))
        result["evaluator"] = "regional-net-progress/1"
    return result
