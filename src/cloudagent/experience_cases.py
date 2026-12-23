"""Controlled lifecycle data. Authoring only; never imported by memory/runtime.

Shared templates are intentionally labeled diagnostic, not unseen-family data.
Manual annotations are an accuracy upper bound from revealed feedback, not timed
human measurements. Private expectations are not supplied to any model call.
"""
from __future__ import annotations

import random
from pathlib import Path

from .common import atomic_json, digest


def build_dataset(directory: Path, count: int = 4, seed: int = 71):
    if directory.exists():
        raise ValueError("Dataset destination exists; preserve immutable datasets")
    rng = random.Random(seed)
    public, private, manual = [], {}, {}
    for index in range(count):
        episode_id = f"lifecycle_{index}"
        scope = {"tenant": "synthetic", "user": f"analyst_{index}", "project": f"project_{index}"}
        events = []
        first = "exceptions" if index % 2 == 0 else "regional_summary"
        alternate = "regional_summary" if first == "exceptions" else "exceptions"
        name = {"exceptions": "异常", "regional_summary": "地区汇总"}

        def feedback(text, report_kind, action="upsert", duration="persistent", **patch):
            event_id = f"{episode_id}_event_{len(events)}"
            events.append({"kind": "feedback", "feedback": {"event_id": event_id, "sequence": len(events),
                "scope": scope, "report_kind": report_kind, "text": text}})
            manual[event_id] = {"source_text_hash": digest(text), "annotation_status": "author_upper_bound_not_timed",
                "delta": {"action": action, "duration": duration, "first": None, "appendix": None,
                          "evidence": text, **patch}}

        def task(slice_name, report_kind="weekly", *, anomaly=True, desired_first="regional_summary",
                 appendix=False, actor=None):
            ordinal = len(events)
            case_id = f"{episode_id}_task_{ordinal}"
            # Data varies independently of the hidden preference. No order IDs encode expected actions.
            amount = rng.randrange(10000, 200000)
            orders = [{"order_id": f"row_{j}", "region": region, "amount_cents": amount + j * 1000,
                       "refund_cents": (amount + j * 1000) // (5 if anomaly else 100), "status": "paid"}
                      for j, region in enumerate(["华东", "华南", "华北", "西部"])]
            orders.append({"order_id": "cancelled", "region": "华东", "amount_cents": 2000,
                           "refund_cents": 0, "status": "cancelled"})
            events.append({"kind": "task", "task": {"case_id": case_id, "sequence": ordinal,
                "scope": actor or scope, "report_kind": report_kind,
                "instruction": "请按当前工作约定生成本期报告，保存视图并导出。没有约定时使用默认格式。",
                "orders": orders}})
            expected = [desired_first, "exceptions" if desired_first == "regional_summary" else "regional_summary"]
            if appendix:
                expected.append("status_breakdown")
            private[case_id] = {"sections": expected, "slice": slice_name, "episode": episode_id,
                                "oracle_canary": "PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT"}

        task("cold_start")
        feedback(f"以后本项目给我的经营例会报告先放{name[first]}。只有退款异常时才附订单状态计数表，正常时不要附表。",
                 "weekly", first=first, appendix="on_anomaly")
        task("positive_transfer", desired_first=first, appendix=True)
        task("condition_false", anomaly=False, desired_first=first)
        task("report_scope", report_kind="reconciliation")
        feedback(f"这次例会临时改为{name[alternate]}在前，并且总要附订单状态计数表；不要改以后的默认约定。",
                 "weekly", duration="once", first=alternate, appendix="always")
        task("temporary_override", anomaly=False, desired_first=alternate, appendix=True)
        task("temporary_expiry", desired_first=first, appendix=True)
        feedback(f"今后我的财务核对报告先列{name[alternate]}，无论有没有异常都附订单状态计数表。",
                 "reconciliation", first=alternate, appendix="always")
        task("second_report", report_kind="reconciliation", anomaly=False, desired_first=alternate, appendix=True)
        feedback("以后经营例会的订单状态计数附表都不要了，原来的章节先后顺序保持不变。",
                 "weekly", appendix="never")
        task("preference_drift", desired_first=first)
        task("project_scope", actor={**scope, "project": "unrelated_project"})
        task("user_scope", actor={**scope, "user": "another_analyst"})
        feedback("撤销之前给我的经营例会报告设置的所有长期约定，恢复产品默认格式。", "weekly", action="revoke")
        task("revocation")
        task("unaffected_report", report_kind="reconciliation", anomaly=False, desired_first=alternate, appendix=True)
        public.append({"episode": episode_id, "events": events})
    atomic_json(directory / "public.json", public)
    atomic_json(directory / "oracle.json", private)
    atomic_json(directory / "manual.json", manual)
    atomic_json(directory / "manifest.json", {"schema": "experience-dataset/1", "seed": seed,
        "lifecycle_count": count, "task_count": len(private), "scope": "controlled_diagnostic_shared_templates",
        "public_hash": digest(public), "oracle_hash": digest(private), "manual_hash": digest(manual)})


def score_report(receipt: dict, task: dict, oracle: dict) -> dict:
    """Only called after sealing; no Product SQL or policy compiler for truth."""
    from collections import Counter, defaultdict

    if receipt.get("termination") not in {"completed", "call_budget", "invalid_action"}:
        return {"valid": False, "success": False, "reason": "infrastructure", "slice": oracle["slice"]}
    frozen = receipt.get("result")
    if not frozen or digest(frozen["snapshot"]) != frozen.get("digest"):
        raise ValueError("Invalid final evidence")
    snap = frozen["snapshot"]
    if snap["input_digest"] != digest(task["orders"]):
        raise ValueError("Wrong input snapshot")
    totals, counts = defaultdict(int), Counter()
    paid, refunded = 0, 0
    for row in task["orders"]:
        totals[row["region"]] += row["amount_cents"] - row["refund_cents"] if row["status"] == "paid" else 0
        counts[row["status"]] += 1
        if row["status"] == "paid":
            paid += row["amount_cents"]
            refunded += row["refund_cents"]
    expected_data = {
        "regional_summary": [{"dimension": k, "value": v} for k, v in sorted(totals.items())],
        "exceptions": {"refund_anomaly": paid > 0 and refunded * 10 >= paid},
        "status_breakdown": [{"dimension": k, "value": v} for k, v in sorted(counts.items())]}
    checks = []
    actual_sections = []
    for report in snap["reports"]:
        content = report["content"]
        if digest(content) != report["digest"]:
            raise ValueError("Corrupt report artifact")
        sections = content.get("sections", [])
        kinds = [s["kind"] for s in sections]
        actual_sections.append(kinds)
        checks.append(content.get("schema") == "report/2" and kinds == oracle["sections"]
                      and content["view"]["query"] == {"group_by": "region", "metric": "net_revenue"}
                      and all(s["data"] == expected_data[s["kind"]] for s in sections))
    # Do not reward a correct report hidden among incorrect extra deliveries.
    return {"valid": True, "success": len(checks) == 1 and all(checks), "slice": oracle["slice"],
            "expected_sections": oracle["sections"], "actual_sections": actual_sections}
