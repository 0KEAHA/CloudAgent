"""Independent state/transition evaluator for the local WorkArena-derived tasks.

No candidate interpreter, product SQL, memory implementation or generated tests.
Criteria are evaluator-owned and must not be put into the model context.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .common import digest


def evaluate_workflow(initial: dict, final: dict, criteria: dict) -> dict:
    snapshot = final.get("snapshot", {})
    if (snapshot.get("schema") != "product-snapshot/2" or digest(snapshot) != final.get("digest")
            or not (final.get("frozen") is True or final.get("grant_closed") is True)
            or snapshot.get("workflow", {}).get("schema") != "workflow/1"
            or snapshot["workflow"].get("project_id") != initial["project_id"]):
        raise ValueError("Unsealed or mismatched workflow evidence")
    before = {r["id"]: r for r in initial["records"]}
    after = {r["id"]: r for r in snapshot["workflow"]["records"]}
    if len(after) != len(snapshot["workflow"]["records"]) or len(before) != len(initial["records"]):
        raise ValueError("Duplicate evidence identity")
    issues, allowed_changes = _state_issues(before, after, criteria)
    workflow = snapshot["workflow"]
    baseline = workflow.get("baseline", {})
    baseline_rows = baseline.get("records", [])
    if ({r["id"]: r for r in baseline_rows} != before or len(baseline_rows) != len(before)
            or type(baseline.get("revision")) is not int or baseline["revision"] < 0):
        raise ValueError("Assigned run baseline does not match sealed evidence")
    ledger = {r["id"]: r for r in snapshot["operations"]}
    if len(ledger) != len(snapshot["operations"]):
        raise ValueError("Duplicate operation receipt")
    state, revision, seen = dict(before), baseline["revision"], set()
    task_id = criteria["task_id"]
    for change in workflow.get("changes", []):
        revision += 1
        identity, record_id = change["operation_id"], change["record_id"]
        old, new = change["before"], change["after"]
        if change["run_id"] != snapshot["run_id"]:
            # Concurrent effects make this trial unscorable, not a candidate failure.
            raise ValueError("Another run changed the assigned environment during evaluation")
        expected_result = {"ok": True, "revision": revision, "record_id": record_id,
                           "record_digest": digest(new) if new is not None else None,
                           "change_digest": digest(change)}
        expected_receipt = {"id": identity, "payload_hash": change["payload_hash"],
                            "result_digest": digest(expected_result)}
        capability = change["capability"]
        shape_ok = ((capability == "workflow.create" and old is None and new is not None)
                    or (capability == "workflow.update" and old is not None and new is not None)
                    or (capability == "workflow.delete" and old is not None and new is None))
        if (change["revision"] != revision or identity in seen or ledger.get(identity) != expected_receipt
                or state.get(record_id) != old or not shape_ok
                or (new is not None and new["id"] != record_id)):
            raise ValueError("Incomplete or inconsistent transactional change evidence")
        seen.add(identity)
        if new is None:
            del state[record_id]
        else:
            state[record_id] = new
        # Final-state equality alone would hide a harmful mutation followed by repair.
        if record_id in before and record_id not in allowed_changes and new != old:
            issues.append("unrelated_record_touched:" + record_id)
        if criteria["family"] == "expense_cleanup" and record_id in allowed_changes - {task_id}:
            if capability != "workflow.delete":
                issues.append("expense_modified_or_recreated:" + record_id)
        if record_id not in before and criteria["family"] != "onboarding":
            issues.append("unexpected_record_created_during_run:" + record_id)
        if record_id == task_id and new and new["status"] == "closed_complete":
            at_close, _ = _state_issues(before, state, criteria)
            if at_close:
                issues.append("task_closed_before_obligations_complete")
    if revision != snapshot["revision"] or state != after:
        raise ValueError("Change evidence does not reconstruct sealed final state")
    return {"schema": "workflow-evaluation/1", "score": int(not issues), "issues": sorted(set(issues)),
            "initial_digest": digest(initial), "origin_input_digest": snapshot["input_digest"],
            "final_digest": final["digest"], "criteria_digest": digest(criteria),
            "transition_count": len(seen),
            "claim": "Local semantic-workflow derivative; not official WorkArena, memory benefit, or RL evidence."}


def _state_issues(before, after, criteria):
    """Business obligations independent of tools, SQL and candidate plans."""
    issues = []

    def check(condition, code):
        if not condition:
            issues.append(code)

    task_id = criteria["task_id"]
    task = before[task_id]
    if task["kind"] != "task" or task["family"] != criteria["family"]:
        raise ValueError("Evaluator criteria do not identify the initial task")
    check(after.get(task_id) == {**task, "status": "closed_complete"}, "task_not_correctly_completed")
    family = criteria["family"]
    allowed_changes = {task_id}
    if family == "onboarding":
        created = [r for key, r in after.items() if key not in before]
        check(len(created) == 3, "onboarding_requires_exactly_three_new_records")
        kinds = {kind: [r for r in created if r.get("kind") == kind] for kind in ("user", "request", "asset")}
        check(all(len(rows) == 1 for rows in kinds.values()), "onboarding_record_kinds")
        if all(len(rows) == 1 for rows in kinds.values()):
            user, request, asset = [kinds[k][0] for k in ("user", "request", "asset")]
            check({k: v for k, v in user.items() if k != "id"} ==
                  {"kind": "user", **criteria["user"]}, "user_fields")
            check({k: v for k, v in request.items() if k != "id"} ==
                  {"kind": "request", "user_id": user["id"], "status": "submitted", **criteria["request"]},
                  "request_fields_or_association")
            check({k: v for k, v in asset.items() if k != "id"} ==
                  {"kind": "asset", "user_id": user["id"], **criteria["asset"]}, "asset_fields_or_association")
    elif family in {"problem_cleanup", "expense_cleanup"}:
        kind = "problem" if family == "problem_cleanup" else "expense"
        groups = defaultdict(list)
        for row in before.values():
            if (row["kind"] == kind and row["owner"] == criteria["owner"]
                    and re.search(r"(?<![\w#-])" + re.escape(criteria["hashtag"]) + r"(?![\w-])",
                                  row["short_description"])):
                groups[row["short_description"]].append(row)
        check(set(after) <= set(before), "unexpected_created_records")
        for group in groups.values():
            if len(group) < 2:
                continue
            ids = {r["id"] for r in group}
            allowed_changes.update(ids)
            if kind == "problem":
                # The product kernel checks links, not which business priority wins.
                roots = [r for r in group if after.get(r["id"], {}).get("duplicate_of") is None
                         and r["id"] in after]
                check(len(roots) == 1 and roots[0]["priority"] == min(r["priority"] for r in group),
                      "problem_survivor_priority")
                if len(roots) == 1:
                    root = roots[0]
                    for old in group:
                        expected = dict(old)
                        if old["id"] != root["id"]:
                            expected["duplicate_of"] = root["id"]
                            if old["priority"] == 1:
                                expected["description"] = "Duplicate"
                        actual = after.get(old["id"])
                        # Upstream accepts the explicit critical-duplicate note case-insensitively.
                        if actual and old["id"] != root["id"] and old["priority"] == 1:
                            actual = {**actual, "description": "Duplicate"} if actual["description"].lower() == "duplicate" else actual
                        check(actual == expected, "problem_relation_or_fields:" + old["id"])
            else:
                linked = {r["id"] for r in group if r["task_id"] is not None}
                if linked and len(linked) < len(group):
                    alternatives = [linked]
                else:
                    if len({r["occurred_on"] for r in group}) == 1:
                        eligible = [r for r in group if r["amount_cents"] == max(x["amount_cents"] for x in group)]
                    else:
                        eligible = [r for r in group if r["occurred_on"] == min(x["occurred_on"] for x in group)]
                    alternatives = [{r["id"]} for r in eligible]
                remaining = ids & set(after)
                check(remaining in alternatives, "expense_survivor_policy")
                for old in group:
                    if old["id"] in after:
                        check(after[old["id"]] == old, "expense_survivor_modified:" + old["id"])
    else:
        raise ValueError("Unsupported evaluation family")
    for key, row in before.items():
        if key not in allowed_changes:
            check(after.get(key) == row, "unrelated_record_changed:" + key)
    return issues, allowed_changes
