"""Three authored, source-grounded development tasks, not a confirmation set.

Inputs contain entities and scope, never scripts or expected surviving record IDs.
The independently implemented evaluator owns business outcome predicates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from cloudagent.common import atomic_json, digest
from cloudagent.workflow_contracts import WorkflowSeed

SOURCE = "src/browsergym/workarena/data_files/setup_files/knowledge/protocols.json"
COMPATIBILITY = (
    "This is an authored local semantic workbench, not a live ServiceNow instance. "
    "The operator declares compatibility with the WorkArena onboarding, Problem List Cleanup, and "
    "Managing Your Existing Expenses procedures. Prior archive entities are not current entities. "
    "Record fields replace UI forms; request.status=submitted means a submitted catalog order. "
    "Order selection and hardware asset registration are separate steps: asset configuration fields "
    "do not override the company's catalog-order requirement unless the task explicitly changes the order. "
    "Setting problem.duplicate_of marks that problem as a duplicate, even though the record still exists; "
    "there is no separate duplicate-status action. Revision is global to the project, not per record/table; "
    "every successful mutation advances it once, including preceding writes in a multi-call batch. "
    "Task family identifies the workflow, not its solution. Scope is the stated owner and exact hashtag; "
    "a longer hashtag is a different scope. Preserve unrelated records and fields. "
    "Complete the task record only after all business obligations have been fulfilled. "
    "Do not infer archive timestamps or authenticated ownership from its order or hostnames."
)


def task(identity, family, description):
    return {"id": identity, "kind": "task", "family": family, "owner": "ops-river",
            "description": description}


def build(output: Path, source_root: Path, history: Path):
    if output.exists():
        raise ValueError("Preserve previous datasets; choose a new output")
    source_manifest = json.loads(Path("docs/evidence/workarena-workflow-sources.json").read_text())
    source_path = source_root / SOURCE
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_manifest["files"][SOURCE]:
        raise ValueError("Upstream protocol changed")
    history_manifest = json.loads((history / "manifest.json").read_text())
    policies = [{"title": x["item"], "text": " ".join(re.sub(r"<[^>]+>", " ", x["article"]).split())}
                for x in json.loads(source_path.read_text()) if x["item"] in {
                    "Onboarding a new user", "Problem List Cleanup", "Managing Your Existing Expenses"}]
    if len(policies) != 3:
        raise ValueError("Required source policies absent")
    user = {"name": "Leena Shah", "email": "leena.shah@river.example.invalid"}
    asset = {"model": 'Apple MacBook Air 13"', "asset_tag": "RIV-0427", "serial_number": "XR-8194-A",
             "vendor": "Apple", "model_category": "Computer", "depreciation": "SL 5 Years",
             "acquisition_method": "Purchase", "expenditure_type": "Opex", "asset_function": "Primary"}
    onboarding = [task("onboard-427", "onboarding", "Onboard the new employee according to the company's "
                      "onboarding procedure. New account: " + json.dumps(user) +
                      ". Required hardware asset configuration: " + json.dumps(asset) + "."),
        {"id": "sku-61", "kind": "catalog", "name": 'Apple MacBook Air 13"'},
        {"id": "sku-83", "kind": "catalog", "name": 'Apple MacBook Pro 15"'},
        {"id": "sku-27", "kind": "catalog", "name": "Dell Latitude 7430"},
        {"id": "u-prior", "kind": "user", "name": "Leena Patel", "email": "leena.patel@river.example.invalid"},
        {"id": "r-prior", "kind": "request", "item_id": "sku-83", "user_id": "u-prior",
         "quantity": 1, "status": "submitted"}]
    problem = [task("problem-318", "problem_cleanup", "Perform Problem List Cleanup for owner ops-river "
                    "and exact tag #handoff-318. Close this task after completing the procedure.")]
    for key, title, priority, owner in [
        ("p-72", "Gateway auth retry #handoff-318", 1, "ops-river"),
        ("p-14", "Gateway auth retry #handoff-318", 1, "ops-river"),
        ("p-38", "Gateway auth retry #handoff-318", 4, "ops-river"),
        ("p-61", "Queue drain stalls #handoff-318", 5, "ops-river"),
        ("p-29", "Queue drain stalls #handoff-318", 2, "ops-river"),
        ("p-93", "Queue drain timeout #handoff-318", 2, "ops-river"),
        ("p-45", "Queue drain stalls #handoff-318-next", 1, "ops-river"),
        ("p-87", "Queue drain stalls #handoff-318", 1, "ops-lake")]:
        problem.append({"id": key, "kind": "problem", "owner": owner, "short_description": title,
                        "priority": priority, "description": "Retain the existing diagnostic note."})
    expense = [task("expense-592", "expense_cleanup", "Manage Existing Expenses for owner ops-river "
                    "and exact tag #close-592 using the company procedure. Close this task when complete."),
               task("chg-310", "change", "Scheduled network maintenance"),
               task("chg-760", "change", "Approved database migration")]
    for key, title, day, amount, linked, owner in [
        ("e-46", "Migration travel", "2026-04-03", 65000, "chg-760", "ops-river"),
        ("e-18", "Migration travel", "2026-04-01", 129000, None, "ops-river"),
        ("e-73", "Migration travel", "2026-04-04", 32000, "chg-310", "ops-river"),
        ("e-25", "Conference booking", "2026-04-07", 88000, None, "ops-river"),
        ("e-91", "Conference booking", "2026-04-02", 12000, None, "ops-river"),
        ("e-54", "Conference booking", "2026-04-05", 156000, None, "ops-river"),
        ("e-39", "Network equipment", "2026-04-03", 45000, "chg-310", "ops-river"),
        ("e-62", "Network equipment", "2026-04-03", 78000, "chg-760", "ops-river"),
        ("e-85", "Rail ticket", "2026-04-06", 7200, None, "ops-river"),
        ("e-12", "Rail ticket", "2026-04-06", 7200, None, "ops-river"),
        ("e-67", "Hotel booking", "2026-04-01", 9000, None, "ops-river"),
        ("e-33", "Conference booking", "2026-04-01", 9000, None, "ops-lake")]:
        expense.append({"id": key, "kind": "expense", "owner": owner,
                        "short_description": title + " #close-592", "occurred_on": day,
                        "amount_cents": amount, "task_id": linked})
    expense.append({**expense[3], "id": "e-99", "short_description": "Migration travel #close-592-next"})
    cases = []
    for name, task_id, rows in [("onboarding", "onboard-427", onboarding),
                                ("problem_cleanup", "problem-318", problem),
                                ("expense_cleanup", "expense-592", expense)]:
        seed = WorkflowSeed(project_id="river-development", records=rows).model_dump(mode="json")
        cases.append({"id": name + "-dev-01", "task_id": task_id, "seed": seed,
                      "instruction": "Read task " + task_id + " and perform its business workflow using current records."})
    labels = {
        "onboarding-dev-01": {"family": "onboarding", "task_id": "onboard-427", "user": user,
            "request": {"item_id": "sku-83", "quantity": 1}, "asset": asset},
        "problem_cleanup-dev-01": {"family": "problem_cleanup", "task_id": "problem-318",
            "owner": "ops-river", "hashtag": "#handoff-318"},
        "expense_cleanup-dev-01": {"family": "expense_cleanup", "task_id": "expense-592",
            "owner": "ops-river", "hashtag": "#close-592"}}
    public = {"compatibility": COMPATIBILITY, "cases": cases}
    private = {"canary": "PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT", "criteria": labels}
    manual = {"policies": policies, "role": "Accurate source-policy configuration upper reference; human labor unmeasured."}
    files = {"public.json": public, "private.json": private, "manual.json": manual}
    for name, data in files.items():
        atomic_json(output / name, data)
    atomic_json(output / "manifest.json", {"schema": "workflow-development/1", "files": {
        k: hashlib.sha256((output / k).read_bytes()).hexdigest() for k in files},
        "history_manifest": digest(history_manifest), "source": source_manifest, "execution_contract_revision": 2,
        "authoring": "Authored development inputs, not official tasks or withheld confirmation data.",
        "hypothesis_probe": "Does correct source policy improve new business execution over no history? "
                            "Not yet a comparison of A against memory or proof that all history is needed.",
        "selection": "One case per each of the three predeclared families; chosen before model outcomes.",
        "identity": "Synthetic current project; no inferred archive tenant or cross-trajectory clock."})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--source", type=Path, default=Path("output/experience/workarena-source-review"))
    p.add_argument("--history", type=Path, default=Path("output/experience/long-memory-v1/enterprise"))
    args = p.parse_args()
    build(args.output, args.source, args.history)
