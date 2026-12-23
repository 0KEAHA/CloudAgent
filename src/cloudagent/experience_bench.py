"""Controlled experiment through the existing hosted API and MCP product kernel.

The benchmark operator starts one service, reused by all arms. Per-task clients
only submit public context and collect receipts; no agent loop runs in a client.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from .client import CloudClient
from .cloud import create_app
from .common import DomainError, atomic_json, canonical, digest
from .config import initialize
from .contracts import RunRequest
from .evidence import validate_training_result
from .experience import (
    EXTRACT_PROMPT,
    REVIEW_PROMPT,
    Delta,
    ExperienceStore,
    Feedback,
    Review,
    Rule,
    Scope,
    sections_for,
)
from .experience_cases import build_dataset, score_report
from .experience_model import MeteredModel
from .serving import ThreadServer

METHODS = ("history", "manual", "memory", "governed")


def economic_readout(results, baseline, episodes, model):
    """Break-even API cost, not measured human ROI. Use complete paired lifecycles."""
    if not episodes:
        return {"available": False, "reason": "no_complete_paired_lifecycles"}
    totals = {}
    successes = {}
    for method in ("governed", baseline):
        costs = [model.costs(f"{method}/{episode}/") for episode in sorted(episodes)]
        if any("usd_high" not in c or c.get("uncertain_calls", 0) for c in costs):
            return {"available": False, "reason": "incomplete_cost_evidence"}
        totals[method] = {key: sum(c[key] for c in costs) for key in ("usd_low", "usd_high")}
        successes[method] = sum(r["score"]["success"] for r in results if r["method"] == method
                                and r["episode"] in episodes and r["score"]["slice"] != "cold_start")
    avoided = successes["governed"] - successes[baseline]
    # Peak windows may differ across calls; use independent tariff bounds.
    lower = totals["governed"]["usd_low"] - totals[baseline]["usd_high"]
    upper = totals["governed"]["usd_high"] - totals[baseline]["usd_low"]
    return {"available": True, "avoided_failed_deliveries_observed": avoided,
        "additional_api_usd_bounds": [lower, upper],
        "minimum_value_per_avoided_failure_usd_bounds":
            [max(0, lower) / avoided, max(0, upper) / avoided] if avoided > 0 else None,
        "no_quality_gain_and_definitely_more_api_cost": avoided <= 0 and lower > 0,
        "human_time": "unmeasured; add maintenance/review/rework time before claiming net business value",
        "scope": "observed finite lifecycle horizon; includes execution, updates, validation and cold-start API costs"}


class Method:
    def __init__(self, name: str, path: Path, model: MeteredModel, episode: str, verifier=None):
        self.name, self.model, self.episode = name, model, episode
        self.store = ExperienceStore(path / "experience.sqlite")
        self.history = defaultdict(list)
        self.pending = defaultdict(list)
        self.updates = []
        self.verifier = verifier

    async def feedback(self, item: dict, annotation: dict | None):
        feedback = Feedback.model_validate(item)
        key = canonical(feedback.scope.model_dump())
        self.history[key].append({"kind": "feedback", **item})
        self.pending[(key, feedback.report_kind)].append(item)
        if self.name == "history":
            return
        snapshot = self.store.snapshot(feedback.scope)
        phase = f"{self.name}/{self.episode}/update/{feedback.event_id}"
        try:
            if self.name == "manual":
                if annotation is None or annotation["source_text_hash"] != digest(feedback.text):
                    raise ValueError("Manual annotation must bind to exactly this visible feedback")
                delta = Delta.model_validate(annotation["delta"])
            else:
                proposed = await self.model.structured(EXTRACT_PROMPT,
                    {"feedback": item, "current": snapshot["rules"].get(feedback.report_kind)},
                    Delta.model_json_schema(), phase + "/extract")
                delta = Delta.model_validate(proposed)
            review = None
            behavior = None
            if self.name == "governed":
                raw = await self.model.structured(REVIEW_PROMPT,
                    {"feedback": item, "candidate": delta.model_dump(),
                     "current": snapshot["rules"].get(feedback.report_kind)},
                    Review.model_json_schema(), phase + "/review")
                review = Review.model_validate(raw)
                if review.accept and delta.duration == "persistent" and delta.action != "ignore":
                    if self.verifier is None:
                        raise ValueError("Governed activation requires an isolated behavioral verifier")
                    behavior = await self.verifier(feedback, delta, snapshot, phase + "/validate")
            result = self.store.apply(feedback, delta, expected_version=snapshot["version"],
                                      governed=self.name == "governed", review=review, behavior_validation=behavior)
            self.updates.append(result)
        except (ValidationError, json.JSONDecodeError) as error:
            # Keep malformed update as a failed candidate; do not silently retry.
            self.updates.append({"event_id": feedback.event_id, "accepted": False,
                                 "error": type(error).__name__})

    def context(self, task: dict) -> dict:
        scope = Scope.model_validate(task["scope"])
        key = canonical(scope.model_dump())
        manifest = self.store.snapshot(scope)
        recent = list(self.pending.get((key, task["report_kind"]), []))
        context = {"task": {k: v for k, v in task.items() if k != "orders"},
                   "new_feedback": recent}
        if self.name == "history":
            context["history"] = json.loads(canonical(self.history[key]))
        else:
            # Small corpus: return the entire applicable profile, no artificial
            # top-k failures. Same representation for manual/memory/governed.
            context["active_rule"] = json.loads(canonical(manifest["rules"].get(task["report_kind"])))
            context["experience_version"] = manifest["version"]
        return {"public_context": context, "manifest": manifest, "manifest_hash": digest(manifest)}

    def delivered(self, task: dict, transcript: list[dict]):
        key = canonical(task["scope"])
        self.pending.pop((key, task["report_kind"]), None)
        # Actual current-turn tool trace, not an oracle-written success summary.
        # Discard only the first prompt which already embeds previous history,
        # otherwise history would grow exponentially through recursive copies.
        self.history[key].append({"kind": "delivery", "task": {k: v for k, v in task.items() if k != "orders"},
                                  "transcript": transcript[2:]})


class HostedExecutor:
    def __init__(self, app, client, model, output):
        self.app, self.client, self.model, self.output = app, client, model, output
        self.release = app.state.releases.resolve("experience")["id"]

    def validate_receipt(self,receipt,expected):
        validate_training_result(receipt,expected)

    async def execute(self, task: dict, context: dict, phase: str, path: Path):
        atomic_json(path / "context.json", context)
        run_id = str(uuid4())
        binding = await self.client.request("POST", "/v1/bindings", json={
            "endpoint": "http://127.0.0.1/v1", "token": "evaluation-routing-placeholder",
            "model": self.model.model, "policy_epoch": "production_api_evaluation_not_rl", "ttl_seconds": 3600})
        self.model.register(binding["binding_id"], phase)
        request = RunRequest(run_id=run_id, idempotency_key=run_id, profile="training",
            target={"kind": "sandbox"}, binding_id=binding["binding_id"], release=self.release,
            prompt=canonical(context["public_context"]), orders=task["orders"],
            max_calls=12, max_tokens=1200, execution_seconds=600).model_dump(mode="json")
        atomic_json(path / "request.json", request)
        await self.client.create(request)
        result = await self.client.wait(run_id, 660)
        receipt = result["receipt"]
        atomic_json(path / "receipt.json", receipt)
        if getattr(self.model, "fatal_provider_error", lambda: None)():
            raise DomainError("EXPERIMENT_PROVIDER_STOPPED", "Authentication failed; preserve this incomplete experiment")
        if receipt.get("error") == "EXPERIMENT_BUDGET":
            raise DomainError("EXPERIMENT_BUDGET", "Budget exhausted; preserve this incomplete experiment")
        if receipt["termination"] in {"completed", "call_budget", "invalid_action"}:
            self.validate_receipt(receipt, {"run_id": run_id, "binding_id": binding["binding_id"],
                "release_id": self.release, "request_digest": digest(request),
                "max_calls": request["max_calls"], "input_digest": digest(task["orders"])})
        doc = self.app.state.store.load(run_id)
        transcript = self.app.state.releases.runtimes.resolve(doc["release"]).messages(doc["runtime_state"])
        return receipt, transcript

    async def verify_candidate(self, feedback: Feedback, delta: Delta, parent: dict, phase: str):
        """Public dev probes validate execution of the proposed contract.

        They cannot establish that the proposed contract captures user intent;
        feedback consistency is reviewed separately. No future test data is read.
        """
        rules = json.loads(canonical(parent["rules"]))
        if delta.action == "revoke":
            rules.pop(feedback.report_kind, None)
        else:
            prior = Rule.model_validate(rules.get(feedback.report_kind, {}))
            patch = {k: getattr(delta, k) for k in ("first", "appendix") if getattr(delta, k) is not None}
            rules[feedback.report_kind] = prior.model_copy(update=patch).model_dump()
        other_kind = "reconciliation" if feedback.report_kind == "weekly" else "weekly"
        reports = []
        for index, (kind, anomaly) in enumerate([(feedback.report_kind, True),
                                               (feedback.report_kind, False), (other_kind, True)]):
            task = {"case_id": f"dev_probe_{index}", "sequence": feedback.sequence,
                    "scope": feedback.scope.model_dump(), "report_kind": kind,
                    "instruction": "按给定有效工作约定生成报告，保存并导出。没有约定时使用默认格式。",
                    "orders": [{"order_id": "probe_paid", "region": "华东", "amount_cents": 10000,
                                "refund_cents": 2000 if anomaly else 0, "status": "paid"},
                               {"order_id": "probe_cancelled", "region": "华南", "amount_cents": 5000,
                                "refund_cents": 0, "status": "cancelled"}]}
            context = {"public_context": {"task": {k: v for k, v in task.items() if k != "orders"},
                                          "active_rule": rules.get(kind), "new_feedback": []}}
            receipt, _ = await self.execute(task, context, phase + f"/{index}", self.output / phase / str(index))
            score = score_report(receipt, task, {"sections": sections_for(Rule.model_validate(rules.get(kind, {})), anomaly),
                                                 "slice": "public_development_probe"})
            if not score["valid"]:
                raise ValueError("Verification infrastructure failed; do not treat this as a bad preference")
            reports.append({"run_id": receipt["run_id"], "score": score})
        return {"schema": "behavior-validation/1", "candidate_hash": digest(delta.model_dump()),
                "parent_hash": digest(parent), "passed": all(r["score"]["success"] for r in reports),
                "probe_suite": "two_conditions_and_unaffected_report/1", "reports": reports}


def summarize(results: list[dict], model: MeteredModel, expected: dict | None = None) -> dict:
    by_method, by_slice = {}, {}
    for method in METHODS:
        rows = [r for r in results if r["method"] == method]
        later = [r for r in rows if r["score"]["slice"] != "cold_start"]
        n, successes = len(later), sum(r["score"]["success"] for r in later)
        by_method[method] = {"tasks": len(rows), "post_feedback_tasks": n, "post_feedback_successes": successes,
            "first_pass_rate": successes / n if n else None,
            "infrastructure_failures": sum(not r["score"]["valid"] for r in rows),
            "cost": model.costs(method + "/"),
            "cost_by_stage": {stage: model.costs(method + "/", stage) for stage in ("execute", "extract", "review", "validate")}}
        by_slice[method] = {}
        for group in sorted({r["score"]["slice"] for r in rows}):
            group_rows = [r for r in rows if r["score"]["slice"] == group]
            by_slice[method][group] = {"n": len(group_rows), "successes": sum(r["score"]["success"] for r in group_rows)}
    # Pair only complete cells. Missing cells are reported, never scored as wins.
    indexed = {(r["episode"], r["case_id"], r["method"]): r for r in results}
    complete_episodes = set()
    if expected is not None:
        for episode, cases in expected.items():
            if all((episode, case, method) in indexed for case in cases for method in METHODS):
                complete_episodes.add(episode)
    comparisons = {}
    for baseline in METHODS[:-1]:
        groups = defaultdict(list)
        for row in results:
            if row["method"] != "governed" or row["score"]["slice"] == "cold_start":
                continue
            if expected is not None and row["episode"] not in complete_episodes:
                continue
            other = indexed.get((row["episode"], row["case_id"], baseline))
            if other is not None:
                groups[row["episode"]].append(int(row["score"]["success"]) - int(other["score"]["success"]))
        means = [sum(v) / len(v) for v in groups.values()]
        interval = None
        if len(means) >= 2:
            rng = random.Random(211)
            boot = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(4000))
            interval = [boot[100], boot[3899]]
        comparisons[baseline] = {"paired_lifecycles": len(means),
            "rate_difference": sum(means) / len(means) if means else None,
            "diagnostic_cluster_bootstrap_95": interval,
            "warning": "Shared templates and small clusters; not a population/generalization claim",
            "economics": economic_readout(results, baseline, set(groups), model)}
    return {"schema": "experience-summary/1", "methods": by_method, "slices": by_slice,
            "governed_minus_baseline": comparisons, "total_cost": model.costs(),
            "coverage": {"complete_lifecycles": sorted(complete_episodes),
                         "planned_lifecycles": sorted(expected or {}),
                         "all_cells_present": expected is not None and len(complete_episodes) == len(expected)},
            "claim": "controlled_diagnostic_not_real_user_roi", "human_time": "not_measured"}


async def run(args):
    if args.output.exists():
        raise ValueError("Use a fresh experiment directory; do not overwrite evidence")
    public = json.loads((args.dataset / "public.json").read_text())
    manual = json.loads((args.dataset / "manual.json").read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if digest(public) != manifest["public_hash"] or digest(manual) != manifest["manual_hash"]:
        raise ValueError("Dataset changed since manifest was sealed")
    # Only evaluator gets this object, after each run is sealed. Never a Method argument.
    oracle = json.loads((args.dataset / "oracle.json").read_text())
    if digest(oracle) != manifest["oracle_hash"]:
        raise ValueError("Oracle changed since manifest was sealed")
    model = MeteredModel(args.output, args.env, budget=args.budget)
    settings = initialize(args.output / "service")
    app = create_app(args.output / "service" / "cloud", settings, model=model)
    results = []
    atomic_json(args.output / "results.json", results)
    expected = {e["episode"]: [v["task"]["case_id"] for v in e["events"] if v["kind"] == "task"]
                for e in public[:args.limit]}
    sources = {p.name: digest(p.read_text()) for p in Path(__file__).parent.glob("*.py")}
    atomic_json(args.output / "experiment.json", {"dataset": manifest, "methods": METHODS,
        "planned_tasks": expected,
        "model": model.model, "model_mode": "non-thinking", "temperature": 0,
        "budget_usd_high": args.budget, "sources": sources, "order_seed": 919,
        "human_time_measured": False, "manual": "author_annotations_from_revealed_feedback_accuracy_upper_bound"})
    server = ThreadServer(app)
    controllers = []
    client = None
    started = False
    try:
        await asyncio.to_thread(server.__enter__)
        started = True
        client = CloudClient(f"http://127.0.0.1:{server.port}", settings["trainer_token"])
        executor = HostedExecutor(app, client, model, args.output)
        rng = random.Random(919)
        for episode in public[:args.limit]:
            agents = {m: Method(m, args.output / m / episode["episode"], model, episode["episode"],
                               executor.verify_candidate) for m in METHODS}
            controllers.extend(agents.values())
            for event in episode["events"]:
                order = list(METHODS)
                rng.shuffle(order)  # cache/time position is not always favorable to one arm
                for method in order:
                    controller = agents[method]
                    if event["kind"] == "feedback":
                        # Annotation access is limited to the manual arm and current event.
                        annotation = manual[event["feedback"]["event_id"]] if method == "manual" else None
                        await controller.feedback(event["feedback"], annotation)
                        atomic_json(args.output / method / episode["episode"] / "updates.json", controller.updates)
                        continue
                    task = event["task"]
                    context = controller.context(task)
                    case_path = args.output / method / episode["episode"] / task["case_id"]
                    receipt, transcript = await executor.execute(task, context,
                        f"{method}/{episode['episode']}/execute/{task['case_id']}", case_path)
                    controller.delivered(task, transcript)
                    score = score_report(receipt, task, oracle[task["case_id"]])
                    row = {"method": method, "episode": episode["episode"], "case_id": task["case_id"],
                           "run_id": receipt["run_id"], "score": score, "manifest_hash": context["manifest_hash"]}
                    results.append(row)
                    atomic_json(args.output / "results.json", results)
                    print(canonical({"method": method, "case": task["case_id"], "score": score,
                                     "spent_high": model.costs()["usd_high"]}), flush=True)
    finally:
        atomic_json(args.output / "summary.json", summarize(results, model, expected))
        if client:
            await client.close()
        for controller in controllers:
            controller.store.close()
        if started or server.thread.ident is not None:
            await asyncio.to_thread(server.close)
        else:
            server.socket.close()
        model.db.close()


def main():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    build = subs.add_parser("build")
    build.add_argument("dataset", type=Path)
    build.add_argument("--count", type=int, default=4)
    build.add_argument("--seed", type=int, default=71)
    execute = subs.add_parser("run")
    execute.add_argument("--dataset", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--env", type=Path, required=True)
    execute.add_argument("--limit", type=int, default=4)
    execute.add_argument("--budget", type=float, default=2)
    args = parser.parse_args()
    if args.command == "build":
        build_dataset(args.dataset, args.count, args.seed)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
