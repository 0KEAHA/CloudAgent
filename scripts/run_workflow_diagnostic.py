"""Minimal real-model necessity probe through one reused hosted Agent service.

No evaluator criteria are loaded until every planned candidate run is sealed.
This probe does not substitute for the full A / strong-memory comparison.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, atomic_json, canonical, digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.evidence import validate_training_result
from cloudagent.experience_model import MeteredModel
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.long_memory import EvidenceArchive
from cloudagent.memory_capsules import CapsuleStore
from cloudagent.serving import ThreadServer
from cloudagent.workflow_evaluation import evaluate_workflow


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def usage(model, phase=""):
    totals = {k: 0 for k in ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens")}
    rows = model.db.execute("SELECT response FROM calls WHERE state='complete' AND substr(phase,1,?)=?",
                            (len(phase), phase)).fetchall()
    for row in rows:
        used = json.loads(row[0])["usage"]
        for key in totals:
            totals[key] += used.get(key, used["prompt_tokens"] - used.get("prompt_cache_hit_tokens", 0)
                                    if key == "prompt_cache_miss_tokens" else 0)
    return {**model.costs(phase), **totals,
            "no_cache_usd_high": (totals["prompt_tokens"] * .30 + totals["completion_tokens"] * 1.20) / 1e6}


async def execute(app, client, model, case, context, method, path, max_calls, release_name="workflow",
                  *, run_id=None, resume=False):
    release = app.state.releases.resolve(release_name)["id"]
    request_file = path / "request.json"
    previous = json.loads(request_file.read_text()) if request_file.exists() else None
    if previous is not None and not resume:
        raise ValueError("Existing execution must be explicitly reconciled, never overwritten")
    if previous is not None:
        if run_id is not None and str(run_id) != previous["run_id"]:
            raise ValueError("Cannot resume a different run")
        run_id = previous["run_id"]
        binding_id = previous["binding_id"]
    else:
        run_id = str(run_id or uuid4())
        binding = await client.request("POST", "/v1/bindings", json={
            "endpoint": "http://127.0.0.1/v1", "token": "evaluation-routing-placeholder",
            "model": model.model, "policy_epoch": "production_api_evaluation_not_rl", "ttl_seconds": 3600})
        binding_id = binding["binding_id"]
    request = RunRequest(run_id=run_id, idempotency_key=run_id, profile="training", target={"kind": "sandbox"},
        binding_id=binding_id, release=release, workflow_seed=case["seed"], prompt=canonical(context),
        max_calls=max_calls, max_tokens=1600, execution_seconds=600).model_dump(mode="json")
    if previous is not None and previous != request:
        raise ValueError("Resume cannot change the prompt, input, release or execution limits")
    model.register(binding_id, method + "/" + case["id"])
    if previous is None:
        atomic_json(request_file, request)
    await client.create(request)
    response = await client.wait(run_id, 660)
    receipt = response["receipt"]
    atomic_json(path / "receipt.json", receipt)
    doc = app.state.store.load(run_id)
    transcript = app.state.releases.runtimes.resolve(doc["release"]).messages(doc["runtime_state"])
    atomic_json(path / "transcript.json", transcript)
    if receipt["termination"] not in {"completed", "call_budget", "invalid_action"}:
        raise DomainError(receipt.get("error") or "UNSCORABLE", "Preserve infrastructure/budget failure; do not score it as policy failure")
    validate_training_result(receipt, {"run_id": run_id, "binding_id": binding_id,
        "release_id": release, "request_digest": digest(request), "max_calls": max_calls,
        "knowledge_snapshot": digest(app.state.releases.resolve(release)["knowledge_provider"]["snapshot"])
                              if "knowledge_provider" in app.state.releases.resolve(release) else None,
        "input_digest": digest(case["seed"])})
    return receipt


async def run(args):
    if len(set(args.methods)) != len(args.methods):
        raise ValueError("Each method must appear exactly once in the planned comparison")
    if args.output.exists():
        raise ValueError("Preserve old attempts; select a new output")
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    if manifest["schema"] != "workflow-development/1":
        raise ValueError("Not the frozen development protocol")
    for name, expected in manifest["files"].items():
        if file_hash(args.dataset / name) != expected:
            raise ValueError("Dataset changed")
    public = json.loads((args.dataset / "public.json").read_text())
    manual = json.loads((args.dataset / "manual.json").read_text())
    args.output.mkdir(parents=True)
    model = MeteredModel(args.output, args.env, budget=args.budget)
    settings = initialize(args.output / "service")
    readers = {}
    for method in args.methods:
        if method not in {"raw", "summary"}:
            continue
        memory = None
        if method == "summary":
            build = json.loads((args.memory.parent / "summary.json").read_text())
            memory = CapsuleStore(args.memory, manifest["history_manifest"], readonly=True)
            if not build["complete"] or digest(memory.snapshot()) != build["manifest_hash"]:
                raise ValueError("Summary index differs from completed query-blind build")
        readers["workflow-" + method] = FrozenKnowledgeReader(
            EvidenceArchive(args.archive, manifest["history_manifest"], readonly=True), memory)
    app = create_app(args.output / "service" / "cloud", settings, model=model, readers=readers)
    # Alternate within pairs: both methods face cold and subsequently reused prefixes.
    plan = [(method, case["id"]) for i, case in enumerate(public["cases"])
            for method in (args.methods if i % 2 == 0 else list(reversed(args.methods)))]
    sources = [*Path("src/cloudagent").glob("*.py"), Path(__file__), Path("scripts/build_workflow_development.py")]
    atomic_json(args.output / "experiment.json", {"schema": "workflow-necessity-probe/1", "dataset": manifest,
        "plan": plan, "release": app.state.releases.resolve("workflow"), "max_calls": args.max_calls,
        "releases": {m: app.state.releases.resolve("workflow-" + m if m in {"raw", "summary"} else "workflow")
                     for m in args.methods},
        "max_tokens": 1600, "context_limit": 256000, "budget_usd_high": args.budget,
        "source_hashes": {str(p): file_hash(p) for p in sources},
        "claim": "Development policy-necessity probe; not A acceptance or a long-context comparison.",
        "manual_cost": "Source policy supplied as accurate configuration; human effort unmeasured."})
    completed = []
    try:
        with ThreadServer(app) as server:
            client = CloudClient(f"http://127.0.0.1:{server.port}", settings["trainer_token"])
            try:
                for method, identity in plan:
                    case = next(c for c in public["cases"] if c["id"] == identity)
                    context = {"compatibility": public["compatibility"],
                        "source_policy": manual["policies"] if method == "manual" else [],
                        "task": case["instruction"]}
                    if method in {"raw", "summary"}:
                        context["knowledge"] = {"available": readers["workflow-" + method].manifest["available"],
                            "instruction": "Use the available knowledge tools when needed. They search the complete "
                            "original archive; summary memory, if available, is fallible and has raw fallback. "
                            "Historical task goals, planned actions and actual observations are different evidence. "
                            "A failed historical run is not a validated successful procedure. Current task scope "
                            "and explicit requirements apply; archive order is not an authority or calendar clock."}
                    receipt = await execute(app, client, model, case, context, method,
                                            args.output / method / identity, args.max_calls,
                                            "workflow-" + method if method in {"raw", "summary"} else "workflow")
                    completed.append({"method": method, "id": identity, "receipt_digest": digest(receipt)})
                    atomic_json(args.output / "completed.json", completed)
                    print(canonical({"completed": len(completed), "planned": len(plan),
                                     "method": method, "id": identity, "cost": model.costs()}), flush=True)
            finally:
                await client.close()
        # Independent reward is withheld from candidate, memory and source-policy construction.
        private = json.loads((args.dataset / "private.json").read_text())
        results = []
        for row in completed:
            case = next(c for c in public["cases"] if c["id"] == row["id"])
            receipt = json.loads((args.output / row["method"] / row["id"] / "receipt.json").read_text())
            score = evaluate_workflow(case["seed"], receipt["result"], private["criteria"][row["id"]])
            results.append({**row, "score": score, "termination": receipt["termination"],
                "call_count": receipt["call_count"], "cost": usage(model, row["method"] + "/" + row["id"])})
        atomic_json(args.output / "results.json", results)
        summary = {"schema": "workflow-necessity-readout/1", "n_business_tasks": len(public["cases"]),
            "results": results, "cost": usage(model), "methods": {method: {
                "success": sum(r["score"]["score"] for r in results if r["method"] == method),
                "n": sum(r["method"] == method for r in results), "cost": usage(model, method + "/")}
                for method in args.methods},
            "max_actual_prompt_plus_output_reserve": model.db.execute("SELECT MAX(actual_total) FROM context_checks").fetchone()[0],
            "claim": "Small authored development diagnostic; no A, history-compression or population-level benefit claim."}
        atomic_json(args.output / "summary.json", summary)
        print(canonical(summary["methods"]), flush=True)
    finally:
        atomic_json(args.output / "cost.json", usage(model))
        model.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=.30)
    parser.add_argument("--max-calls", type=int, default=24)
    parser.add_argument("--methods", choices=["no_history", "manual", "raw", "summary"], nargs="+",
                        default=["no_history", "manual"])
    parser.add_argument("--archive", type=Path, default=Path("output/experience/long-memory-diagnostic-01/archive.sqlite"))
    parser.add_argument("--memory", type=Path, default=Path("output/experience/long-memory-capsules-256k-01/memory.sqlite"))
    asyncio.run(run(parser.parse_args()))
