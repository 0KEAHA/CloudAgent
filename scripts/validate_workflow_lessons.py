"""Use disclosed development tasks as behavior probes, never held-out labels.

Identical generated proposals are published by ordinary memory and tested before
A admission. A rejection retains its parent; no generation repair uses the score.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from copy import deepcopy
from pathlib import Path

from run_workflow_diagnostic import execute, file_hash, usage

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, atomic_json, digest
from cloudagent.config import initialize
from cloudagent.experience import Scope
from cloudagent.experience_model import MeteredModel
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.lesson_store import LessonProposal, LessonStore
from cloudagent.long_memory import EvidenceArchive
from cloudagent.serving import ThreadServer
from cloudagent.workflow_evaluation import evaluate_workflow


def import_candidate(directory, reader, stores):
    plan = json.loads((directory / "plan.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    original = plan.get("parent_plan", plan)
    if (result["plan_hash"] != digest(plan) or result["state"] != "drafted"
            or result["event_hash"] != digest(original["event"])
            or result["parent_hash"] != digest(original["parent"])
            or result["reader_manifest"] != reader.manifest):
        raise ValueError("Candidate provenance/snapshot is inconsistent")
    proposal = LessonProposal.model_validate(result["proposal"])
    # An artifact with good quotes can still be hand-edited. Bind the candidate
    # to the actual last sampled response, not just a self-declared result hash.
    proof = result["model_receipts"][-1]
    db = sqlite3.connect((directory.parent / "model-calls.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        row = db.execute("SELECT * FROM calls WHERE id=?", (proof["call_id"],)).fetchone()
        if row is None or row["state"] != "complete":
            raise ValueError("No completed final sampling receipt")
        response = json.loads(row["response"])
        sampled = json.loads(response["choices"][0]["message"]["content"])
        expected_call = ("finalize_" + digest(plan) if plan["schema"] == "lesson-finalization/1" else
                         "draft_" + digest(plan) + "_" + str(len(result["model_receipts"]) - 1))
        if (row["id"] != expected_call or digest(response) != proof["response_digest"]
                or LessonProposal.model_validate(sampled) != proposal):
            raise ValueError("Published proposal differs from actual model generation")
    finally:
        db.close()
    source = original["event"]
    scope = Scope.model_validate(source["scope"])
    observed = {row["source_id"]: row for row in result["observed_sources"]}
    replayed = {}
    for read in result["reads"]:
        call = read["call"]
        actual = reader.call(call["function"]["name"], json.loads(call["function"]["arguments"]), reader.manifest)
        if actual != read["result"] or read["snapshot_digest"] != digest(reader.manifest):
            raise ValueError("Draft reads differ from source replay")
        if actual.get("representation") == "original":
            replayed.update({c["id"]: c for c in actual.get("chunks", [])})
    for ref in proposal.references:
        if not ref.public_archive:
            if ref.source_id != source["id"] or ref.source_hash != digest(source["text"]) or ref.quote not in source["text"]:
                raise ValueError("Draft current-event reference is inconsistent")
            continue
        row = observed.get(ref.source_id)
        chunk = replayed.get(ref.source_id)
        if (not row or not chunk or row["text"] != chunk["text"] or row["source_hash"] != chunk["sha256"]
                or digest(row["text"]) != ref.source_hash or ref.quote not in row["text"]):
            raise ValueError("Draft reference was not actually observed")
        for store in stores:
            store.register_archive_source(ref.source_id, row["text"], archive_manifest=reader.manifest,
                                           source_hash=ref.source_hash)
    events = [store.append_event(scope, source["id"], source["topic"], source["text"], kind=source["kind"],
                                artifact_digest=digest(result)) for store in stores]
    # This is an explicit new ingestion event with a source-artifact link, not a
    # claim that the new journal inherited the archive's or learner's global clock.
    if any(e != events[0] for e in events):
        raise ValueError("Ordinary and governed arms do not share the same event")
    return scope, events[0], proposal, result


async def run(args):
    if args.output.exists():
        raise ValueError("Preserve previous attempts")
    args.output.mkdir(parents=True)
    bundle = json.loads(args.bundle.read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if file_hash(args.dataset / name) != expected:
            raise ValueError("Development dataset changed")
    public = json.loads((args.dataset / "public.json").read_text())
    # These labels are intentionally developer/validator-owned, not held-out tests.
    labels = json.loads((args.dataset / "private.json").read_text())["criteria"]
    model = MeteredModel(args.output, args.env, budget=args.budget)
    ordinary, governed = [LessonStore(args.output / (m + ".sqlite")) for m in ("ordinary", "governed")]
    source_reader = FrozenKnowledgeReader(EvidenceArchive(args.archive, manifest["history_manifest"], readonly=True))
    settings = initialize(args.output / "service")
    app = create_app(args.output / "service" / "cloud", settings, model=model)
    experiment = {"schema": "lesson-development-validation/1", "dataset": manifest, "drafts": bundle,
        "draft_hashes": {family: {name: file_hash(Path(directory) / name) for name in ("plan.json", "result.json")}
                         for family, directory in bundle.items()},
        "source_hashes": {str(p): file_hash(p) for p in [*Path("src/cloudagent").glob("*.py"),
                            Path(__file__), Path("scripts/run_workflow_diagnostic.py")]},
        "max_calls": args.max_calls, "context_limit": 256000, "budget_usd_high": args.budget,
        "policy": "One disclosed development task per topic. Accept only score=1 AND candidate actually read. "
                  "Infrastructure/integrity failures are inconclusive. No content repair or candidate ranking.",
        "claim": "Development admission probe, not independent generalization or A benefit."}
    atomic_json(args.output / "experiment.json", experiment)
    results = []
    try:
        with ThreadServer(app) as server:
            client = CloudClient(f"http://127.0.0.1:{server.port}", settings["trainer_token"])
            try:
                for family, directory in bundle.items():
                    if any(file_hash(Path(directory) / name) != expected
                           for name, expected in experiment["draft_hashes"][family].items()):
                        raise ValueError("Frozen draft changed")
                    scope, event, proposal, draft = import_candidate(Path(directory), source_reader, (ordinary, governed))
                    if event["topic"] != family or proposal.action != "upsert" or proposal.duration != "persistent":
                        raise ValueError("Initial development probe expects one persistent upsert per declared topic")
                    baseline = governed.snapshot(scope)
                    direct = ordinary.apply(scope, event["id"], proposal,
                        expected_parent=digest(ordinary.snapshot(scope)), governed=False)
                    # Trial view is exactly this governed parent with the one proposed replacement.
                    trial = deepcopy(baseline)
                    trial["version"] += 1
                    trial["tombstones"].pop(family, None)
                    trial["lessons"][family] = direct["snapshot"]["lessons"][family]
                    reader = LessonKnowledgeReader(FrozenKnowledgeReader(EvidenceArchive(args.archive,
                        manifest["history_manifest"], readonly=True)), trial, scope=scope, topic=family, owner="demo-trainer")
                    name = "candidate-" + family
                    release = app.state.releases.register_reader(name, reader)
                    atomic_json(args.output / family / "trial.json", {"snapshot": trial, "release": release,
                        "parent": baseline, "event": event, "proposal": proposal.model_dump(), "draft_hash": digest(draft)})
                    case = deepcopy(next(c for c in public["cases"] if c["id"].startswith(family + "-")))
                    case["seed"]["project_id"] = scope.project
                    context = {"compatibility": public["compatibility"], "source_policy": [], "task": case["instruction"],
                        "knowledge": {"available": reader.manifest["available"],
                            "instruction": "Use the deployed knowledge tools when needed; experience is fallible, "
                                "and the complete original archive is available. Current task scope applies."}}
                    try:
                        receipt = await execute(app, client, model, case, context, "candidate", args.output / family,
                                                args.max_calls, name)
                        score = evaluate_workflow(case["seed"], receipt["result"], labels[case["id"]])
                    except (DomainError, ValueError) as error:
                        failure = {"kind": "infrastructure-or-evidence-failure", "error_type": type(error).__name__,
                                   "code": getattr(error, "code", "EVIDENCE_INVALID"), "trial_snapshot": digest(trial)}
                        validation = governed.record_validation(event_hash=digest(event),
                            candidate_hash=digest(proposal.model_dump()), parent_hash=digest(baseline),
                            disposition="inconclusive", evidence=failure)
                        results.append({"topic": family, "case_id": case["id"], "disposition": "inconclusive",
                            "validation_id": validation, "error": failure, "decision": None,
                            "cost": usage(model, "candidate/" + case["id"])})
                        atomic_json(args.output / "results.json", results)
                        raise
                    transcript = json.loads((args.output / family / "transcript.json").read_text())
                    observed = [json.loads(m["content"]) for m in transcript if m["role"] == "tool"]
                    used = any(r.get("representation") == "experience" and
                               r.get("lesson", {}).get("text") == proposal.text for r in observed)
                    disposition = "accept" if score["score"] == 1 and used else "reject" if used else "inconclusive"
                    validation = governed.record_validation(event_hash=digest(event), candidate_hash=digest(proposal.model_dump()),
                        parent_hash=digest(baseline), disposition=disposition,
                        evidence={"kind": "disclosed-development-execution", "trial_snapshot": digest(trial),
                            "release_id": release["id"], "receipt_hash": digest(receipt), "score": score,
                            "candidate_read": used, "dataset_hash": digest(manifest)})
                    decision = None
                    if disposition != "inconclusive":
                        decision = governed.apply(scope, event["id"], proposal, expected_parent=digest(baseline),
                                                   governed=True, validation_id=validation)
                    results.append({"topic": family, "case_id": case["id"], "disposition": disposition,
                        "score": score, "candidate_read": used, "receipt_hash": digest(receipt),
                        "decision": decision, "validation_id": validation,
                        "cost": usage(model, "candidate/" + case["id"])})
                    atomic_json(args.output / "results.json", results)
                    print(json.dumps({"topic": family, "disposition": disposition, "score": score["score"],
                        "issues": score["issues"], "cost": results[-1]["cost"]}), flush=True)
            finally:
                await client.close()
        atomic_json(args.output / "summary.json", {"results": results, "cost": usage(model),
            "ordinary_snapshot": ordinary.snapshot(scope), "governed_snapshot": governed.snapshot(scope),
            "claim": experiment["claim"]})
    finally:
        atomic_json(args.output / "cost.json", usage(model))
        ordinary.close()
        governed.close()
        source_reader.close()
        model.db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env", type=Path, required=True)
    p.add_argument("--budget", type=float, default=.15)
    p.add_argument("--max-calls", type=int, default=32)
    p.add_argument("--archive", type=Path, default=Path("output/experience/long-memory-diagnostic-01/archive.sqlite"))
    asyncio.run(run(p.parse_args()))
