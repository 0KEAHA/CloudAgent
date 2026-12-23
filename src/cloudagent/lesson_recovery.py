"""One bounded finalization from already observed originals, with parent receipts.

This repairs output-format/length failures, not business content. No new search,
label access, candidate ranking, or hidden retry is allowed here.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .common import atomic_json, canonical, digest
from .lesson_learning import INSTRUCTION, recoverable_call
from .lesson_store import LessonProposal
from .runtime import decode_message


async def finalize_observed(model, reader, source: Path, output: Path):
    original = json.loads((source / "plan.json").read_text())
    for name, expected in original["source_hashes"].items():
        if digest((Path(__file__).parent / name).read_text()) != expected:
            raise ValueError("Reconstruct source draft using its frozen implementation")
    if reader.manifest != original["reader"]:
        raise ValueError("Original source snapshot changed")
    prior = json.loads((source / ("result.json" if (source / "result.json").exists() else "progress.json")).read_text())
    if prior.get("state") == "drafted":
        raise ValueError("Do not spend another sample repairing an already valid draft")
    db = sqlite3.connect((source.parent / "model-calls.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    parent_calls = []
    try:
        for index, receipt in enumerate(prior["model_receipts"]):
            row = db.execute("SELECT * FROM calls WHERE id=?", (receipt["call_id"],)).fetchone()
            if (row is None or row["state"] != "complete" or digest(json.loads(row["response"])) != receipt["response_digest"]
                    or row["id"] != "draft_" + digest(original) + "_" + str(index)
                    or row["phase"] != "learn/" + original["event"]["topic"]):
                raise ValueError("Parent sampling evidence is absent, uncertain or changed")
            parent_calls.append(dict(row))
    finally:
        db.close()
    observed = {}
    actual_calls = [call for row in parent_calls for call in
                    json.loads(row["response"])["choices"][0]["message"].get("tool_calls", [])]
    if actual_calls != [read["call"] for read in prior["reads"]]:
        raise ValueError("Parent observations are not the exact sampled tool calls")
    for read in prior["reads"]:
        call = read["call"]
        replay = reader.call(call["function"]["name"], json.loads(call["function"]["arguments"]), reader.manifest)
        if replay != read["result"] or read["snapshot_digest"] != digest(reader.manifest):
            raise ValueError("Parent read differs from pinned original history")
        if replay.get("representation") == "original":
            for chunk in replay.get("chunks", []):
                if digest(chunk["text"]) != chunk["sha256"]:
                    raise ValueError("Corrupt original chunk")
                observed[chunk["id"]] = {"source_id": chunk["id"], "source_hash": chunk["sha256"],
                                         "text": chunk["text"], "public_archive": True}
    event, parent = original["event"], original["parent"]
    event_source = {"source_id": event["id"], "source_hash": digest(event["text"]),
                    "text": event["text"], "public_archive": False}
    body = {"messages": [{"role": "system", "content": INSTRUCTION +
        "\nFinalize now from the already observed originals below; no further search is available. "
        "Output ONLY valid JSON. Keep text within 600 English words, at most 8 references, "
        "and each quote at most 300 characters. These are output-size targets, not business rules. "
        "Preserve uncertainty; unsupported policy must not become a definitive instruction.\nJSON schema:\n" +
        canonical(LessonProposal.model_json_schema())},
        {"role": "user", "content": canonical({"topic": event["topic"], "event": event_source,
            "existing_experience": parent["lessons"].get(event["topic"]),
            "revocation": parent["tombstones"].get(event["topic"]), "observed_originals": list(observed.values())})}],
        "response_format": {"type": "json_object"}, "max_tokens": 4096}
    plan = {"schema": "lesson-finalization/1", "parent_plan": original,
            "parent_calls_hash": digest(parent_calls), "parent_observations_hash": digest(prior),
            "body_hash": digest(body), "source_hash": digest(Path(__file__).read_text()),
            "model": model.model, "reader": reader.manifest}
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Finalization plan changed")
    atomic_json(plan_path, plan)
    identity = "finalize_" + digest(plan)
    response = await recoverable_call(model, body, "finalize/" + event["topic"], identity)
    try:
        message = decode_message(response)
        if response["choices"][0].get("finish_reason") == "length":
            raise ValueError("Truncated finalization")
        candidate = LessonProposal.model_validate(json.loads(message.get("content") or ""))
        for ref in candidate.references:
            supplied = observed.get(ref.source_id) if ref.public_archive else event_source if ref.source_id == event["id"] else None
            if supplied is None or ref.source_hash != supplied["source_hash"] or ref.quote not in supplied["text"]:
                raise ValueError("Finalization cites unobserved or altered text")
        result = {"state": "drafted", "proposal": candidate.model_dump(mode="json")}
    except ValueError as error:
        result = {"state": "invalid_proposal", "error": str(error)}
    result = {"schema": "lesson-draft-result/1", **result, "plan_hash": digest(plan),
              "event_hash": digest(event), "parent_hash": digest(parent), "reader_manifest": reader.manifest,
              "reads": prior["reads"], "observed_sources": list(observed.values()),
              "model_receipts": [*prior["model_receipts"], {"call_id": identity, "response_digest": digest(response)}],
              "inherited_cost_usd_high": sum(r["cost_high"] for r in parent_calls)}
    atomic_json(output / "result.json", result)
    return result
