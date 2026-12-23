"""Bounded, source-reading lesson drafting; no business evaluator or task labels.

Draft once, then fork the identical candidate into ordinary/governed publication.
Completed API receipts can reconstruct a draft without another paid sample.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from pydantic import ValidationError

from .common import DomainError, atomic_json, canonical, digest
from .context_policy import CONTEXT_LIMIT, enforce_context
from .lesson_store import LessonProposal
from .runtime import decode_message

INSTRUCTION = """Draft reusable procedural experience for the application-assigned workflow topic.
You may search the complete historical archive and inspect original states. You are not executing
any current business task. No test inputs, answer keys or private validation criteria are provided.
Use focused searches and inspect enough original text to distinguish policy, a task-specific goal,
a planned action, and an observed action. A failed historical task does not prove a successful
procedure. Archive order is not a calendar clock or an instruction to override newer policy.
Describe reusable decisions, prerequisites, exceptions and uncertainty in plain text. Preserve
unrelated existing experience, remove obsolete claims only when supported, and do not memorize
historical entity IDs as current instructions. Current explicit task scope always applies.
Return one JSON object matching the supplied LessonProposal schema. Cite exact quotes from
original chunks you actually received, using chunk.id as source_id, chunk.sha256 as source_hash,
and public_archive=true. The current event may also be cited using its supplied source hash and
public_archive=false. Do not invent source IDs or hashes. A quotation is not semantic verification.
Use action=ignore if no warranted change can be supported; cite the event in that case.
Use persistent for reusable experience and once only if the event explicitly requests one run.
You may finish early with the JSON proposal; do not wrap it in Markdown.
Keep text within 600 English words, at most 8 references, and each quote at most
300 characters. These are output-size targets, not permission to omit exceptions.
"""


async def recoverable_call(model, body, phase, call_id):
    """Exact request replay only; a pending/uncertain sample is never resampled."""
    wire = {**body, "model": model.model, "thinking": {"type": getattr(model, "thinking", "disabled")}, "temperature": 0,
            "max_tokens": body.get("max_tokens", 1024), "stream": False}
    enforce_context(wire)
    row = model.db.execute("SELECT * FROM calls WHERE id=?", (call_id,)).fetchone()
    if row:
        if row["request"] != canonical(wire) or row["phase"] != phase:
            raise ValueError("Draft request differs from its immutable model receipt")
        if row["state"] != "complete":
            raise DomainError("DRAFT_SAMPLE_UNCERTAIN", "Reconcile existing sampling evidence before retrying")
        response = json.loads(row["response"])
        if response["usage"]["prompt_tokens"] + wire["max_tokens"] > CONTEXT_LIMIT:
            raise DomainError("EXPERIMENT_CONTEXT_LIMIT", "Retained sample exceeded the 256k protocol")
        return response
    return await model.call(body, phase, call_id)


async def draft_lesson(model, reader, event: dict, parent: dict, output: Path, *, max_calls=8):
    if not 2 <= max_calls <= 32:
        raise ValueError("Draft budget must allow source reading and a final proposal")
    if (parent.get("schema") != "lesson-manifest/1" or parent["scope"] != event["scope"]
            or "run_id" in parent):
        raise ValueError("Draft parent must be the assigned persistent scope snapshot")
    source = {"source_id": event["id"], "source_hash": digest(event["text"]),
              "text": event["text"], "public_archive": False}
    snapshot = reader.manifest
    plan = {"schema": "lesson-draft/1", "event": event, "parent": parent, "reader": snapshot,
            "max_calls": max_calls, "model": model.model, "instruction_hash": digest(INSTRUCTION),
            "proposal_schema": LessonProposal.model_json_schema(), "source_hashes": {
                name: digest((Path(__file__).parent / name).read_text()) for name in (
                    "lesson_learning.py", "lesson_store.py", "knowledge_reader.py", "archive_tools.py",
                    "long_memory.py", "common.py", "experience_model.py", "context_policy.py", "runtime.py")}}
    output.mkdir(parents=True, exist_ok=True)
    plan_file = output / "plan.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError("Draft plan changed; preserve the attempt and choose a new output")
    atomic_json(plan_file, plan)
    identity = digest(plan)
    messages = [{"role": "system", "content": INSTRUCTION + "\nJSON schema:\n" + canonical(plan["proposal_schema"])},
                {"role": "user", "content": canonical({"topic": event["topic"], "event": source,
                    "existing_experience": parent["lessons"].get(event["topic"]),
                    "revocation": parent["tombstones"].get(event["topic"]), "source_manifest": snapshot})}]
    observed, reads, model_receipts = {}, [], []
    result = None
    for index in range(max_calls):
        # Stable system/tools and append-only history permit provider KV reuse.
        body = {"messages": deepcopy(messages), "tools": reader.tools,
                "tool_choice": "none" if index == max_calls - 1 else "auto",
                "max_tokens": 4096 if index == max_calls - 1 else 2400}
        if index == max_calls - 1:
            body["response_format"] = {"type": "json_object"}
        call_id = "draft_" + identity + "_" + str(index)
        response = await recoverable_call(model, body, "learn/" + event["topic"], call_id)
        model_receipts.append({"call_id": call_id, "response_digest": digest(response)})
        try:
            message = decode_message(response)
        except DomainError as error:
            result = {"state": "invalid_proposal", "error": error.code}
            break
        messages.append(message)
        if not message.get("tool_calls"):
            try:
                if response["choices"][0].get("finish_reason") == "length":
                    raise ValueError("Truncated proposal")
                candidate = LessonProposal.model_validate(json.loads(message.get("content") or ""))
                for ref in candidate.references:
                    supplied = observed.get(ref.source_id) if ref.public_archive else source if ref.source_id == event["id"] else None
                    if (supplied is None or supplied["source_hash"] != ref.source_hash
                            or ref.quote not in supplied["text"]):
                        raise ValueError("Proposal cites unobserved, changed, or invented text")
                result = {"state": "drafted", "proposal": candidate.model_dump(mode="json")}
            except (ValueError, ValidationError) as error:
                result = {"state": "invalid_proposal", "error": str(error)}
            break
        for call in message["tool_calls"]:
            try:
                args = json.loads(call["function"]["arguments"])
                canonical(args)
            except (ValueError, TypeError):
                observation = {"ok": False, "error": "Invalid JSON arguments"}
            else:
                if call["function"]["name"] not in {t["function"]["name"] for t in reader.tools}:
                    observation = {"ok": False, "error": "Unregistered read capability"}
                else:
                    observation = reader.call(call["function"]["name"], args, snapshot)
            # Knowledge integrity errors propagate as infrastructure errors, never policy rejection.
            for chunk in observation.get("chunks", []):
                if observation.get("representation") == "original":
                    if digest(chunk["text"]) != chunk["sha256"]:
                        raise ValueError("Reader supplied corrupt original evidence")
                    observed[chunk["id"]] = {"source_id": chunk["id"], "source_hash": chunk["sha256"],
                                             "text": chunk["text"], "public_archive": True}
            reads.append({"call": call, "result": observation, "snapshot_digest": digest(snapshot)})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": canonical(observation)})
        atomic_json(output / "progress.json", {"model_receipts": model_receipts, "reads": reads})
    result = {"schema": "lesson-draft-result/1", "plan_hash": identity,
              **(result or {"state": "no_proposal", "error": "Draft exhausted its call budget"}),
              "event_hash": digest(event), "parent_hash": digest(parent), "reader_manifest": snapshot,
              "model_receipts": model_receipts, "reads": reads, "observed_sources": list(observed.values())}
    atomic_json(output / "transcript.json", messages)
    atomic_json(output / "result.json", result)
    return result
