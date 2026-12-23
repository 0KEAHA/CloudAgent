from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .common import DomainError, digest, now
from .contracts import Command
from .evidence import calls_complete, operation_fact, verify_final
from .execution import DeviceExecution, DeviceHub, DeviceUnavailable, SandboxExecution
from .knowledge_reader import authorize_knowledge
from .models import ChatModelPort
from .runtime import Releases, parse_tool
from .store import RunStore

log = logging.getLogger(__name__)


class Engine:
    def __init__(self, store: RunStore, releases: Releases, hub: DeviceHub, directory: Path,
                 interactive_slots: int = 1, training_slots: int = 2, *, executions=None, model=None,
                 device_token: str | dict[str, str] = ""):
        self.store, self.releases, self.hub, self.directory = store, releases, hub, directory
        self.runtimes = releases.runtimes
        self.slots = {"interactive": interactive_slots, "training": training_slots}
        self.running: dict[str, asyncio.Task] = {}
        self.executions = executions if executions is not None else {
            "sandbox": SandboxExecution(directory), "device": DeviceExecution(hub, device_token)}
        self.model = model or ChatModelPort()

    def execution(self, doc):
        port = self.executions.get(doc["target"]["kind"])
        if port is None:
            raise DomainError("EXECUTION_UNAVAILABLE", "Pinned execution provider is unavailable")
        return port

    async def close(self):
        for port in self.executions.values():
            if hasattr(port, "aclose"):
                await port.aclose()
            else:
                port.close()
        await self.model.close()
        for reader in self.releases.readers.values():
            reader.close()
        for source in self.releases.lesson_sources.values():
            source.close()

    def recover(self):
        for doc in self.store.active():
            if doc.get("pending", {}).get("kind") == "model":
                # We cannot know whether a non-idempotent provider has sampled.
                # Seal as invalid, never silently call it again.
                doc["termination"] = "infrastructure_error"
                doc["error"] = "UNCERTAIN_MODEL_AFTER_RESTART"
                doc["pending"] = {}
                doc["state"] = "DRAINING"
                self.store.save(doc, "run.recovery_ambiguous_model")
            elif doc.get("pending", {}).get("kind") == "tool":
                self.store.save(doc, "run.recovery_pending_operation", {
                    "operation_id": doc["pending"]["command"]["operation_id"]})

    async def scheduler(self):
        self.recover()
        try:
            while True:
                for run_id, task in list(self.running.items()):
                    if task.done():
                        self.running.pop(run_id)
                        # Unexpected exceptions are reported, never swallowed as success.
                        if not task.cancelled() and task.exception():
                            log.error("Run worker failed: %s", run_id, exc_info=task.exception())
                active_profiles = {p: sum(self.store.load(i)["request"]["profile"] == p for i in self.running)
                                   for p in self.slots}
                for doc in self.store.active():
                    p = doc["request"]["profile"]
                    if doc["id"] in self.running:
                        continue
                    if doc["cancel_requested"] and not doc.get("termination"):
                        doc["termination"] = "cancelled"
                    if not doc.get("started_at") and now() > doc["queue_deadline"]:
                        doc["termination"], doc["error"] = "infrastructure_error", "QUEUE_TIMEOUT"
                    if doc.get("deadline") and now() > doc["deadline"] and not doc.get("termination"):
                        doc["termination"], doc["error"] = "infrastructure_error", "EXECUTION_TIMEOUT"
                    if doc.get("termination") and not doc.get("started_at"):
                        await self.seal(doc, None)
                        continue
                    if not self.execution(doc).available(doc["target"]):
                        state = "NEEDS_RECONCILIATION" if doc.get("termination") else "WAITING_DEVICE"
                        if doc["state"] != state:
                            doc["state"] = state
                            self.store.save(doc, "device.unavailable")
                        continue
                    if doc.get("termination") and doc["state"] not in ("DRAINING", "NEEDS_RECONCILIATION"):
                        doc["state"] = "DRAINING"
                        self.store.save(doc, "run.draining")
                    if active_profiles[p] >= self.slots[p] or now() < doc.get("next_attempt_at", 0):
                        continue
                    self.running[doc["id"]] = asyncio.create_task(self.drive(doc["id"]))
                    active_profiles[p] += 1
                await asyncio.sleep(0.05)
        finally:
            for task in self.running.values():
                task.cancel()
            await asyncio.gather(*self.running.values(), return_exceptions=True)
            await self.close()

    async def drive(self, run_id: str):
        try:
            while True:
                await asyncio.sleep(0)
                doc = self.store.load(run_id)
                if doc["state"] == "SEALED":
                    return
                if doc["release"]["id"] not in self.releases.items:
                    doc["termination"], doc["error"] = "infrastructure_error", "RELEASE_UNAVAILABLE"
                if doc["cancel_requested"] and not doc.get("termination"):
                    doc["termination"] = "cancelled"
                if doc.get("deadline") and now() > doc["deadline"] and not doc.get("termination"):
                    doc["termination"], doc["error"] = "infrastructure_error", "EXECUTION_TIMEOUT"
                if doc.get("termination"):
                    await self.finish(doc)
                    return
                if doc.get("checkpoint_schema") != 2:
                    raise DomainError("CHECKPOINT_INCOMPATIBLE", "Explicit checkpoint migration required")
                runtime = self.runtimes.resolve(doc["release"], doc["runtime_state"])
                if not doc.get("started_at"):
                    doc["target"] = await self.execution(doc).prepare(doc)
                    doc["started_at"] = now()
                    doc["deadline"] = now() + doc["request"]["execution_seconds"]
                    doc["state"] = "RUNNING"
                    self.store.save(doc, "run.started", {"target_kind": doc["target"]["kind"]})
                proposal = runtime.next(doc["runtime_state"], doc["release"], doc["request"]["max_tokens"])
                if proposal.kind == "tool":
                    await self.tool_step(doc, runtime, proposal.call)
                elif proposal.kind == "model":
                    await self.model_step(doc, runtime, proposal.body)
                elif proposal.kind == "finish" and proposal.reason in {"completed", "invalid_action"}:
                    if doc.get("pending"):
                        raise DomainError("RUNTIME_STATE_MISMATCH", "Cannot finish with an unobserved effect")
                    doc["termination"], doc["answer"] = proposal.reason, proposal.answer
                    self.store.save(doc, "runtime.finished")
                else:
                    raise DomainError("INVALID_RUNTIME_PROPOSAL", "Unsupported runtime transition")
        except DeviceUnavailable:
            doc = self.store.load(run_id)
            doc["state"] = "NEEDS_RECONCILIATION" if doc.get("termination") else "WAITING_DEVICE"
            self.store.save(doc, "device.awaiting_receipt")
        except DomainError as e:
            doc = self.store.load(run_id)
            closing = doc["state"] in ("DRAINING", "NEEDS_RECONCILIATION")
            doc["termination"], doc["error"] = "infrastructure_error", e.code
            doc["state"] = "NEEDS_RECONCILIATION" if closing else "DRAINING"
            doc["failures"] = doc.get("failures", 0) + 1
            doc["next_attempt_at"] = now() + min(30, 2 ** min(doc["failures"], 5))
            self.store.save(doc, "run.infrastructure_error", {"code": e.code})
        except asyncio.CancelledError:
            # Graceful process shutdown preserves pending operations/checkpoints.
            raise
        except Exception as e:
            log.exception("Unexpected failure in run %s", run_id)
            doc = self.store.load(run_id)
            doc["termination"], doc["error"] = "infrastructure_error", type(e).__name__
            doc["state"] = "DRAINING"
            doc["next_attempt_at"] = now() + 10
            self.store.save(doc, "run.infrastructure_error", {"code": type(e).__name__})

    async def model_step(self, doc, runtime, body):
        if doc.get("pending"):
            raise DomainError("RUNTIME_STATE_MISMATCH", "Cannot replace a pending effect with a model call")
        if doc["call_count"] >= doc["request"]["max_calls"]:
            doc["termination"] = "call_budget"
            self.store.save(doc, "run.call_budget")
            return
        binding = self.store.binding(doc["binding_id"], doc["owner"])
        doc["call_count"] += 1
        call_id = f"m_{doc['id']}_{doc['call_count']}"
        doc["pending"] = {"kind": "model", "id": call_id, "request_digest": digest(body)}
        self.store.save(doc, "model.requested", {"call_id": call_id})
        try:
            response, receipt = await asyncio.wait_for(self.model.sample(binding, body, call_id),
                timeout=max(0.01, min(45, doc["deadline"] - now())))
        except TimeoutError as e:
            raise DomainError("MODEL_DEADLINE_UNCERTAIN", "Model deadline elapsed; do not replace this sample") from e
        doc["model_receipts"].append({**receipt, "request_digest": digest(body)})
        doc["runtime_state"] = runtime.accept_model(doc["runtime_state"], response)
        doc["pending"] = {}
        self.store.save(doc, "model.accepted", {"call_id": call_id, "evidence_kind": receipt["kind"]})

    async def tool_step(self, doc, runtime, call):
        try:
            name, args = parse_tool(call, doc["release"]["tools"])
            if name == "metric.lookup" and args != {"name": doc["release"]["metric"]["name"]}:
                raise DomainError("INVALID_ARGUMENTS", "Only the pinned metric is available")
        except DomainError as e:
            if doc.get("pending"):
                raise DomainError("RUNTIME_STATE_MISMATCH", "A recovered proposal changed") from e
            result = e.as_dict()
        else:
            if name == "metric.lookup":
                if doc.get("pending"):
                    raise DomainError("RUNTIME_STATE_MISMATCH", "A recovered proposal changed")
                result = {"ok": True, **doc["release"]["metric"]}
            elif call["function"]["name"] in doc["release"].get("cloud_tools", []):
                if doc.get("pending"):
                    raise DomainError("RUNTIME_STATE_MISMATCH", "Cloud read cannot replace a pending local effect")
                binding = doc["release"]["knowledge_provider"]
                authorize_knowledge(doc["release"], doc["owner"], doc["request"])
                reader = self.releases.readers.get(binding["key"])
                if reader is None:
                    raise DomainError("KNOWLEDGE_UNAVAILABLE", "Pinned reader is not deployed")
                result = reader.call(call["function"]["name"], args, binding["snapshot"])
                # Pure reads may be repeated after a crash before store.save. The
                # provider must serve exactly the pinned immutable snapshot.
                proofs = doc.setdefault("knowledge_receipts", [])
                proofs.append({"index": len(proofs) + 1, "tool_call_id": call["id"],
                               "request_digest": digest(call), "result_digest": digest(result),
                               "snapshot_digest": digest(binding["snapshot"])})
            else:
                if not doc.get("pending"):
                    doc["operation_count"] += 1
                    command = Command(operation_id=f"op_{doc['id']}_{doc['operation_count']}", run_id=doc["id"],
                        generation=doc["target"]["generation"], grant_id=doc["target"]["grant_id"],
                        capability=name, args=args, expires_at=doc["deadline"])
                    doc["pending"] = {"kind": "tool", "command": command.model_dump(), "proposal_digest": digest(call)}
                    self.store.save(doc, "operation.proposed", {"operation_id": command.operation_id, "capability": name})
                if doc["pending"].get("proposal_digest") != digest(call):
                    raise DomainError("RUNTIME_STATE_MISMATCH", "Recovered proposal differs from committed intent")
                command = Command.model_validate(doc["pending"]["command"])
                result = await self.execution(doc).execute(doc, command)
                fact = operation_fact(command, result)
                if fact:
                    doc["operation_receipts"].append(fact)
        doc["runtime_state"] = runtime.accept_tool(doc["runtime_state"], call, result)
        pending_id = doc.get("pending", {}).get("command", {}).get("operation_id")
        doc["pending"] = {}
        doc["state"] = "RUNNING"
        self.store.save(doc, "operation.observed", {"operation_id": pending_id,
            "capability": call["function"]["name"], "ok": result.get("ok", False),
            "error": result.get("error", {}).get("code"), "result": result})

    async def finish(self, doc):
        doc["state"] = "DRAINING"
        self.store.save(doc, "run.draining", {"termination": doc["termination"]})
        frozen = await self.execution(doc).finalize(doc) if doc.get("started_at") else None
        await self.seal(doc, frozen)

    async def seal(self, doc, frozen):
        if frozen is not None:
            verify_final(doc, frozen)
        receipts = doc["model_receipts"]
        complete = calls_complete(doc["id"], doc["call_count"], receipts)
        eligible = doc.get("termination") in {"completed", "call_budget", "invalid_action"}
        if doc.get("session_id"):
            runtime = self.runtimes.resolve(doc["release"], doc["runtime_state"])
            doc["session_turn_messages"] = runtime.messages(doc["runtime_state"])[doc["session_context_length"]:]
        doc["receipt"] = {
            "schema": "run-receipt/2", "run_id": doc["id"], "release_id": doc["release"]["id"],
            "runtime_build": doc["release"]["runtime_build"], "runtime_id": doc["release"].get("runtime_id"),
            "binding_id": doc.get("binding_id"), "profile": doc["request"]["profile"],
            "request_digest": digest(doc["request"]),
            "execution_target": {k: v for k, v in doc["target"].items() if k != "grant_id"},
            "operation_receipts": doc.get("operation_receipts", []), "call_count": doc["call_count"],
            "knowledge_receipts": doc.get("knowledge_receipts", []),
            "knowledge_snapshot": digest(doc["release"]["knowledge_provider"]["snapshot"])
                                  if doc["release"].get("knowledge_provider") else None,
            "termination": doc.get("termination", "infrastructure_error"), "error": doc.get("error"),
            "model_receipts": receipts, "call_set_complete": complete,
            "raw_trace_candidate": bool(complete and eligible and frozen and all(r.get("raw_trace_available") for r in receipts)),
            "training_admission": "trainer_must_validate_group_policy_and_reward",
            "result": frozen, "sealed_at": now(),
        }
        doc["state"] = "SEALED"
        doc["pending"] = {}
        self.store.save(doc, "run.sealed", {"termination": doc["receipt"]["termination"],
                                           "raw_trace_candidate": doc["receipt"]["raw_trace_candidate"]})
        self.execution(doc).release(doc["id"])
