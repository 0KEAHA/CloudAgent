"""Cross-boundary validation. Hashes detect mismatch; they are not remote attestation."""
from __future__ import annotations

from .common import DomainError, digest
from .contracts import Command

INFRA_ERRORS = {"STALE_GENERATION", "ENV_FROZEN", "INPUT_SNAPSHOT_MISMATCH", "IDEMPOTENCY_CONFLICT",
                "COMMAND_EXPIRED", "ARTIFACT_CORRUPT", "EXPORT_CONFLICT", "BAD_COMMAND",
                "NATIVE_OUTCOME_UNKNOWN", "NATIVE_STATE_CHANGED", "NATIVE_STATE_UNAVAILABLE",
                "NATIVE_ARTIFACT_CORRUPT", "TOOL_ENVIRONMENT_CHANGED"}


def operation_fact(command: Command, result: dict) -> dict | None:
    if not isinstance(result, dict) or type(result.get("ok")) is not bool:
        raise DomainError("INVALID_OPERATION_RECEIPT", "Executor returned no typed result")
    if not result["ok"] and result.get("error", {}).get("code") in INFRA_ERRORS:
        raise DomainError(result["error"]["code"], "Execution boundary failed; this is not a policy mistake")
    proof = result.get("operation_receipt")
    if proof is None:
        # Denial before admitting an operation produces no product journal entry.
        if not result["ok"] and result.get("error", {}).get("code") == "PERMISSION_DENIED":
            return None
        raise DomainError("INVALID_OPERATION_RECEIPT", "A persisted operation receipt is required")
    expected = {"operation_id": command.operation_id, "payload_hash": command.payload_hash(),
                "result_digest": digest({k: v for k, v in result.items() if k != "operation_receipt"})}
    if proof != expected:
        raise DomainError("INVALID_OPERATION_RECEIPT", "Returned result does not bind to the proposed command")
    return {"id": proof["operation_id"], "payload_hash": proof["payload_hash"], "result_digest": proof["result_digest"]}


def verify_final(doc: dict, frozen: dict):
    snapshot = frozen.get("snapshot")
    if not isinstance(snapshot, dict) or digest(snapshot) != frozen.get("digest"):
        raise DomainError("SNAPSHOT_DIGEST_MISMATCH", "Final snapshot content is missing or inconsistent")
    if snapshot.get("schema") != "product-snapshot/2" or snapshot.get("run_id") != doc["id"]:
        raise DomainError("SNAPSHOT_SCOPE_MISMATCH", "Snapshot does not belong to this run/schema")
    if snapshot.get("generation") != doc["target"].get("generation"):
        raise DomainError("STALE_GENERATION", "Final snapshot belongs to a different execution instance")
    expected_input = doc["target"].get("input_digest")
    if expected_input and snapshot.get("input_digest") != expected_input:
        raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Final input differs from the assigned fixture")
    expected = {r["id"]: r for r in doc.get("operation_receipts", [])}
    entries = snapshot.get("operations", [])
    actual = {r["id"]: r for r in entries}
    if len(actual) != len(entries) or any(actual.get(key) != value for key, value in expected.items()):
        raise DomainError("OPERATION_EVIDENCE_MISMATCH", "Final operation journal differs from accepted effects")
    if doc.get("termination") in {"completed", "call_budget", "invalid_action"} and set(expected) != set(actual):
        raise DomainError("OPERATION_EVIDENCE_MISMATCH", "A successful attempt contains unobserved operations")


def calls_complete(run_id: str, count: int, receipts: list[dict]) -> bool:
    return bool(count and len(receipts) == count and [r.get("call_id") for r in receipts] ==
                [f"m_{run_id}_{i}" for i in range(1, count+1)])


def validate_training_result(receipt: dict, expected: dict):
    if (receipt.get("schema") != "run-receipt/2" or receipt.get("run_id") != expected["run_id"] or
            receipt.get("release_id") != expected["release_id"] or receipt.get("profile") != "training" or
            receipt.get("binding_id") != expected["binding_id"] or
            receipt.get("request_digest") != expected["request_digest"]):
        raise DomainError("RUN_RECEIPT_MISMATCH", "Result identity/release/binding differs from the submitted attempt")
    reads = receipt.get("knowledge_receipts", [])
    snapshot = receipt.get("knowledge_snapshot")
    if snapshot != expected.get("knowledge_snapshot") or any(
            r.get("index") != i + 1 or r.get("snapshot_digest") != snapshot or snapshot is None
            for i, r in enumerate(reads)):
        raise DomainError("KNOWLEDGE_EVIDENCE_MISMATCH", "Read evidence differs from the submitted knowledge snapshot")
    count = receipt.get("call_count", 0)
    if not calls_complete(expected["run_id"], count, receipt.get("model_receipts", [])) or count > expected["max_calls"]:
        raise DomainError("TRACE_SET_MISMATCH", "Accepted model calls are not the complete submitted sequence")
    if receipt.get("termination") not in {"completed", "call_budget", "invalid_action"}:
        raise DomainError("INVALID_TRAINING_TERMINATION", "Infrastructure failure/cancellation cannot become a policy reward")
    target = receipt.get("execution_target", {})
    expected_target = expected.get("execution_target", {"kind": "sandbox"})
    if (any(target.get(k) != v for k, v in expected_target.items()) or
            target.get("input_digest") != expected["input_digest"]):
        raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Receipt is not tied to the submitted training input")
    frozen = receipt.get("result")
    if not frozen or frozen.get("frozen") is not True:
        raise DomainError("FINAL_STATE_UNAVAILABLE", "Training requires a frozen environment result")
    verify_final({"id": expected["run_id"], "target": target, "termination": receipt["termination"],
                  "operation_receipts": receipt.get("operation_receipts", [])}, frozen)
