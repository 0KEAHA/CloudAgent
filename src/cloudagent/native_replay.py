"""Local write-ahead reconciliation for an exclusively owned OpenRefine project.

OpenRefine is outside SQLite's transaction. A pending intent is NEVER resent.
Only exact observed history completion permits receipt recovery. Partial/unknown
effects stay fenced. Inputs/recipes are provisioned by the operator, not the LLM.
"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .common import DomainError, canonical, connect, digest, transaction
from .contracts import Command


def sha(data):
    return hashlib.sha256(data).hexdigest()


def table_digest(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    rows = list(reader)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("Native input needs unique, named columns")
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError("Ragged CSV is not an accepted native snapshot")
    return digest({"columns": reader.fieldnames, "rows": rows}), len(rows)


def normalized(operations):
    # Versioned, reviewed aliases observed in native AST serialization. This is
    # NOT a general GREL parser: no regex rewrite, expression trimming or removal
    # of unknown fields. All other arguments must still compare exactly.
    aliases = {"value": "grel:value", "grel:row.record.cells['_identifiers-1'].value[0]":
               "grel:row.record.cells.get('_identifiers-1').value.get(0)"}
    result = []
    for operation in operations:
        op = json.loads(canonical({k: v for k, v in operation.items() if k != "description"}))
        for expression_owner in [op, *op.get("engineConfig", {}).get("facets", [])]:
            if expression_owner.get("expression") in aliases:
                expression_owner["expression"] = aliases[expression_owner["expression"]]
        result.append(op)
    return result


def persist_bytes(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise DomainError("NATIVE_ARTIFACT_CORRUPT", "Existing content-addressed artifact changed")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        os.chmod(temp, 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class OpenRefineAPI:
    def __init__(self, url, project_id, server_hash):
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.username or parsed.password:
            raise ValueError("Native adapter accepts an isolated loopback server only")
        if not str(project_id).isdigit():
            raise ValueError("Invalid native project identity")
        self.project_id, self.server_hash = str(project_id), server_hash
        self.client = httpx.Client(base_url=url, trust_env=False, timeout=60, follow_redirects=False)

    def json_get(self, path, *, project=True):
        response = self.client.get("/command/core/" + path, params={"project": self.project_id} if project else {})
        response.raise_for_status()
        result = response.json()
        if result.get("code") == "error":
            raise DomainError("NATIVE_STATE_UNAVAILABLE", "Native project state cannot be read")
        return result

    def observe(self):
        if digest(self.json_get("get-version", project=False)) != self.server_hash:
            raise DomainError("NATIVE_STATE_CHANGED", "Native server fingerprint changed")
        history = self.json_get("get-history")
        entries = self.json_get("get-operations")["entries"]
        if history["future"] or len(history["past"]) != len(entries):
            raise DomainError("NATIVE_STATE_CHANGED", "Undo/future or incomplete operation history")
        return {"history_ids": [h["id"] for h in history["past"]],
                "operations": normalized([entry["operation"] for entry in entries])}

    def token(self):
        return self.json_get("get-csrf-token", project=False)["token"]

    def apply(self, operations):
        response = self.client.post("/command/core/apply-operations", data={"project": self.project_id,
            "operations": canonical(operations), "csrf_token": self.token()})
        response.raise_for_status()
        return response.json()

    def export_csv(self):
        response = self.client.post("/command/core/export-rows/result.csv", data={"project": self.project_id,
            "format": "csv", "engine": canonical({"facets": [], "mode": "row-based"}), "csrf_token": self.token()})
        response.raise_for_status()
        return response.content

    def export_project(self):
        # Upstream ensures the project is saved before exporting. Retain the
        # complete archive as well as CSV; CSV alone loses native undo/history.
        response = self.client.post("/command/core/export-project", data={"project": self.project_id})
        response.raise_for_status()
        if not response.content.startswith(b"\x1f\x8b"):
            raise DomainError("NATIVE_STATE_UNAVAILABLE", "Native project export did not return a gzip archive")
        return response.content

    def close(self):
        self.client.close()


class NativeReplayJournal:
    def __init__(self, directory: Path, api, identity: dict):
        if identity.get("project_id") != api.project_id or identity.get("server_hash") != api.server_hash:
            raise ValueError("Transport differs from assigned native identity")
        directory.mkdir(parents=True, exist_ok=True)
        self.directory, self.api, self.identity = directory, api, identity
        self.lock = threading.RLock()
        self.fence = (directory / "owner.lock").open("a")
        try:
            fcntl.flock(self.fence, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.db = connect(directory / "native.sqlite")
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1) or (version == 0 and self.db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()):
                raise ValueError("Unsupported native journal schema")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS native_identity(id INTEGER PRIMARY KEY CHECK(id=1),body TEXT,hash TEXT);
                CREATE TABLE IF NOT EXISTS native_intents(id TEXT PRIMARY KEY,body TEXT,hash TEXT,result TEXT);
                PRAGMA user_version=1;
            """)
            with transaction(self.db):
                row = self.db.execute("SELECT * FROM native_identity WHERE id=1").fetchone()
                if row is None:
                    self.db.execute("INSERT INTO native_identity VALUES (1,?,?)", (canonical(identity), digest(identity)))
                elif row["body"] != canonical(identity) or row["hash"] != digest(identity):
                    raise DomainError("NATIVE_STATE_CHANGED", "Cannot attach journal to a different project or input")
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self.fence.close()
            raise

    def _verify_artifacts(self, result):
        for name in ("csv", "project"):
            artifact = result["artifacts"][name]
            path = self.directory / "artifacts" / artifact["sha256"]
            if not path.is_file() or sha(path.read_bytes()) != artifact["sha256"]:
                raise DomainError("NATIVE_ARTIFACT_CORRUPT", "Native receipt artifact is absent or changed")

    def execute(self, command: Command, operations: list[dict], *, after_effect=None, allow_dispatch=True):
        """Caller owns run authorization. after_effect is a local fault-test hook."""
        with self.lock:
            if not operations or any(not isinstance(op, dict) or not isinstance(op.get("op"), str) for op in operations):
                raise ValueError("A nonempty, preapproved operation list is required")
            row = self.db.execute("SELECT * FROM native_intents WHERE id=?", (command.operation_id,)).fetchone()
            fresh = row is None
            if fresh:
                if not allow_dispatch:
                    raise DomainError("NATIVE_OUTCOME_UNKNOWN", "Reconciliation cannot create a new native intent")
                if self.db.execute("SELECT 1 FROM native_intents WHERE result IS NULL LIMIT 1").fetchone():
                    raise DomainError("NATIVE_OUTCOME_UNKNOWN", "Reconcile the pending operation before another write")
                before = self.api.observe()
                # One successful recipe per isolated project; reject accidental
                # reuse of an already transformed source under a fresh run ID.
                if before["history_ids"]:
                    raise DomainError("NATIVE_STATE_CHANGED", "A replay requires its original empty-history snapshot")
                csv_body = self.api.export_csv()
                if table_digest(csv_body)[0] != self.identity["input_table_digest"]:
                    raise DomainError("NATIVE_STATE_CHANGED", "Native input differs from the assigned snapshot")
                intent = {"command": command.model_dump(mode="json"), "payload_hash": command.payload_hash(),
                          "identity": self.identity, "recipe": operations, "before": before}
                with transaction(self.db):
                    self.db.execute("INSERT INTO native_intents VALUES (?,?,?,NULL)",
                                    (command.operation_id, canonical(intent), digest(intent)))
            else:
                intent = json.loads(row["body"])
                if digest(intent) != row["hash"] or intent["identity"] != self.identity:
                    raise DomainError("NATIVE_STATE_CHANGED", "Native intent was altered")
                if intent["payload_hash"] != command.payload_hash() or intent["recipe"] != operations:
                    raise DomainError("IDEMPOTENCY_CONFLICT", "Native operation ID cannot acquire a new payload")
                if row["result"] is not None:
                    wrapper = json.loads(row["result"])
                    if digest(wrapper["body"]) != wrapper["hash"]:
                        raise DomainError("NATIVE_ARTIFACT_CORRUPT", "Native receipt changed")
                    self._verify_artifacts(wrapper["body"])
                    if (self.api.observe() != wrapper["body"]["state"] or
                            table_digest(self.api.export_csv())[0] != wrapper["body"]["table_digest"]):
                        raise DomainError("NATIVE_STATE_CHANGED", "Native project no longer matches its committed effect")
                    return wrapper["body"]
            response = None
            if fresh:
                try:
                    response = self.api.apply(operations)
                except (httpx.HTTPError, ValueError):
                    # Dispatch may already have happened. Only observation below
                    # can reconcile it; the pending request is never reissued.
                    pass
                if after_effect:
                    after_effect()
            observed = self.api.observe()
            expected_ops = intent["before"]["operations"] + normalized(operations)
            complete = (observed["operations"] == expected_ops and
                        len(observed["history_ids"]) == len(expected_ops) and
                        observed["history_ids"][:len(intent["before"]["history_ids"])] == intent["before"]["history_ids"])
            # A synchronously observed, known preflight rejection can be a policy
            # observation. A recovered unchanged state cannot prove rejection.
            rejected = (response is not None and response.get("code") == "error" and
                "is referenced in the list of operations but is absent from the project" in
                (response.get("message") or "") and observed == intent["before"])
            if not complete and not rejected:
                raise DomainError("NATIVE_OUTCOME_UNKNOWN", "No exact native completion proof; do not reapply")
            archive, csv_body = self.api.export_project(), self.api.export_csv()
            if self.api.observe() != observed:
                raise DomainError("NATIVE_STATE_CHANGED", "Native history changed while sealing artifacts")
            for data in (archive, csv_body):
                persist_bytes(self.directory / "artifacts" / sha(data), data)
            table_hash, count = table_digest(csv_body)
            result = {"schema": "native-replay-receipt/1", "operation_id": command.operation_id,
                      "payload_hash": command.payload_hash(), "intent_hash": digest(intent),
                      "identity": self.identity, "recipe_hash": digest(operations), "completed": complete,
                      "state": observed, "table_digest": table_hash, "row_count": count,
                      "artifacts": {"csv": {"sha256": sha(csv_body), "bytes": len(csv_body)},
                                    "project": {"sha256": sha(archive), "bytes": len(archive)}}}
            with transaction(self.db):
                self.db.execute("UPDATE native_intents SET result=? WHERE id=? AND result IS NULL",
                                (canonical({"body": result, "hash": digest(result)}), command.operation_id))
            return result

    def pending(self):
        return self.db.execute("SELECT id FROM native_intents WHERE result IS NULL").fetchall()

    def completed_receipts(self):
        results = []
        for row in self.db.execute("SELECT * FROM native_intents ORDER BY rowid"):
            intent = json.loads(row["body"])
            if digest(intent) != row["hash"] or intent["identity"] != self.identity:
                raise DomainError("NATIVE_STATE_CHANGED", "Native intent changed")
            if row["result"] is None:
                continue
            wrapper = json.loads(row["result"])
            result = wrapper["body"]
            if (digest(result) != wrapper["hash"] or result["intent_hash"] != row["hash"] or
                    result["operation_id"] != row["id"] or result["identity"] != self.identity or
                    result["payload_hash"] != intent["payload_hash"] or result["recipe_hash"] != digest(intent["recipe"])):
                raise DomainError("NATIVE_ARTIFACT_CORRUPT", "Native result binding changed")
            self._verify_artifacts(result)
            results.append(result)
        return results

    def commands_for_run(self, run_id):
        commands = []
        for row in self.db.execute("SELECT * FROM native_intents ORDER BY rowid"):
            intent = json.loads(row["body"])
            if digest(intent) != row["hash"] or intent["identity"] != self.identity:
                raise DomainError("NATIVE_STATE_CHANGED", "Native intent changed")
            command = Command.model_validate(intent["command"])
            if command.operation_id != row["id"] or command.payload_hash() != intent["payload_hash"]:
                raise DomainError("NATIVE_STATE_CHANGED", "Original native command binding changed")
            if command.run_id == run_id:
                commands.append(command)
        return commands

    def close(self):
        self.db.close()
        self.fence.close()
        self.api.close()
