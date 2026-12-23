"""Work-record backend sharing the existing local transaction/receipt kernel.

No model, memory, case generator or business evaluator is imported here.
Separate storage/catalog version prevents silently extending old write grants.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from .common import DomainError, canonical, digest, transaction
from .product import Product
from .workflow_contracts import (
    DeleteRecord,
    QueryRecords,
    ReadRecord,
    WorkflowSeed,
    WorkRecord,
    WriteRecord,
    validate_records,
    workflow_tools,
)

ADAPTER = TypeAdapter(WorkRecord)


class WorkflowProduct(Product):
    storage_version = 4
    supported_versions = (0, 4)
    model_tools = staticmethod(workflow_tools)

    def __init__(self, directory: Path, seed: WorkflowSeed | None = None, *, create=True):
        existing = (directory / "project.sqlite").is_file()
        if seed is not None:
            seed = WorkflowSeed.model_validate(seed)
        if not existing and (seed is None or not create):
            raise DomainError("ENVIRONMENT_LOST", "A new workflow project needs an explicit seed")
        super().__init__(directory, orders=[], create=create)
        try:
            tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if existing and not {"workflow_seed", "workflow_records", "workflow_runs", "workflow_changes"} <= tables:
                raise DomainError("ENVIRONMENT_LOST", "Workflow storage is incomplete; never reseed it")
            with self.lock, transaction(self.db):
                self.db.execute("CREATE TABLE IF NOT EXISTS workflow_records(id TEXT PRIMARY KEY, body TEXT NOT NULL)")
                self.db.execute("CREATE TABLE IF NOT EXISTS workflow_seed(id INTEGER PRIMARY KEY CHECK(id=1), "
                                "body TEXT NOT NULL, hash TEXT NOT NULL)")
                self.db.execute("CREATE TABLE IF NOT EXISTS workflow_runs(run_id TEXT PRIMARY KEY, "
                                "revision INTEGER NOT NULL, records TEXT NOT NULL)")
                self.db.execute("CREATE TABLE IF NOT EXISTS workflow_changes(revision INTEGER PRIMARY KEY, "
                                "operation_id TEXT UNIQUE NOT NULL, body TEXT NOT NULL)")
                row = self.db.execute("SELECT * FROM workflow_seed WHERE id=1").fetchone()
                if row is None:
                    if existing or seed is None:
                        raise DomainError("ENVIRONMENT_LOST", "New workflow project requires an explicit seed")
                    seed = WorkflowSeed.model_validate(seed)
                    data = seed.model_dump(mode="json")
                    self.db.execute("INSERT INTO workflow_seed VALUES (1,?,?)", (canonical(data), digest(data)))
                    self.db.executemany("INSERT INTO workflow_records VALUES (?,?)",
                                        [(r.id, canonical(r.model_dump(mode="json"))) for r in seed.records])
                elif seed is not None and row["hash"] != digest(WorkflowSeed.model_validate(seed).model_dump(mode="json")):
                    raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Reopening cannot replace the assigned seed")
            self.verify_identity(self.generation)
        except BaseException:
            self.db.close()
            raise

    def verify_identity(self, generation, input_digest=None):
        super().verify_identity(generation)
        with self.lock:
            row = self.db.execute("SELECT * FROM workflow_seed WHERE id=1").fetchone()
            if row is None or digest(json.loads(row["body"])) != row["hash"] or (
                    input_digest is not None and input_digest != row["hash"]):
                raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Workflow seed differs from assigned snapshot")

    def _records(self):
        return [json.loads(r[0]) for r in self.db.execute("SELECT body FROM workflow_records ORDER BY id")]

    def _begin_run(self, run_id):
        self.db.execute("INSERT OR IGNORE INTO workflow_runs VALUES (?,?,?)",
                        (run_id, int(self._meta("revision")), canonical(self._records())))

    def _authorize(self, command):
        super()._authorize(command)
        if command.capability in {"workflow.create", "workflow.update", "workflow.delete"}:
            if not self.db.execute("SELECT allow_write FROM grants WHERE id=?", (command.grant_id,)).fetchone()[0]:
                raise DomainError("PERMISSION_DENIED", "This run has no local workflow write grant", 403)

    def _dispatch(self, command):
        revision = int(self._meta("revision"))
        name, args = command.capability, command.args
        if name == "workflow.query":
            query = QueryRecords.model_validate(args)
            rows = [r for r in self._records() if r["kind"] == query.kind]
            end = query.offset + query.limit
            return {"ok": True, "revision": revision, "records": rows[query.offset:end],
                    "total": len(rows), "next_offset": end if end < len(rows) else None}
        if name == "workflow.read":
            query = ReadRecord.model_validate(args)
            row = self.db.execute("SELECT body FROM workflow_records WHERE id=?", (query.id,)).fetchone()
            if not row:
                raise DomainError("RECORD_NOT_FOUND", "Record is absent")
            return {"ok": True, "revision": revision, "record": json.loads(row[0])}
        if name not in {"workflow.create", "workflow.update", "workflow.delete"}:
            raise DomainError("UNKNOWN_TOOL", "This backend exposes only workflow capabilities")
        write = DeleteRecord.model_validate(args) if name == "workflow.delete" else WriteRecord.model_validate(args)
        self._revision(write.expected_revision)
        record_id = write.id if name == "workflow.delete" else write.record.id
        rows = {r["id"]: r for r in self._records()}
        before = rows.get(record_id)
        if name == "workflow.create":
            if record_id in rows:
                raise DomainError("RECORD_EXISTS", "Use a new id or read the existing record")
            if len(rows) >= 1000:
                raise DomainError("PROJECT_CAPACITY", "Project record limit reached")
        elif record_id not in rows:
            raise DomainError("RECORD_NOT_FOUND", "Record is absent")
        if name == "workflow.delete":
            del rows[record_id]
        else:
            if name == "workflow.update" and rows[record_id]["kind"] != write.record.kind:
                raise DomainError("RECORD_KIND_IMMUTABLE", "Updating cannot change record kind")
            rows[record_id] = write.record.model_dump(mode="json")
        try:
            validate_records([ADAPTER.validate_python(r) for r in rows.values()])
        except (ValueError, ValidationError) as error:
            raise DomainError("RECORD_INTEGRITY", str(error)) from error
        if name == "workflow.delete":
            self.db.execute("DELETE FROM workflow_records WHERE id=?", (record_id,))
        else:
            self.db.execute("INSERT INTO workflow_records VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
                            (record_id, canonical(rows[record_id])))
        self.db.execute("UPDATE meta SET value=? WHERE key='revision'", (str(revision + 1),))
        change = {"revision": revision + 1, "operation_id": command.operation_id,
                  "run_id": command.run_id, "payload_hash": command.payload_hash(),
                  "capability": name, "record_id": record_id, "before": before, "after": rows.get(record_id)}
        self.db.execute("INSERT INTO workflow_changes VALUES (?,?,?)",
                        (revision + 1, command.operation_id, canonical(change)))
        return {"ok": True, "revision": revision + 1, "record_id": record_id,
                "record_digest": digest(rows[record_id]) if name != "workflow.delete" else None,
                "change_digest": digest(change)}

    def _snapshot(self, run_id):
        snapshot = super()._snapshot(run_id)
        seed = self.db.execute("SELECT * FROM workflow_seed WHERE id=1").fetchone()
        baseline = self.db.execute("SELECT * FROM workflow_runs WHERE run_id=?", (run_id,)).fetchone()
        start = baseline["revision"] if baseline else 0
        records = json.loads(baseline["records"]) if baseline else json.loads(seed["body"])["records"]
        changes = [json.loads(r[0]) for r in self.db.execute(
            "SELECT body FROM workflow_changes WHERE revision>? ORDER BY revision", (start,))]
        return {**snapshot, "input_digest": seed["hash"], "workflow": {
            "schema": "workflow/1", "project_id": json.loads(seed["body"])["project_id"],
            "records": self._records(), "baseline": {"revision": start, "records": records},
            "changes": changes}}
