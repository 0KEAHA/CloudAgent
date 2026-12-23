from __future__ import annotations

import json
import threading
from pathlib import Path

from .common import DomainError, canonical, connect, digest, now, transaction
from .sessions import ConversationStore


class RunStore:
    """Single-scheduler reference store. A saved pending command IS the outbox.

    HTTP cancellation updates a separate column, so a stale runtime checkpoint
    cannot overwrite it. No network I/O occurs inside any transaction.
    """

    def __init__(self, path: Path):
        self.db = connect(path)
        self.lock = threading.RLock()
        if self.db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1, 2):
            raise RuntimeError("Unsupported control schema")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS runs(
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, idem_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL, state TEXT NOT NULL, document TEXT NOT NULL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                UNIQUE(owner, idem_key));
            CREATE TABLE IF NOT EXISTS events(
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, timestamp REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS events_run ON events(run_id,sequence);
            CREATE TABLE IF NOT EXISTS bindings(id TEXT PRIMARY KEY, owner TEXT, document TEXT);
            CREATE TABLE IF NOT EXISTS service_config(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            PRAGMA user_version=2;
        """)

        self.sessions = ConversationStore(self.db, self.lock)

    def _event(self, run_id: str, kind: str, data: dict):
        cursor = self.db.execute("INSERT INTO events(run_id,kind,payload,timestamp) VALUES (?,?,?,?)",
                                 (run_id, kind, canonical(data), now()))
        return cursor.lastrowid

    def create(self, document: dict, request: dict, production_binding: dict | None = None) -> tuple[dict, bool]:
        with self.lock, transaction(self.db):
            row = self.db.execute("SELECT * FROM runs WHERE owner=? AND idem_key=?",
                                  (document["owner"], request["idempotency_key"])).fetchone()
            if row:
                if row["fingerprint"] != digest(request):
                    raise DomainError("IDEMPOTENCY_CONFLICT", "Create key reused for a different request")
                return json.loads(row["document"]), False
            if self.db.execute("SELECT 1 FROM runs WHERE id=?", (document["id"],)).fetchone():
                raise DomainError("RUN_ID_CONFLICT", "Run ID already exists")
            self.sessions.admit(document)
            if production_binding is not None:
                self.db.execute("INSERT INTO bindings VALUES (?,?,?)", (
                    production_binding["id"], document["owner"], canonical(production_binding)))
            if request.get("binding_id"):
                binding = self.binding(request["binding_id"], document["owner"])
                if binding["expires_at"] < now():
                    raise DomainError("MODEL_BINDING_EXPIRED", "Binding expired before admission")
                if binding.get("run_id") and binding["run_id"] != document["id"]:
                    raise DomainError("BINDING_ALREADY_USED", "One episode binding can belong to only one run")
                binding["run_id"] = document["id"]
                self.db.execute("UPDATE bindings SET document=? WHERE id=?", (canonical(binding), binding["id"]))
            self.db.execute("INSERT INTO runs(id,owner,idem_key,fingerprint,state,document) VALUES (?,?,?,?,?,?)",
                            (document["id"], document["owner"], request["idempotency_key"], digest(request),
                             document["state"], canonical(document)))
            self._event(document["id"], "run.accepted", {"release": document["release"]["id"],
                                                       "profile": request["profile"]})
            return document, True

    def existing_create(self, owner: str, request: dict) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT * FROM runs WHERE owner=? AND idem_key=?", (owner, request["idempotency_key"])).fetchone()
            if row:
                if row["fingerprint"] != digest(request):
                    raise DomainError("IDEMPOTENCY_CONFLICT", "Create key reused for a different request")
                return self.load(row["id"], owner)
            return None

    def load(self, run_id: str, owner: str | None = None) -> dict:
        with self.lock:
            row = self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row or (owner is not None and row["owner"] != owner):
                raise DomainError("NOT_FOUND", "Run does not exist in this scope", 404)
            doc = json.loads(row["document"])
            doc["cancel_requested"] = bool(row["cancel_requested"])
            return doc

    def save(self, doc: dict, event: str, data: dict | None = None):
        with self.lock, transaction(self.db):
            current = self.db.execute("SELECT state,cancel_requested FROM runs WHERE id=?", (doc["id"],)).fetchone()
            if current["state"] == "SEALED":
                raise DomainError("RUN_ALREADY_SEALED", "A sealed result is immutable")
            if event == "run.sealed" and current["cancel_requested"]:
                if doc["receipt"]["termination"] in {"completed", "call_budget", "invalid_action"}:
                    doc["termination"] = doc["receipt"]["termination"] = "cancelled"
                doc["receipt"]["raw_trace_candidate"] = False
                data = {**(data or {}), "termination": doc["receipt"]["termination"], "raw_trace_candidate": False}
            if event == "run.sealed":
                self.sessions.finish(doc)
            cursor = self._event(doc["id"], event, data or {})
            if event == "run.sealed":
                doc["receipt"]["event_cursor"] = cursor
            self.db.execute("UPDATE runs SET state=?,document=? WHERE id=?",
                            (doc["state"], canonical(doc), doc["id"]))

    def cancel(self, run_id: str, owner: str):
        with self.lock, transaction(self.db):
            row = self.db.execute("SELECT state FROM runs WHERE id=? AND owner=?", (run_id, owner)).fetchone()
            if not row:
                raise DomainError("NOT_FOUND", "Run does not exist in this scope", 404)
            if row["state"] != "SEALED":
                self.db.execute("UPDATE runs SET cancel_requested=1 WHERE id=?", (run_id,))
                self._event(run_id, "run.cancel_requested", {})

    def active(self) -> list[dict]:
        with self.lock:
            return [self.load(r[0]) for r in self.db.execute("SELECT id FROM runs WHERE state!='SEALED' ORDER BY rowid")]

    def list_runs(self, owner: str) -> list[dict]:
        with self.lock:
            return [self.load(r[0]) for r in self.db.execute("SELECT id FROM runs WHERE owner=? ORDER BY rowid DESC LIMIT 100", (owner,))]

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        with self.lock:
            return [{"sequence": r["sequence"], "kind": r["kind"], "data": json.loads(r["payload"]),
                     "timestamp": r["timestamp"]} for r in self.db.execute(
                "SELECT * FROM events WHERE run_id=? AND sequence>? ORDER BY sequence LIMIT 500", (run_id, after))]

    def sealed_after(self, owner: str, after: int, limit: int = 20) -> list[dict]:
        """Owner-filtered durable completion stream, independent of worker uptime."""
        if not owner or type(after) is not int or after < 0 or not 1 <= limit <= 100:
            raise ValueError("Expected an owner, nonnegative cursor and bounded page")
        with self.lock:
            return [{"sequence": row["sequence"], "run": self.load(row["run_id"], owner)}
                    for row in self.db.execute(
                        "SELECT e.sequence,e.run_id FROM events e JOIN runs r ON r.id=e.run_id "
                        "WHERE r.owner=? AND r.state='SEALED' AND e.kind='run.sealed' AND e.sequence>? "
                        "ORDER BY e.sequence LIMIT ?", (owner, after, limit))]

    def bind(self, binding: dict):
        with self.lock, transaction(self.db):
            self.db.execute("INSERT INTO bindings VALUES (?,?,?)", (binding["id"], binding["owner"], canonical(binding)))

    def binding(self, binding_id: str, owner: str) -> dict:
        with self.lock:
            row = self.db.execute("SELECT document FROM bindings WHERE id=? AND owner=?", (binding_id, owner)).fetchone()
            if not row:
                raise DomainError("BINDING_NOT_FOUND", "Model binding does not exist in this scope", 404)
            return json.loads(row[0])

    def close(self):
        self.db.close()

    def get_config(self, key: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT value FROM service_config WHERE key=?", (key,)).fetchone()
            return row[0] if row else None

    def set_config(self, key: str, value: str):
        with self.lock, transaction(self.db):
            self.db.execute("INSERT INTO service_config VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
