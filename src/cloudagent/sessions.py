"""Persistent conversations distinct from individual recoverable executions."""
from __future__ import annotations

import json
from copy import deepcopy

from .common import DomainError, canonical, digest, now, transaction


class ConversationStore:
    def __init__(self, db, lock):
        self.db, self.lock = db, lock
        db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions(
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_digest TEXT NOT NULL,
                document TEXT NOT NULL, updated_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS sessions_owner ON sessions(owner, updated_at);
            CREATE TABLE IF NOT EXISTS session_messages(
                session_id TEXT NOT NULL REFERENCES sessions(id), sequence INTEGER NOT NULL,
                document TEXT NOT NULL, PRIMARY KEY(session_id,sequence));
            CREATE TABLE IF NOT EXISTS session_turns(
                session_id TEXT NOT NULL REFERENCES sessions(id), sequence INTEGER NOT NULL,
                run_id TEXT NOT NULL UNIQUE, document TEXT NOT NULL,
                PRIMARY KEY(session_id,sequence));
        """)

    def existing(self, owner, request):
        with self.lock:
            row = self.db.execute("SELECT * FROM sessions WHERE id=?", (request["session_id"],)).fetchone()
            if row:
                if row["owner"] != owner:
                    raise DomainError("NOT_FOUND", "Session does not exist in this scope", 404)
                if row["request_digest"] != digest(request):
                    raise DomainError("IDEMPOTENCY_CONFLICT", "Session ID reused for a different request")
                return json.loads(row["document"])
        return None

    def create(self, owner, request, release):
        with self.lock, transaction(self.db):
            if existing := self.existing(owner, request):
                return existing, False
            doc = {"session_id": request["session_id"], "owner": owner, "title": request["title"],
                   "device_id": request["device_id"], "generation": request["generation"],
                   "release_id": release["id"], "release_name": release["name"], "release_selector": request["release"],
                   "tool_schema": release["tool_schema"], "product_schema": release["product_schema"],
                   "transcript_schema": 1, "message_count": 0,
                   "version": 0, "active_run_id": None, "last_run_id": None,
                   "created_at": now(), "updated_at": now()}
            self.db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (
                doc["session_id"], owner, digest(request), canonical(doc), doc["updated_at"]))
            return doc, True

    def load(self, session_id, owner, *, include_messages=False):
        with self.lock:
            row = self.db.execute("SELECT document FROM sessions WHERE id=? AND owner=?", (session_id, owner)).fetchone()
            if not row:
                raise DomainError("NOT_FOUND", "Session does not exist in this scope", 404)
            doc = json.loads(row[0])
            if include_messages:
                doc["messages"] = [json.loads(r[0]) for r in self.db.execute(
                    "SELECT document FROM session_messages WHERE session_id=? ORDER BY sequence", (session_id,))]
            return doc

    def list(self, owner, device_id=None):
        with self.lock:
            condition = "owner=?" + (" AND json_extract(document,'$.device_id')=?" if device_id else "")
            values = (owner, device_id) if device_id else (owner,)
            rows = self.db.execute("SELECT document FROM sessions WHERE " + condition +
                " ORDER BY updated_at DESC LIMIT 100", values)
            return [json.loads(row[0]) for row in rows]

    def turns(self, session_id, owner, limit=100):
        with self.lock:
            self.load(session_id, owner)
            rows = self.db.execute(
                "SELECT document FROM session_turns WHERE session_id=? ORDER BY sequence DESC LIMIT ?", (session_id, limit))
            return [json.loads(row[0]) for row in rows][::-1]

    def messages(self, session_id, owner, after=0, limit=200):
        with self.lock:
            self.load(session_id, owner)
            rows = self.db.execute("SELECT sequence,document FROM session_messages "
                "WHERE session_id=? AND sequence>? ORDER BY sequence LIMIT ?", (session_id, after, limit)).fetchall()
            return {"messages": [{"sequence": row[0], "message": json.loads(row[1])} for row in rows],
                    "cursor": rows[-1][0] if rows else after}

    def write(self, session):
        session["updated_at"] = now()
        self.db.execute("UPDATE sessions SET document=?,updated_at=? WHERE id=?", (
            canonical(session), session["updated_at"], session["session_id"]))

    def admit(self, doc):
        """Called inside RunStore.create's transaction, so admission is atomic."""
        if not (session_id := doc.get("session_id")):
            return
        session = self.load(session_id, doc["owner"])
        if session["active_run_id"]:
            raise DomainError("SESSION_BUSY", "This conversation already has an active run")
        if session["version"] != doc["session_version"]:
            raise DomainError("SESSION_CHANGED", "Conversation changed before this turn was admitted")
        target = doc["target"]
        if (session["device_id"] != target.get("device_id") or session["generation"] != target.get("generation")):
            raise DomainError("SESSION_TARGET_CHANGED", "Conversation belongs to another project instance")
        if (session["tool_schema"] != doc["release"]["tool_schema"] or
                session["product_schema"] != doc["release"]["product_schema"] or session["transcript_schema"] != 1):
            raise DomainError("SESSION_SCHEMA_INCOMPATIBLE", "Conversation needs an explicit schema migration")
        session.update(active_run_id=doc["id"], release_id=doc["release"]["id"], release_name=doc["release"]["name"])
        self.write(session)

    def finish(self, doc):
        """Commit conversation history and run sealing in the SAME transaction."""
        if not (session_id := doc.get("session_id")):
            return
        session = self.load(session_id, doc["owner"])
        if session["active_run_id"] != doc["id"] or session["version"] != doc["session_version"]:
            raise DomainError("SESSION_STATE_CONFLICT", "Sealing run no longer owns its conversation turn")
        transcript = normalize_turn(doc["id"], doc.get("session_turn_messages", []))
        if not transcript:
            transcript = [{"role": "user", "content": doc["request"]["prompt"]}]
        snapshot = (doc["receipt"].get("result") or {}).get("snapshot", {})
        facts = {"run_id": doc["id"], "termination": doc["receipt"]["termination"],
                 "revision": snapshot.get("revision"),
                 "views": [v["view_id"] for v in snapshot.get("views", [])],
                 "reports": [r["artifact_id"] for r in snapshot.get("reports", [])]}
        transcript.append({"role": "assistant", "content": "【执行系统记录】" + canonical(facts) +
                           "。这是历史执行事实；新一轮操作需要新的本地授权并重新核对当前项目版本。"})
        for message in transcript:
            session["message_count"] += 1
            self.db.execute("INSERT INTO session_messages VALUES (?,?,?)", (
                session_id, session["message_count"], canonical(message)))
        session["version"] += 1
        session["active_run_id"] = None
        session["last_run_id"] = doc["id"]
        self.db.execute("INSERT INTO session_turns VALUES (?,?,?,?)", (
            session_id, session["version"], doc["id"], canonical({"run_id": doc["id"],
                "prompt": doc["request"]["prompt"], "answer": doc.get("answer", ""),
                "termination": facts["termination"], "facts": facts})))
        self.write(session)


def normalize_turn(run_id, messages):
    """Namespace tool IDs and close unobserved calls explicitly, never as success."""
    result, pending = [], {}
    counter = 0

    def close_pending():
        for call_ids in pending.values():
            for new_id in call_ids:
                result.append({"role": "tool", "tool_call_id": new_id,
                    "content": canonical({"ok": False, "error": {"code": "RESULT_UNOBSERVED",
                        "message": "Run ended without accepting this tool result; consult final execution facts."}})})
        pending.clear()

    for original in messages:
        message = deepcopy(original)
        if message["role"] == "tool":
            original_id = message["tool_call_id"]
            if original_id not in pending:
                raise DomainError("SESSION_TRANSCRIPT_INVALID", "Tool result has no pending call")
            message["tool_call_id"] = pending[original_id].pop(0)
            if not pending[original_id]:
                del pending[original_id]
        else:
            close_pending()
            for call in message.get("tool_calls", []):
                counter += 1
                new_id = f"r_{run_id}_{counter}"
                pending.setdefault(call["id"], []).append(new_id)
                call["id"] = new_id
        result.append(message)
    close_pending()
    return result
