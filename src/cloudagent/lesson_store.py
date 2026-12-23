"""Shared publication journal for ordinary and governed procedural memories.

The operator assigns scope, event order and source visibility. Model-generated
proposals contain text and references, never credentials or authority. This
module does not implement a generator, judge or business oracle.
"""
from __future__ import annotations

import json
import threading
from typing import Literal

from pydantic import Field, TypeAdapter, model_validator

from .common import DomainError, canonical, connect, digest, transaction
from .contracts import Contract, Identifier
from .experience import Scope


class Reference(Contract):
    source_id: str = Field(min_length=1, max_length=200)
    public_archive: bool = False
    source_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    quote: str = Field(min_length=1, max_length=4000)


class LessonProposal(Contract):
    action: Literal["upsert", "revoke", "ignore"]
    duration: Literal["persistent", "once"]
    # Engineering bound, not a correctness criterion. Context admission still
    # meters the actual tokenizer count of the complete request separately.
    text: str = Field(default="", max_length=32000)
    references: list[Reference] = Field(min_length=1, max_length=64)


class FeedbackControl(Contract):
    """Trusted user control envelope, not a permission inferred by a model."""
    action: Literal["once", "revoke"]
    target_case: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def explicit_target(self):
        if (self.action == "once") != (self.target_case is not None):
            raise ValueError("Only a one-off control binds an explicit target case")
        return self


PUBLIC = "public-archive"


class LessonStore:
    def __init__(self, path):
        self.db = connect(path)
        self.lock = threading.RLock()
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 5) or (version == 0 and self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()):
            self.db.close()
            raise ValueError("Lesson journal requires its own schema; no implicit migration")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sources(scope TEXT,id TEXT,sequence INTEGER,body TEXT,hash TEXT,
                PRIMARY KEY(scope,id));
            CREATE TABLE IF NOT EXISTS events(scope TEXT,id TEXT,sequence INTEGER,body TEXT,hash TEXT,
                PRIMARY KEY(scope,id),UNIQUE(scope,sequence));
            CREATE TABLE IF NOT EXISTS versions(scope TEXT,version INTEGER,body TEXT,hash TEXT,
                PRIMARY KEY(scope,version));
            CREATE TABLE IF NOT EXISTS decisions(scope TEXT,event_id TEXT,topic TEXT,sequence INTEGER,identity TEXT,body TEXT,hash TEXT,
                PRIMARY KEY(scope,event_id));
            CREATE TABLE IF NOT EXISTS overrides(scope TEXT,run_id TEXT,topic TEXT,body TEXT,hash TEXT,
                PRIMARY KEY(scope,run_id,topic));
            CREATE TABLE IF NOT EXISTS validations(hash TEXT PRIMARY KEY,body TEXT);
            PRAGMA user_version=5;
        """)

    def register_archive_source(self, source_id, text, *, archive_manifest, source_hash):
        """Trusted ingestion only. Public archive text has no feedback-clock authority."""
        if not isinstance(text, str) or not isinstance(source_id, str) or not source_id or digest(text) != source_hash:
            raise DomainError("SOURCE_MISMATCH", "Archive body differs from the observed source hash")
        body = {"id": source_id, "kind": "archive", "text": text, "archive_manifest": archive_manifest}
        with self.lock, transaction(self.db):
            old = self.db.execute("SELECT * FROM sources WHERE scope=? AND id=?", (PUBLIC, source_id)).fetchone()
            if old:
                if old["body"] != canonical(body) or old["hash"] != source_hash:
                    raise DomainError("SOURCE_CONFLICT", "A source identity cannot silently change")
                return
            self.db.execute("INSERT INTO sources VALUES (?,?,NULL,?,?)", (PUBLIC, source_id, canonical(body), source_hash))

    def append_event(self, scope: Scope, event_id: str, topic: str, text: str, *,
                     kind: Literal["observation", "feedback"], artifact_digest: str | None = None,
                     control: FeedbackControl | dict | None = None):
        """Assign a local ingestion sequence, not a historical calendar timestamp."""
        if (kind not in {"observation", "feedback"} or not isinstance(text, str) or not text or len(text) > 64000
                or not isinstance(event_id, str) or not 0 < len(event_id) <= 200):
            raise ValueError("Invalid event kind or text")
        topic = TypeAdapter(Identifier).validate_python(topic)
        key = canonical(scope.model_dump())
        body = {"id": event_id, "scope": scope.model_dump(), "topic": topic, "kind": kind,
                "text": text, "artifact_digest": artifact_digest}
        if control is not None:
            body["control"] = FeedbackControl.model_validate(control).model_dump(mode="json")
        with self.lock, transaction(self.db):
            old = self.db.execute("SELECT * FROM events WHERE scope=? AND id=?", (key, event_id)).fetchone()
            if old:
                stored = json.loads(old["body"])
                if digest(stored) != old["hash"]:
                    raise DomainError("EVENT_CORRUPT", "Event body differs from its hash")
                if {k: v for k, v in stored.items() if k != "sequence"} != body:
                    raise DomainError("EVENT_CONFLICT", "Event identity cannot change its content or topic")
                return stored
            sequence = self.db.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM events WHERE scope=?", (key,)).fetchone()[0]
            body["sequence"] = sequence
            self.db.execute("INSERT INTO events VALUES (?,?,?,?,?)", (key, event_id, sequence, canonical(body), digest(body)))
            self.db.execute("INSERT INTO sources VALUES (?,?,?,?,?)", (key, event_id, sequence, canonical(body), digest(text)))
            return body

    def snapshot(self, scope: Scope, *, run_id: str | None = None):
        key = canonical(scope.model_dump())
        with self.lock:
            row = self.db.execute("SELECT * FROM versions WHERE scope=? ORDER BY version DESC LIMIT 1", (key,)).fetchone()
            if row:
                head = json.loads(row["body"])
                if digest(head) != row["hash"]:
                    raise DomainError("LESSON_CORRUPT", "Published snapshot differs from its hash")
            else:
                head = {"schema": "lesson-manifest/1", "scope": scope.model_dump(), "version": 0,
                        "lessons": {}, "tombstones": {}}
            if run_id is not None:
                overrides = {}
                for r in self.db.execute("SELECT * FROM overrides WHERE scope=? AND run_id=? ORDER BY topic", (key, run_id)):
                    body = json.loads(r["body"])
                    if digest(body) != r["hash"]:
                        raise DomainError("LESSON_CORRUPT", "Temporary snapshot differs from its hash")
                    overrides[r["topic"]] = body
                head = {**head, "run_id": run_id, "overrides": overrides}
            return head

    def event_history(self, scope: Scope, through: int):
        """Freeze a complete scoped ingestion prefix, never the mutable latest view."""
        if type(through) is not int or through < 0:
            raise ValueError("A nonnegative explicit event cutoff is required")
        key = canonical(scope.model_dump())
        with self.lock:
            rows = self.db.execute("SELECT * FROM events WHERE scope=? AND sequence<=? ORDER BY sequence",
                                   (key, through)).fetchall()
            if len(rows) != through:
                raise DomainError("EVENT_PREFIX_UNAVAILABLE", "Requested event prefix is incomplete or in the future")
            events = []
            for index, row in enumerate(rows, 1):
                event = json.loads(row["body"])
                if (digest(event) != row["hash"] or event["sequence"] != index or row["sequence"] != index
                        or event["scope"] != scope.model_dump() or event["id"] != row["id"]):
                    raise DomainError("EVENT_CORRUPT", "Event prefix differs from its scope, order or content hash")
                events.append(event)
            return {"schema": "lesson-event-prefix/1", "scope": scope.model_dump(), "through": through, "events": events}

    def source(self, scope: Scope, source_id: str, *, through: int, public_archive=False):
        """Trusted learning input lookup; public archive sources have no event clock."""
        if type(through) is not int or through < 0:
            raise ValueError("A nonnegative explicit source cutoff is required")
        key = PUBLIC if public_archive else canonical(scope.model_dump())
        with self.lock:
            row = self.db.execute("SELECT * FROM sources WHERE scope=? AND id=?", (key, source_id)).fetchone()
            if row is None or (row["sequence"] is not None and row["sequence"] > through):
                raise DomainError("SOURCE_UNAVAILABLE", "Source is absent, foreign or later than the assigned cutoff")
            body = json.loads(row["body"])
            if digest(body["text"]) != row["hash"] or body["id"] != source_id:
                raise DomainError("SOURCE_MISMATCH", "Retained source does not match its identity/hash")
            return {"source_id": source_id, "source_hash": row["hash"], "text": body["text"], "public_archive": public_archive}

    def record_validation(self, *, event_hash, candidate_hash, parent_hash, disposition, evidence):
        """Called by the trusted verifier service, never accepted from an LLM tool.

        The journal binds evidence; it cannot certify that the verifier is right.
        Inconclusive infrastructure results cannot become policy rejections.
        """
        if disposition not in {"accept", "reject", "inconclusive"} or not evidence:
            raise ValueError("Validation needs an explicit disposition and evidence artifact")
        body = {"schema": "lesson-validation/1", "event_hash": event_hash, "candidate_hash": candidate_hash,
                "parent_hash": parent_hash, "disposition": disposition, "evidence": evidence}
        identity = digest(body)
        with self.lock, transaction(self.db):
            self.db.execute("INSERT OR IGNORE INTO validations VALUES (?,?)", (identity, canonical(body)))
        return identity

    def decision(self, scope: Scope, event_id: str):
        """Recover an immutable publication receipt, never substitute the latest head.

        The operator can rebuild an admitted reader from receipt.snapshot after
        restart. The original archive and reader build must still be available.
        """
        with self.lock:
            row = self.db.execute("SELECT body,hash FROM decisions WHERE scope=? AND event_id=?",
                                  (canonical(scope.model_dump()), event_id)).fetchone()
            if row is None:
                raise DomainError("DECISION_NOT_FOUND", "No finalized publication in this scope", 404)
            body = json.loads(row["body"])
            if digest(body) != row["hash"]:
                raise DomainError("LESSON_CORRUPT", "Publication receipt differs from its hash")
            return body

    def validation(self, identity: str):
        """Trusted deployment lookup. Do not expose full evidence to the model."""
        with self.lock:
            row = self.db.execute("SELECT body FROM validations WHERE hash=?", (identity,)).fetchone()
            if row is None:
                raise DomainError("VALIDATION_NOT_FOUND", "Published validation evidence is unavailable")
            body = json.loads(row["body"])
            if digest(body) != identity:
                raise DomainError("VALIDATION_CORRUPT", "Validation evidence differs from its content identity")
            return body

    def apply(self, scope: Scope, event_id: str, proposal: LessonProposal, *, expected_parent: str,
              governed: bool, validation_id: str | None = None, run_id: str | None = None, crash=False):
        key = canonical(scope.model_dump())
        # Revalidate objects as wire data too: model_copy/update can bypass
        # Pydantic checks, and trusted callers must not bypass source requirements.
        proposal = LessonProposal.model_validate(proposal.model_dump(mode="json")
                                                 if isinstance(proposal, LessonProposal) else proposal)
        if validation_id is not None and (not governed or proposal.action == "ignore"):
            raise DomainError("UNUSED_VALIDATION", "This publication cannot claim an unused validation receipt")
        candidate = proposal.model_dump(mode="json")
        identity = digest({"candidate": candidate, "parent": expected_parent, "governed": governed,
                           "validation": validation_id, "run_id": run_id})
        with self.lock, transaction(self.db):
            old = self.db.execute("SELECT * FROM decisions WHERE scope=? AND event_id=?", (key, event_id)).fetchone()
            if old:
                if old["identity"] != identity:
                    raise DomainError("PUBLICATION_CONFLICT", "A finalized event cannot acquire a different decision")
                result = json.loads(old["body"])
                if digest(result) != old["hash"]:
                    raise DomainError("LESSON_CORRUPT", "Publication receipt differs from its hash")
                return result
            row = self.db.execute("SELECT * FROM events WHERE scope=? AND id=?", (key, event_id)).fetchone()
            if row is None:
                raise DomainError("EVENT_NOT_FOUND", "No event in this scope")
            event = json.loads(row["body"])
            if digest(event) != row["hash"]:
                raise DomainError("EVENT_CORRUPT", "Event body differs from its hash")
            head = self.snapshot(scope)
            if digest(head) != expected_parent:
                raise DomainError("EXPERIENCE_CONFLICT", "Rebase and validate against the current parent")
            watermark = self.db.execute("SELECT MAX(sequence) FROM decisions WHERE scope=? AND topic=?",
                                        (key, event["topic"])).fetchone()[0]
            if watermark is not None and event["sequence"] <= watermark:
                raise DomainError("STALE_EVENT", "An older event cannot resurrect superseded or revoked experience")
            for reference in proposal.references:
                source = self.db.execute("SELECT * FROM sources WHERE scope=? AND id=?",
                    (PUBLIC if reference.public_archive else key, reference.source_id)).fetchone()
                if (source is None or source["hash"] != reference.source_hash
                        or (source["sequence"] is not None and source["sequence"] > event["sequence"])
                        or digest(json.loads(source["body"])["text"]) != source["hash"]
                        or reference.quote not in json.loads(source["body"])["text"]):
                    raise DomainError("INVALID_LESSON_SOURCE", "Reference is absent, foreign, future, or not an exact quote")
            if proposal.action == "upsert" and not proposal.text.strip():
                raise DomainError("EMPTY_LESSON", "An upsert requires content")
            if proposal.duration == "once" and not run_id:
                raise DomainError("TEMPORARY_SCOPE_REQUIRED", "One-off experience must bind to an explicit run")
            validation = None
            if governed and proposal.action != "ignore":
                record = self.db.execute("SELECT body FROM validations WHERE hash=?", (validation_id,)).fetchone()
                validation = json.loads(record[0]) if record else None
                if (validation is None or digest(validation) != validation_id
                        or validation["event_hash"] != row["hash"]
                        or validation["candidate_hash"] != digest(candidate)
                        or validation["parent_hash"] != expected_parent):
                    raise DomainError("VALIDATION_BINDING_MISMATCH", "Verifier evidence does not bind this publication")
                if validation["disposition"] == "inconclusive":
                    raise DomainError("VALIDATION_INCONCLUSIVE", "Retain the attempt and repair infrastructure; event remains unconsumed")
            accepted = validation is None or validation["disposition"] == "accept"
            if accepted and proposal.action != "ignore":
                lesson = {"text": proposal.text if proposal.action == "upsert" else "", "references": candidate["references"], "source_event": event_id,
                          "source_event_hash": row["hash"], "validation_id": validation_id,
                          "action": proposal.action, "admission": "governed" if governed else "ordinary"}
                if proposal.duration == "once":
                    self.db.execute("INSERT INTO overrides VALUES (?,?,?,?,?) ON CONFLICT(scope,run_id,topic) "
                        "DO UPDATE SET body=excluded.body,hash=excluded.hash",
                        (key, run_id, event["topic"], canonical(lesson), digest(lesson)))
                else:
                    if proposal.action == "revoke":
                        head["lessons"].pop(event["topic"], None)
                        head["tombstones"][event["topic"]] = lesson
                    else:
                        head["lessons"][event["topic"]] = lesson
                        head["tombstones"].pop(event["topic"], None)
                    head["version"] += 1
                    self.db.execute("INSERT INTO versions VALUES (?,?,?,?)",
                                    (key, head["version"], canonical(head), digest(head)))
            result = {"schema": "lesson-decision/1", "accepted": accepted, "event_hash": row["hash"],
                      "event_id": event_id, "topic": event["topic"], "sequence": event["sequence"], "proposal": candidate,
                      "candidate_hash": digest(candidate), "parent_hash": expected_parent,
                      "snapshot": self.snapshot(scope, run_id=run_id), "validation_id": validation_id,
                      "state": "published" if accepted and proposal.action != "ignore" else "retained"}
            self.db.execute("INSERT INTO decisions VALUES (?,?,?,?,?,?,?)",
                            (key, event_id, event["topic"], event["sequence"], identity, canonical(result), digest(result)))
            if crash:
                raise RuntimeError("Injected interruption before publication commit")
            return result

    def close(self):
        self.db.close()
