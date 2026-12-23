"""Trusted local kernel. Transactions own business effects AND their receipts.

No agent, model provider, HTTP client, or cloud database is imported here.
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from .common import DomainError, atomic_json, canonical, connect, digest, now, transaction
from .contracts import DEFAULT_ORDERS, Command, Commit, Export, Order, Prepare, Query, ReviewExport
from .evidence import INFRA_ERRORS


class Product:
    storage_version = 3
    supported_versions = (0, 1, 2, 3)

    def __init__(self, directory: Path, orders: list[Order] | None = None, *, create: bool = True):
        self.directory = directory
        self.lock = threading.RLock()
        try:
            self.db = connect(directory / "project.sqlite", create=create)
        except sqlite3.Error as e:
            raise DomainError("ENVIRONMENT_LOST", "Existing project storage is unavailable; never reinitialize it") from e
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in self.supported_versions or (not create and version == 0):
            self.db.close()
            raise RuntimeError("Unsupported product schema; explicit migration required")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS orders(
                order_id TEXT PRIMARY KEY, region TEXT, amount_cents INTEGER,
                refund_cents INTEGER, status TEXT);
            CREATE TABLE IF NOT EXISTS grants(
                id TEXT PRIMARY KEY, run_id TEXT NOT NULL, allow_write INTEGER NOT NULL,
                expires REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS plans(id TEXT PRIMARY KEY, run_id TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS views(id TEXT PRIMARY KEY, run_id TEXT, body TEXT);
            CREATE TABLE IF NOT EXISTS operations(
                id TEXT PRIMARY KEY, run_id TEXT, payload_hash TEXT, result TEXT);
            CREATE TABLE IF NOT EXISTS finalizations(
                run_id TEXT PRIMARY KEY, mode TEXT, body TEXT, body_digest TEXT);
        """)
        self.db.execute(f"PRAGMA user_version={self.storage_version}")
        if "session_id" not in {r[1] for r in self.db.execute("PRAGMA table_info(grants)")}:
            self.db.execute("ALTER TABLE grants ADD COLUMN session_id TEXT")
        with self.lock, transaction(self.db):
            if not self.db.execute("SELECT 1 FROM meta WHERE key='generation'").fetchone():
                if not create:
                    raise DomainError("ENVIRONMENT_LOST", "Project identity is missing")
                data = [o.model_dump() for o in (orders if orders is not None else DEFAULT_ORDERS)]
                self.db.executemany("INSERT INTO meta VALUES (?,?)", [
                    ("generation", uuid4().hex), ("revision", "0"), ("frozen", "0"),
                    ("input_digest", digest(data)),
                ])
                self.db.executemany("INSERT INTO orders VALUES (:order_id,:region,:amount_cents,:refund_cents,:status)", data)

    def _meta(self, key: str) -> str:
        return self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()[0]

    @property
    def generation(self) -> str:
        with self.lock:
            return self._meta("generation")

    def verify_identity(self, generation: str, input_digest: str | None = None):
        with self.lock:
            if generation != self._meta("generation"):
                raise DomainError("STALE_GENERATION", "Recovered environment differs from the assigned instance")
            data = [dict(r) for r in self.db.execute("SELECT * FROM orders ORDER BY rowid")]
            if digest(data) != self._meta("input_digest") or (input_digest and input_digest != digest(data)):
                raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Recovered input does not match the pinned dataset")

    def grant(self, run_id: str, allow_write: bool, ttl: float = 3600, *, session_id: str | None = None) -> str:
        grant_id = secrets.token_urlsafe(24)
        with self.lock, transaction(self.db):
            if self._meta("frozen") == "1" or self.db.execute(
                    "SELECT 1 FROM finalizations WHERE run_id=?", (run_id,)).fetchone():
                raise DomainError("ENV_FROZEN", "Cannot grant access to a finalized run/environment")
            self._begin_run(run_id)
            self.db.execute("INSERT INTO grants(id,run_id,allow_write,expires,session_id) VALUES (?,?,?,?,?)",
                            (grant_id, run_id, int(allow_write), now() + ttl, session_id))
        return grant_id

    def _begin_run(self, run_id: str):
        """Product-specific baseline capture, inside the grant transaction."""

    def revoke(self, run_id: str):
        with self.lock, transaction(self.db):
            self.db.execute("UPDATE grants SET revoked=1 WHERE run_id=?", (run_id,))

    def _authorize(self, command: Command):
        if command.generation != self._meta("generation"):
            raise DomainError("STALE_GENERATION", "The command targets an obsolete environment")
        grant = self.db.execute("SELECT * FROM grants WHERE id=?", (command.grant_id,)).fetchone()
        if not grant or grant["run_id"] != command.run_id or grant["revoked"] or grant["expires"] < now():
            raise DomainError("PERMISSION_DENIED", "Local run grant is absent, expired or revoked", 403)
        if command.capability in {"change.prepare", "change.commit", "report.export", "report.review"} and not grant["allow_write"]:
            raise DomainError("PERMISSION_DENIED", "This run has no local write grant", 403)

    def _revision(self, expected: int):
        if expected != int(self._meta("revision")):
            raise DomainError("REVISION_CONFLICT", "Project changed; inspect it and prepare a new plan")

    def _aggregate(self, query: Query) -> list[dict]:
        # Both SQL fragments come exclusively from validated enums, never from arbitrary SQL.
        expression = {
            "net_revenue": "SUM(CASE WHEN status='paid' THEN amount_cents-refund_cents ELSE 0 END)",
            "gross_revenue": "SUM(CASE WHEN status='paid' THEN amount_cents ELSE 0 END)",
            "order_count": "COUNT(*)",
        }[query.metric]
        rows = self.db.execute(
            f"SELECT {query.group_by} AS dimension, {expression} AS value FROM orders "
            f"GROUP BY {query.group_by} ORDER BY {query.group_by}"
        )
        return [dict(r) for r in rows]

    def _review_facts(self):
        rows=self.db.execute("SELECT region, SUM(status='paid') paid_count, SUM(status='cancelled') cancelled_count, "
            "SUM(CASE WHEN status='paid' THEN amount_cents ELSE 0 END) gross_cents, "
            "SUM(CASE WHEN status='paid' THEN refund_cents ELSE 0 END) refund_cents "
            "FROM orders GROUP BY region ORDER BY region")
        facts=[]
        for row in rows:
            f=dict(row)
            f["net_cents"]=f["gross_cents"]-f["refund_cents"]
            f["refund_bps"]=f["refund_cents"]*10000/f["gross_cents"] if f["gross_cents"] else None
            n=f["paid_count"]+f["cancelled_count"]
            f["cancel_bps"]=f["cancelled_count"]*10000/n if n else None
            facts.append(f)
        return facts

    def execute(self, command: Command, *, crash_before_receipt: bool = False) -> dict:
        """A retry has the same ID and exact payload, including its original deadline.

        crash_before_receipt is a test injection point, not a remotely exposed capability.
        Returning an error is an observation. Process crashes roll back SQLite changes.
        """
        with self.lock:
            try:
                with transaction(self.db):
                    self._authorize(command)
                    known = self.db.execute("SELECT * FROM operations WHERE id=?", (command.operation_id,)).fetchone()
                    if known:
                        if known["payload_hash"] != command.payload_hash():
                            raise DomainError("IDEMPOTENCY_CONFLICT", "Operation ID reused with different payload")
                        return json.loads(known["result"])
                    if self._meta("frozen") == "1":
                        raise DomainError("ENV_FROZEN", "No new operations after freeze")
                    if command.expires_at < now():
                        raise DomainError("COMMAND_EXPIRED", "Unexecuted command expired")
                    self.db.execute("SAVEPOINT effect")
                    try:
                        result = self._dispatch(command)
                    except (DomainError, ValidationError) as e:
                        if isinstance(e, DomainError) and e.code in INFRA_ERRORS:
                            # Infrastructure uncertainty is not a policy result.
                            # In particular, external effects cannot roll back
                            # with this transaction; preserve their pending intent.
                            raise
                        self.db.execute("ROLLBACK TO effect")
                        result = e.as_dict() if isinstance(e, DomainError) else {
                            "ok": False, "error": {"code": "INVALID_ARGUMENTS", "message": str(e)}}
                    finally:
                        self.db.execute("RELEASE effect")
                    if crash_before_receipt:
                        raise RuntimeError("Injected crash between effect and receipt")
                    result = {**result, "operation_receipt": {
                        "operation_id": command.operation_id, "payload_hash": command.payload_hash(),
                        "result_digest": digest(result)}}
                    self.db.execute("INSERT INTO operations VALUES (?,?,?,?)", (
                        command.operation_id, command.run_id, command.payload_hash(), canonical(result)))
                    return result
            except DomainError as e:
                return e.as_dict()
            except ValidationError as e:
                return {"ok": False, "error": {"code": "INVALID_ARGUMENTS", "message": str(e)}}

    def _owned_row(self, table, object_id, command):
        # Table is a fixed internal constant. A current run grant can reuse an
        # earlier object only when both grants were bound to the same local
        # conversation; the model cannot assign conversation membership.
        if table not in {"plans", "views"}:
            raise ValueError("Unsupported object table")
        return self.db.execute(f"SELECT object.* FROM {table} object WHERE object.id=? AND "
            "(object.run_id=? OR EXISTS(SELECT 1 FROM grants prior JOIN grants current "
            "ON prior.session_id=current.session_id WHERE prior.run_id=object.run_id "
            "AND current.id=? AND current.run_id=? AND current.session_id IS NOT NULL))",
            (object_id, command.run_id, command.grant_id, command.run_id)).fetchone()

    def _dispatch(self, c: Command) -> dict:
        revision = int(self._meta("revision"))
        if c.capability == "data.review":
            if c.args:
                raise DomainError("INVALID_ARGUMENTS", "data.review takes no arguments")
            facts=self._review_facts()
            return {"ok":True,"revision":revision,"schema":"review-facts/1","facts":facts,
                    "facts_digest":digest(facts)}
        if c.capability == "report.review":
            args=ReviewExport.model_validate(c.args)
            self._revision(args.expected_revision)
            row=self._owned_row("views",args.view_id,c)
            if not row:
                raise DomainError("VIEW_NOT_FOUND","Save an authorized view first")
            facts=self._review_facts()
            if args.facts_digest != digest(facts):
                raise DomainError("FACTS_CHANGED","Review facts differ from the supplied digest")
            observed=False
            for op in self.db.execute("SELECT result FROM operations WHERE run_id=?",(c.run_id,)):
                result=json.loads(op[0])
                if (result.get("ok") and result.get("schema")=="review-facts/1"
                        and result.get("revision")==revision and result.get("facts_digest")==args.facts_digest):
                    observed=True
            if not observed:
                raise DomainError("EVIDENCE_REQUIRED","Read current review facts before export")
            entries={e.region:e.action for e in args.entries}
            if len(entries)!=len(args.entries) or set(entries)!={f["region"] for f in facts}:
                raise DomainError("REVIEW_COVERAGE","Every observed region must appear exactly once")
            report={"schema":"report/3","operation_id":c.operation_id,"run_id":c.run_id,
                "view":json.loads(row["body"]),"facts_digest":args.facts_digest,
                "policy_manifest_digest":args.policy_manifest_digest,
                "review_queue":[{"facts":f,"action":entries[f["region"]]} for f in facts]}
            path=self.directory/"reports"/(c.operation_id+".json")
            if path.exists() and json.loads(path.read_text())!=report:
                raise DomainError("EXPORT_CONFLICT","Existing artifact differs from operation")
            if not path.exists():
                atomic_json(path,report)
            return {"ok":True,"artifact_id":c.operation_id,"digest":digest(report),"revision":revision}
        if c.capability == "project.describe":
            if c.args:
                raise DomainError("INVALID_ARGUMENTS", "project.describe takes no arguments")
            return {"ok": True, "generation": self._meta("generation"), "revision": revision,
                    "fields": ["region", "amount_cents", "refund_cents", "status"],
                    "row_count": self.db.execute("SELECT COUNT(*) FROM orders").fetchone()[0],
                    "input_digest": self._meta("input_digest")}
        if c.capability == "data.aggregate":
            q = Query.model_validate(c.args)
            paid = self.db.execute("SELECT COALESCE(SUM(amount_cents),0), COALESCE(SUM(refund_cents),0) "
                                   "FROM orders WHERE status='paid'").fetchone()
            return {"ok": True, "revision": revision, "query": q.model_dump(), "rows": self._aggregate(q),
                    "signals": {"schema": "refund-signal/1", "refund_anomaly": bool(
                        paid[0] > 0 and paid[1] * 10 >= paid[0])}}
        if c.capability == "change.prepare":
            args = Prepare.model_validate(c.args)
            self._revision(args.expected_revision)
            plan = {"title": args.title, "query": args.query.model_dump(),
                    "rows": self._aggregate(args.query), "base_revision": revision}
            plan_id = "plan_" + digest(c.operation_id)
            # The local write grant explicitly permits views/reports for this run.
            # Approval cannot be supplied as a natural-language claim by the model.
            self.db.execute("INSERT INTO plans VALUES (?,?,?)", (plan_id, c.run_id, canonical(plan)))
            return {"ok": True, "plan_id": plan_id, "plan_hash": digest(plan), "preview": plan}
        if c.capability == "change.commit":
            args = Commit.model_validate(c.args)
            row = self._owned_row("plans", args.plan_id, c)
            if not row:
                raise DomainError("PLAN_NOT_FOUND", "Prepare a plan in this authorized conversation first")
            plan = json.loads(row["body"])
            self._revision(args.expected_revision)
            self._revision(plan["base_revision"])
            view_id = "view_" + digest(c.operation_id)
            view = {**plan, "view_id": view_id, "revision": revision + 1}
            self.db.execute("INSERT INTO views VALUES (?,?,?)", (view_id, c.run_id, canonical(view)))
            self.db.execute("UPDATE meta SET value=? WHERE key='revision'", (str(revision + 1),))
            return {"ok": True, "view_id": view_id, "revision": revision + 1, "view_digest": digest(view)}
        if c.capability == "report.export":
            args = Export.model_validate(c.args)
            self._revision(args.expected_revision)
            row = self._owned_row("views", args.view_id, c)
            if not row:
                raise DomainError("VIEW_NOT_FOUND", "A view from this authorized conversation is required")
            report = {"schema": "report/1", "operation_id": c.operation_id,
                      "run_id": c.run_id, "view": json.loads(row["body"])}
            if args.sections is not None:
                # Data is rendered locally, but an appendix requires a real prior
                # query in this run. The renderer knows no user preference/oracle.
                status_rows = None
                for operation in self.db.execute("SELECT result FROM operations WHERE run_id=?", (c.run_id,)):
                    observation = json.loads(operation[0])
                    if (observation.get("ok") and observation.get("revision") == revision
                            and observation.get("query") == {"group_by": "status", "metric": "order_count"}):
                        status_rows = observation["rows"]
                if "status_breakdown" in args.sections and status_rows is None:
                    raise DomainError("EVIDENCE_REQUIRED", "Query status/order_count at current revision first")
                paid = self.db.execute("SELECT COALESCE(SUM(amount_cents),0), COALESCE(SUM(refund_cents),0) "
                                       "FROM orders WHERE status='paid'").fetchone()
                content = {"regional_summary": report["view"]["rows"],
                           "exceptions": {"refund_anomaly": bool(paid[0] > 0 and paid[1] * 10 >= paid[0])},
                           "status_breakdown": status_rows}
                report.update(schema="report/2", sections=[{"kind": k, "data": content[k]} for k in args.sections])
            path = self.directory / "reports" / (c.operation_id + ".json")
            if path.exists():
                if json.loads(path.read_text()) != report:
                    raise DomainError("EXPORT_CONFLICT", "Existing artifact does not match this operation")
            else:
                atomic_json(path, report)
            # File publication and the SQLite receipt are NOT one transaction.
            # An orphan can be reconciled by identity/content on an unchanged revision.
            return {"ok": True, "artifact_id": c.operation_id, "digest": digest(report), "revision": revision}
        if c.capability == "system.snapshot":
            return {"ok": True, "snapshot": self._snapshot(c.run_id)}
        raise DomainError("UNKNOWN_TOOL", "Capability is not implemented", 400)

    def _snapshot(self, run_id: str | None) -> dict:
        where, values = (" WHERE run_id=?", (run_id,)) if run_id else ("", ())
        views = [json.loads(r[0]) for r in self.db.execute("SELECT body FROM views" + where + " ORDER BY id", values)]
        ops = [dict(r) for r in self.db.execute(
            "SELECT id,payload_hash,result FROM operations" + where + " ORDER BY id", values)]
        reports = []
        for row in ops:
            result = json.loads(row["result"])
            if result.get("artifact_id"):
                p = self.directory / "reports" / (result["artifact_id"] + ".json")
                report = json.loads(p.read_text())
                if digest(report) != result["digest"]:
                    raise DomainError("ARTIFACT_CORRUPT", "Export content differs from its receipt")
                reports.append({"artifact_id": result["artifact_id"], "digest": result["digest"], "content": report})
        return {"schema": "product-snapshot/2", "run_id": run_id, "generation": self._meta("generation"),
                "revision": int(self._meta("revision")), "input_digest": self._meta("input_digest"),
                "views": views, "reports": reports,
                "operations": [{"id": r["id"], "payload_hash": r["payload_hash"],
                                "result_digest": digest({k: v for k, v in json.loads(r["result"]).items()
                                                         if k != "operation_receipt"})} for r in ops]}

    def _finalized(self, run_id: str, mode: str) -> dict | None:
        row = self.db.execute("SELECT * FROM finalizations WHERE run_id=?", (run_id,)).fetchone()
        if row:
            result = json.loads(row["body"])
            if row["mode"] != mode or digest(result) != row["body_digest"]:
                raise DomainError("FINAL_RECEIPT_CORRUPT", "Finalization identity or content differs")
            return result
        return None

    def _save_final(self, run_id: str, mode: str, result: dict) -> dict:
        self.db.execute("INSERT INTO finalizations VALUES (?,?,?,?)", (run_id, mode, canonical(result), digest(result)))
        return result

    def freeze(self, run_id: str, *, grant_id: str | None = None, generation: str | None = None) -> dict:
        # Same lock + SQLite write transaction as execute: all admitted effects drain
        # before this boundary. This kernel launches no background writes.
        with self.lock, transaction(self.db):
            if grant_id is not None:
                grant = self.db.execute("SELECT 1 FROM grants WHERE id=? AND run_id=?", (grant_id, run_id)).fetchone()
                if not grant or generation != self._meta("generation"):
                    raise DomainError("CONTROL_SCOPE_MISMATCH", "Cannot freeze an unrelated environment")
            if saved := self._finalized(run_id, "freeze"):
                return saved
            self.verify_identity(self._meta("generation"))
            self.db.execute("UPDATE meta SET value='1' WHERE key='frozen'")
            snapshot = self._snapshot(run_id)
            return self._save_final(run_id, "freeze", {"snapshot": snapshot, "digest": digest(snapshot), "frozen": True})

    def finish_local(self, run_id: str, grant_id: str, generation: str) -> dict:
        """Authenticated control plane closes a grant and reads its final evidence.

        This is not an LLM tool. Local revocation can precede this reconciliation;
        the original bound identity is still required. Other runs stay writable.
        """
        with self.lock, transaction(self.db):
            grant = self.db.execute("SELECT * FROM grants WHERE id=? AND run_id=?", (grant_id, run_id)).fetchone()
            if generation != self._meta("generation") or not grant:
                raise DomainError("CONTROL_SCOPE_MISMATCH", "Cannot close an unrelated run")
            if saved := self._finalized(run_id, "local"):
                return saved
            self.verify_identity(generation)
            self.db.execute("UPDATE grants SET revoked=1 WHERE run_id=?", (run_id,))
            snapshot = self._snapshot(run_id)
            return self._save_final(run_id, "local", {"snapshot": snapshot, "digest": digest(snapshot), "grant_closed": True})

    def inspect(self) -> dict:
        """Local UI only: raw rows never enter the device protocol or cloud run."""
        with self.lock:
            return {**self._snapshot(None), "orders": [dict(r) for r in self.db.execute("SELECT * FROM orders")],
                    "frozen": self._meta("frozen") == "1"}

    def close(self):
        with self.lock:
            self.db.close()
