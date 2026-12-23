"""Read-only continuation lineage. Completed samples are never resampled.

Only explicit provider billing rejection can be reissued in a new linked attempt
once the operator restores service. Timeouts/pending calls need reconciliation.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .common import digest


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def parent_receipts(parent, archive_manifest, batch_ids):
    if parent is None:
        return None, {}, []
    parent = parent.resolve()
    link = {
        "directory": str(parent),
        "plan_sha256": sha256(parent / "plan.json"),
        "calls_sha256": sha256(parent / "model-calls.sqlite"),
    }
    receipts = {}
    all_calls = []
    seen = set()
    current = link
    while current:
        directory = Path(current["directory"]).resolve()
        if directory in seen:
            raise ValueError("Cyclic continuation lineage")
        seen.add(directory)
        if (
            sha256(directory / "plan.json") != current["plan_sha256"]
            or sha256(directory / "model-calls.sqlite") != current["calls_sha256"]
        ):
            raise ValueError("Parent evidence changed")
        plan = json.loads((directory / "plan.json").read_text())
        if plan["archive_manifest"] != archive_manifest or plan["batch_ids"] != batch_ids:
            raise ValueError("Different parent scope or batch plan")
        db = sqlite3.connect(f"file:{directory / 'model-calls.sqlite'}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in db.execute("SELECT * FROM calls")]
        finally:
            db.close()
        for row in rows:
            if row["phase"] not in {"extract/" + bid for bid in batch_ids}:
                raise ValueError("Unexpected parent call")
            previous = receipts.get(row["phase"])
            if previous and previous["state"] == "complete" and row["state"] == "complete":
                raise ValueError("Repeated completed extraction in lineage")
            if not previous or row["state"] == "complete":
                receipts[row["phase"]] = row
        all_calls.extend(rows)
        current = plan.get("parent")
    return link, receipts, all_calls


def inherited_costs(calls):
    return {
        "calls": len(calls),
        "usd_low": sum(c["cost_low"] or 0 for c in calls),
        "usd_high": sum(c["cost_high"] or 0 for c in calls),
        "uncertain_calls": sum(c["state"] != "complete" for c in calls),
        "uncertain_reservation_usd": sum(c["reserved"] for c in calls if c["state"] != "complete"),
        "seconds": sum(c["elapsed"] or 0 for c in calls),
    }


def resumable_response(row, wire):
    if row is None:
        return None
    if digest(json.loads(row["request"])) != digest(wire):
        raise ValueError("Continuation changed model input")
    if row["state"] == "complete":
        return json.loads(row["response"])
    if row["error"] == "HTTPStatusError:402":
        return None
    raise ValueError("Ambiguous provider outcome; reconcile rather than resample")
