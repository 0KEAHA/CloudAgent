"""Pinned, read-only cloud knowledge. This port cannot write product records.

SQLite read transactions give a stable view for each deployment. Release IDs
bind the logical contents, not a mutable path or only a declared metadata ID.
"""
from __future__ import annotations

import hashlib
import json
import threading
from copy import deepcopy
from typing import Protocol

from .archive_tools import TOOLS, ArchiveTools
from .capsule_reader import MEMORY_TOOL, MemoryArchiveTools
from .common import DomainError, canonical, digest


class KnowledgeReader(Protocol):
    tools: list[dict]

    @property
    def manifest(self) -> dict: ...

    def call(self, name: str, args: dict, expected: dict) -> dict: ...
    def close(self): ...


def authorize_knowledge(release, owner, request):
    access = release.get("knowledge_provider", {}).get("snapshot", {}).get("access")
    if access is None:  # Explicitly public benchmark sources have no private scope.
        return
    if access["owner"] != owner or (access["run_id"] is not None and access["run_id"] != str(request["run_id"])):
        raise DomainError("KNOWLEDGE_ACCESS_DENIED", "Private experience is bound to another owner or run", 403)
    if request["target"]["kind"] == "sandbox":
        if (request.get("workflow_seed") or {}).get("project_id") != access["project"]:
            raise DomainError("KNOWLEDGE_ACCESS_DENIED", "Assigned project differs from experience scope", 403)
    elif not access["generation"] or request["target"]["generation"] != access["generation"]:
        raise DomainError("KNOWLEDGE_ACCESS_DENIED", "Local project generation is not bound to this experience", 403)


class FrozenKnowledgeReader:
    # Same useful capabilities in every arm: no intentionally unavailable tool.
    tools = [*TOOLS, {"type": "function", "function": {
        "name": "search_knowledge", "description": "Search the deployed knowledge index using focused keywords. "
        "Results identify whether they are original records or fallible summaries. "
        "The complete original archive is also available through search_history and read_state.",
        "parameters": deepcopy(MEMORY_TOOL["function"]["parameters"])}}]

    def __init__(self, archive, memory=None):
        self.archive, self.memory = archive, memory
        self.lock = threading.RLock()
        for source in (archive, memory):
            if source is not None and (not source.db.in_transaction
                                       or source.db.execute("PRAGMA query_only").fetchone()[0] != 1):
                raise ValueError("Hosted readers require a pinned read-only transaction")
        if memory is not None and memory.archive_manifest != archive.manifest:
            raise ValueError("Memory belongs to a different original history")
        logical = hashlib.sha256()
        count = 0
        for row in archive.db.execute("SELECT * FROM chunks ORDER BY id"):
            if digest(row["body"]) != row["hash"]:
                raise ValueError("Corrupt archive content")
            logical.update((canonical(dict(row)) + "\n").encode())
            count += 1
        # Verify the searchable content, rather than trusting an FTS side table's label.
        mismatch = archive.db.execute("SELECT 1 FROM search LEFT JOIN chunks ON chunks.id=search.id "
            "WHERE chunks.id IS NULL OR search.body!=chunks.body LIMIT 1").fetchone()
        search_counts = archive.db.execute("SELECT COUNT(*),COUNT(DISTINCT id) FROM search").fetchone()
        if mismatch or tuple(search_counts) != (count, count):
            raise ValueError("Search index content differs from original history")
        if memory is not None:
            expected = {(row["id"], note["id"]): canonical(note)
                        for row in memory.db.execute("SELECT id,body FROM batches")
                        for note in json.loads(row["body"])["notes"]}
            actual = {(r["batch"], r["id"]): r["body"] for r in memory.db.execute("SELECT * FROM notes")}
            if expected != actual:
                raise ValueError("Published memory differs from batch materialization")
            mismatch = memory.db.execute("SELECT 1 FROM search LEFT JOIN notes "
                "ON notes.batch=search.batch AND notes.id=search.id WHERE notes.id IS NULL "
                "OR search.body!=json_extract(notes.body,'$.statement') LIMIT 1").fetchone()
            repeated = memory.db.execute("SELECT 1 FROM search GROUP BY batch,id HAVING COUNT(*)!=1 LIMIT 1").fetchone()
            if mismatch or repeated or memory.db.execute("SELECT COUNT(*) FROM search").fetchone()[0] != len(actual):
                raise ValueError("Memory search index differs from published notes")
        raw = ArchiveTools(archive)
        self.backend = MemoryArchiveTools(raw, memory) if memory else raw
        self._manifest = {"schema": "frozen-knowledge/2", "archive_manifest": archive.manifest,
            "archive_content_sha256": logical.hexdigest(), "chunks": count,
            "memory_manifest": digest(memory.snapshot()) if memory else None,
            "available": ["history", "memory"] if memory else ["history"]}

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def call(self, name, args, expected):
        with self.lock:
            if expected != self.manifest:
                raise DomainError("KNOWLEDGE_SNAPSHOT_MISMATCH", "Pinned knowledge provider changed")
            if name not in {t["function"]["name"] for t in self.tools}:
                raise DomainError("UNKNOWN_KNOWLEDGE_TOOL", "Read-only capability is not registered")
            representation = "original"
            if name == "search_knowledge":
                if not isinstance(args, dict) or set(args) != {"query"} or not isinstance(args["query"], str):
                    return {"ok": False, "error": {"code": "INVALID_KNOWLEDGE_QUERY", "message": "Expected a query string."}}
                if self.memory is None:
                    result = self.backend.call("search_history", {**args, "match_all": False, "limit": 6})
                else:
                    result = self.backend.call("search_memory", args)
                    representation = "summary"
            else:
                result = self.backend.call(name, args)
            if "error" in result:
                return {"ok": False, "error": {"code": "INVALID_KNOWLEDGE_QUERY", "message": result["error"]}}
            return {"ok": True, "representation": representation, "knowledge_snapshot": digest(expected), **result}

    def close(self):
        with self.lock:
            self.archive.db.close()
            if self.memory is not None:
                self.memory.close()
