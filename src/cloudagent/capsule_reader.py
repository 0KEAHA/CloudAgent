"""Frozen summary retrieval with the same raw-history fallback tools."""

from __future__ import annotations

import json

from .common import canonical, digest
from .memory_capsules import CapsuleStore

MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": "Search the persistent query-blind summary index of the SAME original history. Summaries are fallible; use original search/read tools to check missing details, contradictions or important claims. Returned text includes exact source quotes and IDs. A missing summary is not evidence that a feature or workflow is absent.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def quoted_source_ids(result):
    """IDs explicitly supplied as validated quotes, not full original reads.

    Call only on the replay-verified search_memory result. Never scan arbitrary
    source text for strings resembling IDs or promote quotes to full-source reads.
    """
    if "memory_manifest" not in result:
        return set()
    ids = set()
    for chunk in result.get("chunks", []):
        if not chunk["id"].startswith("memory:"):
            continue
        note = json.loads(chunk["text"])
        ids.update(e["source_id"] for e in note["evidence"])
    return ids


class MemoryArchiveTools:
    """Same original-text capabilities plus a frozen ordinary summary index."""

    def __init__(self, raw_tools, memory: CapsuleStore):
        self.raw_tools = raw_tools
        self.memory = memory
        self.manifest = digest(memory.snapshot())

    def call(self, name, args):
        import re

        from .long_memory import STOP

        if digest(self.memory.snapshot()) != self.manifest:
            raise ValueError("Memory changed during a pinned run")
        if name != "search_memory":
            return self.raw_tools.call(name, args)
        if not isinstance(args, dict) or set(args) != {"query"} or not isinstance(args["query"], str):
            return {"error": "Invalid memory query"}
        words = list(dict.fromkeys(w for w in re.findall(r"[\w]+", args["query"].lower()) if w not in STOP))[
            :40
        ]
        if not words:
            return {"chunks": [], "memory_manifest": self.manifest}
        query = " OR ".join('"' + w + '"' for w in words)
        rows = self.memory.db.execute(
            "SELECT notes.* FROM search JOIN notes ON notes.batch=search.batch AND notes.id=search.id "
            "WHERE search MATCH ? ORDER BY bm25(search),notes.sequence,notes.id LIMIT 12",
            (query,),
        ).fetchall()
        chunks = []
        seen = set()
        for row in rows:
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            note = json.loads(row["body"])
            text = canonical(note)
            chunks.append(
                {
                    "id": "memory:" + row["id"],
                    "trajectory_id": "summary-index",
                    "state_index": row["sequence"],
                    "sequence": row["sequence"],
                    "text": text,
                    "tokens": len(text.encode()),
                    "sha256": digest(text),
                }
            )
        return {
            "chunks": chunks,
            "memory_manifest": self.manifest,
            "context_digest": digest(chunks),
            "content_tokens": sum(c["tokens"] for c in chunks),
            "token_count_kind": "UTF-8-byte upper bound; API usage is authoritative",
            "hint": "Memory IDs cite a summary, not a validated claim. The summary includes original source IDs and exact quotes for checking.",
        }
