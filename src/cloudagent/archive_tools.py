"""Read-only original-history search. No summaries, labels, or hidden answer IDs.

This is a stronger agentic retrieval baseline than one-shot BM25. It exposes
whole-state pagination so matching one chunk need not lose the rest of a form.
"""

from __future__ import annotations

import re

from .long_memory import EvidenceArchive

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_history",
            "description": "Search ALL recorded history using specific keywords. Use several focused searches for comparisons. "
            "Returns original chunks, not summaries. match_all=true requires all words; false matches any. "
            "Can miss paraphrases; refine your query and inspect neighboring state chunks when necessary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "match_all": {"type": "boolean"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": ["query", "match_all"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_state",
            "description": "Read a recorded state's original text, including previous/next states by changing state_index. "
            "Large states are paginated. Use source IDs from search; never assume a missing page is empty.",
            "parameters": {
                "type": "object",
                "properties": {
                    "trajectory_id": {"type": "string"},
                    "state_index": {"type": "integer"},
                    "page": {"type": "integer", "minimum": 0},
                },
                "required": ["trajectory_id", "state_index", "page"],
                "additionalProperties": False,
            },
        },
    },
]


class ArchiveTools:
    def __init__(self, archive: EvidenceArchive):
        self.archive = archive

    def call(self, name, args):
        if not isinstance(args, dict):
            return {"error": "Arguments must be an object"}
        if name == "search_history":
            if (
                set(args) - {"query", "match_all", "limit"}
                or not isinstance(args.get("query"), str)
                or type(args.get("match_all")) is not bool
                or type(args.get("limit", 5)) is not int
            ):
                return {"error": "Invalid search arguments"}
            words = list(dict.fromkeys(re.findall(r"[\w]+", args["query"].lower())))[:24]
            if not words:
                return {"error": "Provide search words"}
            query = (" AND " if args["match_all"] else " OR ").join('"' + w + '"' for w in words)
            limit = min(6, max(1, args.get("limit", 5)))
            candidates = self.archive.db.execute(
                "SELECT chunks.* FROM search JOIN chunks ON chunks.id=search.id "
                "WHERE search MATCH ? ORDER BY bm25(search),chunks.id LIMIT 100",
                (query,),
            ).fetchall()
            # Do not let near-identical repeated states occupy every result. At
            # most one hit per trajectory in the first pass; then fill remaining.
            selected, seen, hashes = [], set(), set()
            for unique_trajectory in (True, False):
                for row in candidates:
                    if len(selected) >= limit:
                        break
                    if row["hash"] in hashes or (unique_trajectory and row["trajectory"] in seen):
                        continue
                    selected.append(row)
                    seen.add(row["trajectory"])
                    hashes.add(row["hash"])
            context = self.archive._pack(selected, limit * 1800)
            return {
                "query": args["query"],
                "match_all": args["match_all"],
                "candidate_limit": 100,
                **context,
                "hint": "To inspect a whole form or action transition, read_state with trajectory_id and state_index.",
            }
        if name == "read_state":
            if (
                set(args) != {"trajectory_id", "state_index", "page"}
                or not isinstance(args.get("trajectory_id"), str)
                or type(args.get("state_index")) is not int
                or type(args.get("page")) is not int
                or args["page"] < 0
            ):
                return {"error": "Invalid page arguments"}
            rows = self.archive.db.execute(
                "SELECT * FROM chunks WHERE trajectory=? AND state=? ORDER BY offset",
                (args["trajectory_id"], args["state_index"]),
            ).fetchall()
            page = args["page"]
            selected = rows[page * 6 : (page + 1) * 6]
            return {
                **self.archive._pack(selected, 10800),
                "page": page,
                "pages": (len(rows) + 5) // 6,
                "next_page": page + 1 if (page + 1) * 6 < len(rows) else None,
            }
        return {"error": "Unknown tool"}
