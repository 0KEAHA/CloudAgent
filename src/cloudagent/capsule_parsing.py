"""Recover only fully decoded notes when the provider explicitly reports length.

Never ask another model to invent a completion. Raw responses and the cutoff
remain in the journal. A recovered prefix is still a partial extraction.
"""

from __future__ import annotations

import json
import re


def decode_capsules(raw: str, finish_reason: str | None):
    try:
        return json.loads(raw), {"partial": False, "recovered_complete_items": 0}
    except (ValueError, TypeError):
        if finish_reason != "length" or not isinstance(raw, str):
            return {"malformed_raw": raw}, {
                "partial": False,
                "malformed": True,
                "recovered_complete_items": 0,
            }
    # Only the documented top-level shape is accepted; do not fish arbitrary
    # JSON objects out of explanatory prose or a malformed complete response.
    match = re.match(r'^\s*\{\s*"notes"\s*:\s*\[', raw)
    notes = []
    if match:
        pos = match.end()
        decoder = json.JSONDecoder()
        while pos < len(raw):
            while pos < len(raw) and raw[pos].isspace():
                pos += 1
            try:
                value, end = decoder.raw_decode(raw, pos)
            except ValueError:
                break
            if not isinstance(value, dict):
                break
            notes.append(value)
            pos = end
            while pos < len(raw) and raw[pos].isspace():
                pos += 1
            if pos >= len(raw) or raw[pos] != ",":
                break
            pos += 1
    return {"notes": notes}, {"partial": True, "recovered_complete_items": len(notes)}
