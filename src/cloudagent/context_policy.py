"""Experiment window policy, independent of the provider's larger capacity.

Offline counts are estimates: official vocabulary + conservative framing reserve.
Provider usage is the final audit, including cached tokens. Never silently truncate.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from .common import DomainError, canonical

CONTEXT_LIMIT = 256_000
TOKENIZER_PATH = Path("output/experience/context-policy-256k/tokenizer.json")
TOKENIZER_SHA256 = "89085f12ef79460ac5f66d1119325ddfc694b4ab209d80bbd81d35f081dc9614"
TOKENIZER_URL = "https://cdn.deepseek.com/api-docs/deepseek_v4_tokenizer.zip"


@lru_cache(maxsize=4)
def load_tokenizer(path, mtime_ns, size):
    from tokenizers import Tokenizer

    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Unpinned tokenizer; preserve and review before using it")
    return Tokenizer.from_file(str(path))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def context_check(wire, tokenizer_path=TOKENIZER_PATH):
    output = wire.get("max_tokens", 1024)
    if type(output) is not int or output <= 0:
        raise ValueError("max_tokens must be a positive integer")
    messages = wire.get("messages", [])
    # Tool schemas and response format are input too. Keep allowance for the
    # server's undisclosed message/tool template; do not claim exact tokenization.
    texts = [*_strings(messages), canonical(wire.get("tools", [])),
             canonical(wire.get("response_format", {}))]
    framing = 4096 + 128 * len(messages)
    if tokenizer_path.exists():
        stat = tokenizer_path.stat()
        tokenizer = load_tokenizer(str(tokenizer_path), stat.st_mtime_ns, stat.st_size)
        count = sum(len(tokenizer.encode(t, add_special_tokens=False).ids) for t in texts)
        method = "official-vocabulary-plus-framing"
        pin = TOKENIZER_SHA256
    else:
        # Safe fallback for small text calls. Large evaluations should install
        # the pinned vocabulary instead of treating bytes as effective capacity.
        count = sum(len(t.encode("utf-8")) for t in texts)
        method, pin = "utf8-byte-upper-bound-plus-framing", None
    estimate = count + framing
    return {"limit": CONTEXT_LIMIT, "estimated_prompt_tokens": estimate,
            "reserved_output_tokens": output, "estimated_total": estimate + output,
            "method": method, "tokenizer_sha256": pin,
            "allowed": estimate + output <= CONTEXT_LIMIT}


def enforce_context(wire):
    check = context_check(wire)
    if not check["allowed"]:
        raise DomainError("EXPERIMENT_CONTEXT_LIMIT", "256k input plus output budget exceeded; "
                          "manage context explicitly, never silently truncate or use provider's larger window")
    return check
