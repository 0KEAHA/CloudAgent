
import pytest

from cloudagent.context_policy import CONTEXT_LIMIT, context_check
from cloudagent.long_memory import reader_messages


def test_byte_fallback_counts_messages_tools_and_output(tmp_path):
    missing = tmp_path / "no-tokenizer.json"
    short = context_check({"messages": [{"content": "中文"}], "max_tokens": 100}, missing)
    assert short["method"].startswith("utf8-byte")
    assert short["estimated_prompt_tokens"] >= len("中文".encode())
    big = context_check({"messages": [], "tools": [{"description": "x" * CONTEXT_LIMIT}],
                         "max_tokens": 1}, missing)
    assert not big["allowed"]
    with pytest.raises(ValueError):
        context_check({"messages": [], "max_tokens": True}, missing)


def test_changed_tokenizer_cannot_silently_change_window(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unpinned"):
        context_check({"messages": []}, path)


def test_shared_evidence_precedes_variable_question_for_prefix_cache():
    context = {"chunks": [{"id": "t:0:0", "text": "same history evidence"}]}
    first = reader_messages("question AAA", context)
    second = reader_messages("question BBB", context)
    assert first[0] == second[0]
    assert first[1]["content"].split("question AAA")[0] == second[1]["content"].split("question BBB")[0]
    assert first[1]["content"].index("same history evidence") < first[1]["content"].index("question AAA")
