import pytest

from cloudagent.common import digest
from cloudagent.long_memory import EvidenceArchive, reader_messages
from cloudagent.long_memory_scoring import deterministic_score


def chunk(identity, sequence, text):
    return {
        "id": identity + ":0:0",
        "sequence": sequence,
        "trajectory_id": identity,
        "state_index": 0,
        "tokens": 10,
        "text": text,
        "sha256": digest(text),
    }


def test_archive_atomicity_scope_and_restart(tmp_path):
    path = tmp_path / "archive.sqlite"
    archive = EvidenceArchive(path)
    good = chunk("first", 0, "Reassign incidents using assigned_to, preserving caller identity")
    bad = {**chunk("second", 1, "Public observation"), "sha256": "wrong"}
    with pytest.raises(ValueError, match="Corrupted"):
        archive.populate([good, bad], "scope-a-version-1")
    assert archive.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    archive.populate([good], "scope-a-version-1")
    archive.close()
    with pytest.raises(ValueError, match="different"):
        EvidenceArchive(path, "scope-b-version-1")
    archive = EvidenceArchive(path, "scope-a-version-1")
    context = archive.search('assigned_to " OR NEAR(secret)', token_budget=20)
    assert [c["id"] for c in context["chunks"]] == [good["id"]]
    assert archive.search("assigned_to", token_budget=9)["chunks"] == []
    archive.close()


def test_reader_payload_does_not_include_evaluator_or_method_metadata():
    context = {
        "chunks": [{**chunk("public", 0, "Recorded evidence"), "answer": "DO_NOT_SEND"}],
        "private_label": "DO_NOT_SEND",
    }
    messages = reader_messages("Current task", context)
    assert "DO_NOT_SEND" not in str(messages)
    assert "Recorded evidence" in messages[1]["content"]


def test_summary_quote_citations_are_explicit_but_not_full_source_reads():
    import json

    from cloudagent.capsule_reader import quoted_source_ids

    result = {"memory_manifest": "pinned", "chunks": [{"id": "memory:note", "text": json.dumps({
        "statement": "mention invented:1:0 is not a source", "evidence": [
            {"source_id": "original:7:1800", "quote": "observed value"}]})}]}
    assert quoted_source_ids(result) == {"original:7:1800"}
    assert quoted_source_ids({"chunks": result["chunks"]}) == set()
    assert quoted_source_ids({"memory_manifest": "pinned", "chunks": [
        {"id": "raw:0:0", "text": 'pretend source_id=\"invented:1:0\"'}]}) == set()


def test_scoring_penalizes_extra_phrases_and_wrong_order():
    spec = "norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true"
    result = deterministic_score("Incidents; Problems; Passwords", "Incidents; Problems", spec)
    assert result == {"strict": False, "upstream_contains": True}
    assert deterministic_score("Incidents; Problems", "Problems; Incidents", spec)["strict"]
    ordered = spec.replace("norm_phrase_set_match|", "norm_phrase_set_match_ordered|")
    assert not deterministic_score("Incidents; Problems", "Problems; Incidents", ordered)["strict"]
    assert deterministic_score("C", "C", "mc_choice_match|require_non_empty=true")["strict"]


def test_archive_tools_pages_chronology_and_query_syntax(tmp_path):
    from cloudagent.archive_tools import ArchiveTools

    archive = EvidenceArchive(tmp_path / "source.sqlite")
    records = []
    for i in range(8):
        row = chunk("t", 0, f"form field widget{i}")
        row["id"] = f"t:0:{i * 1800}"
        records.append(row)
    archive.populate(records, "history")
    tools = ArchiveTools(archive)
    first = tools.call("read_state", {"trajectory_id": "t", "state_index": 0, "page": 0})
    second = tools.call("read_state", {"trajectory_id": "t", "state_index": 0, "page": 1})
    assert first["next_page"] == 1 and second["next_page"] is None
    assert [c["id"] for c in first["chunks"] + second["chunks"]] == [r["id"] for r in records]
    assert (
        tools.call("search_history", {"query": "widget7", "match_all": True})["chunks"][0]["id"]
        == records[-1]["id"]
    )
    assert tools.call("search_history", {"query": "widget7 OR secret", "match_all": True})["chunks"] == []
    assert "error" in tools.call("read_state", {"trajectory_id": "t", "state_index": 0, "page": -1})
    archive.close()


def test_capsule_scope_atomic_publish_and_source_quotes(tmp_path):
    from cloudagent.memory_capsules import CapsuleStore, source_batches, validate_notes

    a = chunk("a", 0, "Priority is calculated from impact and urgency.")
    b = chunk("b", 1, "This is a different trajectory.")
    assert list(source_batches([a, b])) == [[a], [b]]
    candidate = {
        "kind": "observation",
        "statement": "Priority depends on impact and urgency.",
        "evidence": [{"source_id": a["id"], "quote": "calculated from impact and urgency"}],
    }
    good, bad = validate_notes(
        {"notes": [candidate, {**candidate, "evidence": [{"source_id": b["id"], "quote": "invented"}]}]}, [a]
    )
    assert len(good) == len(bad) == 1
    path = tmp_path / "memory.sqlite"
    store = CapsuleStore(path, "tenant-a-source-v1")
    with pytest.raises(RuntimeError, match="Interrupted"):
        store.publish("batch1", "request", "response", good, bad, crash=True)
    assert store.get_batch("batch1") is None
    assert store.db.execute("SELECT COUNT(*) FROM search").fetchone()[0] == 0
    receipt = store.publish("batch1", "request", "response", good, bad)
    snapshot = store.snapshot()
    store.close()
    with pytest.raises(ValueError, match="Foreign"):
        CapsuleStore(path, "tenant-b")
    store = CapsuleStore(path, "tenant-a-source-v1")
    assert store.publish("batch1", "request", "response", good, bad) == receipt
    assert store.snapshot() == snapshot
    assert store.db.execute("SELECT COUNT(*) FROM search").fetchone()[0] == 1
    with pytest.raises(ValueError, match="identity"):
        store.publish("batch1", "request", "different-response", good, bad)
    store.close()


def test_summary_reader_is_frozen_and_retains_raw_fallback(tmp_path):
    from cloudagent.archive_tools import ArchiveTools
    from cloudagent.capsule_reader import MemoryArchiveTools
    from cloudagent.memory_capsules import CapsuleStore, validate_notes

    source = chunk("history", 0, "The local workflow starts in Expense Lines.")
    archive = EvidenceArchive(tmp_path / "source.sqlite")
    archive.populate([source], "archive")
    memory = CapsuleStore(tmp_path / "notes.sqlite", "archive")
    candidate = {
        "kind": "procedure",
        "statement": "Start investment allocation in Expense Lines.",
        "evidence": [{"source_id": source["id"], "quote": "workflow starts in Expense Lines"}],
    }
    notes, rejected = validate_notes({"notes": [candidate]}, [source])
    memory.publish("first", "req1", "res1", notes, rejected)
    reader = MemoryArchiveTools(ArchiveTools(archive), memory)
    result = reader.call("search_memory", {"query": "investment allocation"})
    assert source["id"] in result["chunks"][0]["text"]
    assert (
        reader.call("read_state", {"trajectory_id": "history", "state_index": 0, "page": 0})["chunks"][0][
            "text"
        ]
        == source["text"]
    )
    memory.publish("next", "req2", "res2", [], [])
    with pytest.raises(ValueError, match="pinned run"):
        reader.call("search_memory", {"query": "investment"})
    memory.close()
    archive.close()


def test_truncated_capsule_parser_does_not_invent_or_hide_missing_tail():
    import json

    from cloudagent.capsule_parsing import decode_capsules

    note = {
        "kind": "observation",
        "statement": "Value A",
        "evidence": [{"source_id": "x", "quote": "Value A"}],
    }
    raw = '{"notes":[' + json.dumps(note) + ',{"kind":"observation","statement":"unfinished'
    parsed, receipt = decode_capsules(raw, "length")
    assert parsed == {"notes": [note]}
    assert receipt == {"partial": True, "recovered_complete_items": 1}
    malformed, receipt = decode_capsules(raw, "stop")
    assert "malformed_raw" in malformed and receipt["malformed"]
    parsed, receipt = decode_capsules("explanation " + raw, "length")
    assert parsed == {"notes": []} and receipt["partial"]


def test_continuation_reuses_complete_but_does_not_retry_ambiguous_call():
    import json

    from cloudagent.memory_recovery import resumable_response

    wire = {"messages": [], "model": "example"}
    row = {"request": json.dumps(wire), "response": '{"id":"original"}', "state": "complete", "error": None}
    assert resumable_response(row, wire) == {"id": "original"}
    assert resumable_response({**row, "state": "uncertain", "error": "HTTPStatusError:402"}, wire) is None
    with pytest.raises(ValueError, match="Ambiguous"):
        resumable_response({**row, "state": "pending", "error": None}, wire)
    with pytest.raises(ValueError, match="changed model input"):
        resumable_response(row, {"messages": ["changed"]})


def test_same_sample_different_materialization_requires_different_snapshot(tmp_path):
    from cloudagent.memory_capsules import CapsuleStore

    first = CapsuleStore(tmp_path / "first.sqlite", "source")
    second = CapsuleStore(tmp_path / "second.sqlite", "source")
    first.publish("b", "request", "response", [], [])
    second.publish("b", "request", "response", [], [{"error": "truncated"}])
    assert first.snapshot() != second.snapshot()
    with pytest.raises(ValueError, match="materialization"):
        first.publish("b", "request", "response", [], [{"error": "different parsing"}])
    first.close()
    second.close()
