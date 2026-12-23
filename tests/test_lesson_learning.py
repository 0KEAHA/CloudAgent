import json

import httpx
import pytest
from test_knowledge_reader import archive_file
from test_lesson_store import SCOPE, event

from cloudagent.common import DomainError, canonical
from cloudagent.experience_model import MeteredModel
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_learning import draft_lesson, recoverable_call
from cloudagent.lesson_store import LessonStore
from cloudagent.long_memory import EvidenceArchive


def setup(tmp_path):
    source = tmp_path / "archive.sqlite"
    archive_file(source)
    reader = FrozenKnowledgeReader(EvidenceArchive(source, "history", readonly=True))
    store = LessonStore(tmp_path / "lesson.sqlite")
    observation = event(store)
    env = tmp_path / ".env"
    env.write_text("BASE_URL=https://api.deepseek.com\nDEEPSEEK_APIKEY=fixture-never-sent\n")
    model = MeteredModel(tmp_path / "model", env, budget=.1)
    chunk = reader.call("search_knowledge", {"query": "expense"}, reader.manifest)["chunks"][0]
    proposal = {"action": "upsert", "duration": "persistent", "text": "Retain linked expenses.",
                "references": [{"source_id": chunk["id"], "public_archive": True,
                    "source_hash": chunk["sha256"], "quote": "retain linked expenses"}]}
    return model, reader, store, observation, proposal


def fake_provider(monkeypatch, candidate, *, search=True):
    calls = []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, **kwargs):
            calls.append(kwargs["json"])
            message = {"role": "assistant", "content": canonical(candidate)}
            if search and len(calls) == 1:
                message = {"role": "assistant", "content": None, "tool_calls": [{"id": "read0", "type": "function",
                    "function": {"name": "search_knowledge", "arguments": '{"query":"expense"}'}}]}
            return httpx.Response(200, request=httpx.Request("POST", url), json={
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3000, "completion_tokens": 100, "prompt_cache_hit_tokens": 2000}})

    monkeypatch.setattr("cloudagent.experience_model.httpx.AsyncClient", Client)
    return calls


async def test_draft_recovers_paid_receipts_without_resampling_and_replays_sources(tmp_path, monkeypatch):
    model, reader, store, observation, candidate = setup(tmp_path)
    calls = fake_provider(monkeypatch, candidate)
    parent, output = store.snapshot(SCOPE), tmp_path / "draft"
    first = await draft_lesson(model, reader, observation, parent, output, max_calls=2)
    assert first["state"] == "drafted" and first["proposal"] == candidate
    assert len(calls) == 2 and calls[-1]["tool_choice"] == "none"
    assert calls[0]["tools"] == calls[1]["tools"]
    assert calls[1]["messages"][:2] == calls[0]["messages"]
    # Lose the derived outputs: provider receipts remain authoritative for recovery.
    (output / "result.json").unlink()
    second = await draft_lesson(model, reader, observation, parent, output, max_calls=2)
    assert second == first and len(calls) == 2
    assert model.costs()["calls"] == 2
    for receipt in first["reads"]:
        call = receipt["call"]
        assert reader.call(call["function"]["name"], json.loads(call["function"]["arguments"]), reader.manifest) == receipt["result"]
    assert store.snapshot(SCOPE) == parent  # Drafting has no publication authority.
    reader.close()
    store.close()
    model.db.close()


@pytest.mark.parametrize("failure", ["unobserved", "quote", "hash"])
async def test_candidate_cannot_smuggle_unobserved_or_forged_evidence(tmp_path, monkeypatch, failure):
    model, reader, store, observation, candidate = setup(tmp_path)
    if failure == "quote":
        candidate["references"][0]["quote"] = "delete all linked expenses"
    if failure == "hash":
        candidate["references"][0]["source_hash"] = "0" * 64
    calls = fake_provider(monkeypatch, candidate, search=failure != "unobserved")
    result = await draft_lesson(model, reader, observation, store.snapshot(SCOPE), tmp_path / "draft", max_calls=2)
    assert result["state"] == "invalid_proposal"
    assert len(calls) == (1 if failure == "unobserved" else 2)
    assert store.snapshot(SCOPE)["version"] == 0
    reader.close()
    store.close()
    model.db.close()


@pytest.mark.parametrize("mode", ["disabled", "enabled"])
async def test_uncertain_or_mutated_request_cannot_be_retried(tmp_path, monkeypatch, mode):
    model, reader, store, observation, candidate = setup(tmp_path)
    model.thinking = mode
    calls = fake_provider(monkeypatch, candidate, search=False)
    body = {"messages": [{"role": "user", "content": "Draft"}]}
    first = await recoverable_call(model, body, "learn/expense", "sample")
    assert await recoverable_call(model, body, "learn/expense", "sample") == first
    assert len(calls) == 1 and calls[0]["thinking"] == {"type": mode}
    with pytest.raises(ValueError, match="differs"):
        await recoverable_call(model, {"messages": []}, "learn/expense", "sample")
    model.db.execute("UPDATE calls SET state='uncertain' WHERE id='sample'")
    with pytest.raises(DomainError, match="Reconcile"):
        await recoverable_call(model, body, "learn/expense", "sample")
    assert len(calls) == 1
    reader.close()
    store.close()
    model.db.close()


async def test_finalization_only_reuses_observed_sources_and_inherits_failed_cost(tmp_path, monkeypatch):
    from copy import deepcopy

    from cloudagent.lesson_recovery import finalize_observed

    model, reader, store, observation, candidate = setup(tmp_path)
    invalid = deepcopy(candidate)
    invalid["references"][0]["quote"] = "an invented quote"
    fake_provider(monkeypatch, invalid)
    source = tmp_path / "model" / "draft"
    failed = await draft_lesson(model, reader, observation, store.snapshot(SCOPE), source, max_calls=2)
    assert failed["state"] == "invalid_proposal"
    old_cost = model.costs()["usd_high"]
    repair_calls = fake_provider(monkeypatch, candidate, search=False)
    result = await finalize_observed(model, reader, source, tmp_path / "repaired")
    assert result["state"] == "drafted" and result["proposal"] == candidate
    assert result["inherited_cost_usd_high"] == old_cost
    assert len(repair_calls) == 1
    assert repair_calls[0]["response_format"] == {"type": "json_object"}
    assert "tools" not in repair_calls[0]
    again = await finalize_observed(model, reader, source, tmp_path / "repaired")
    assert again == result and len(repair_calls) == 1
    altered = json.loads((source / "result.json").read_text())
    altered["reads"][0]["call"]["function"]["arguments"] = '{"query":"unrelated"}'
    (source / "result.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="sampled tool calls"):
        await finalize_observed(model, reader, source, tmp_path / "must-not-run")
    assert len(repair_calls) == 1
    reader.close()
    store.close()
    model.db.close()


async def test_publication_import_binds_generated_proposal_not_only_valid_quotes(tmp_path, monkeypatch):
    from importlib import import_module
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    import_candidate = import_module('validate_workflow_lessons').import_candidate
    model, reader, store, observation, candidate = setup(tmp_path)
    fake_provider(monkeypatch, candidate)
    source = tmp_path / "model" / "draft"
    await draft_lesson(model, reader, observation, store.snapshot(SCOPE), source, max_calls=2)
    ordinary = LessonStore(tmp_path / "ordinary.sqlite")
    governed = LessonStore(tmp_path / "governed.sqlite")
    scope, imported, actual, _ = import_candidate(source, reader, (ordinary, governed))
    assert scope == SCOPE and actual.model_dump() == candidate
    assert imported["artifact_digest"] and imported["text"] == observation["text"]
    assert ordinary.snapshot(scope)["version"] == governed.snapshot(scope)["version"] == 0
    altered = json.loads((source / "result.json").read_text())
    altered["proposal"]["text"] = "Delete linked expenses even though the quote says to retain them."
    (source / "result.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="actual model generation"):
        import_candidate(source, reader, (ordinary, governed))
    reader.close()
    store.close()
    ordinary.close()
    governed.close()
    model.db.close()
