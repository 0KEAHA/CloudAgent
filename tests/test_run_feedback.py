"""Durable subscription semantics; fixture labels are not efficacy evidence."""
import asyncio
import threading
import time
from dataclasses import replace

import pytest
from test_scope_learning import LEAF, admits, close, example, open_source

from cloudagent.common import DomainError, digest
from cloudagent.recipe_contracts import RecipeCheckDescription
from cloudagent.run_feedback import RunFeedbackSubscription, RunFeedbackWorker
from cloudagent.store import RunStore


def sealed(store, identity, *, owner="operator", profile="interactive", termination="completed"):
    request = {"idempotency_key": identity, "profile": profile}
    doc = {"id": identity, "owner": owner, "state": "RUNNING", "request": request,
           "release": {"id": "fixture"}, "termination": termination}
    store.create(doc, request)
    doc.update(state="SEALED", receipt={"run_id": identity, "termination": termination})
    store.save(doc, "run.sealed")
    return doc


def subscription(source, accepted, *, observe=None):
    def verify(run, row):
        if accepted.get(run["id"]) != row:
            raise ValueError("No matching application-verified evidence")

    return RunFeedbackSubscription(source, LEAF, ["mode"],
        RecipeCheckDescription(contract_hash=digest("check"), assertions=["Fixture result checked"],
            not_established=["Business completeness"]), digest("adapter/1"),
        observe or (lambda run: [accepted[run["id"]]] if run["id"] in accepted else None), verify)


def test_completion_is_recovered_after_worker_downtime_and_consumed_once(tmp_path):
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    rows = {"first": example("first", "one"), "second": example("second", "two")}
    sub = subscription(source, rows)
    try:
        old_key, old = source.current()
        first = sealed(store, "first")
        sealed(store, "foreign", owner="other")
        worker = RunFeedbackWorker(store, "live", sub)
        assert worker.status(first)["state"] == "pending"
        result = worker.drain(limit=1)
        assert len(result) == 1 and result[0]["binding"]["run_id"] == "first"
        assert result[0]["decision"]["snapshot"]["version"] == 1
        assert worker.status(first) == {"state": "published", "action": "upsert", "version": 1}
        assert worker.status(store.load("foreign")) is None
        assert source.current()[0] != old_key
        assert "recipe_bundle" not in old.call("search_knowledge", {"query": "x"}, old.manifest)
        assert store.load("first")["receipt"] == first["receipt"]
        sealed(store, "second")
    finally:
        close(source)
        store.close()
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    try:
        worker = RunFeedbackWorker(store, "live", subscription(source, rows))
        result = worker.drain()
        assert len(result) == 1 and result[0]["binding"]["run_id"] == "second"
        assert result[0]["decision"]["snapshot"]["version"] == 2
        assert admits(source.current()[1], rows["first"]) and admits(source.current()[1], rows["second"])
        assert worker.drain() == []
    finally:
        close(source)
        store.close()


@pytest.mark.parametrize("failure_point", ["before_commit", "after_commit", "checkpoint"])
def test_publication_and_cursor_crash_windows(tmp_path, monkeypatch, failure_point):
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    row = example("event", "one")
    try:
        sealed(store, "event")
        observed = []
        sub = subscription(source, {"event": row}, observe=lambda run: observed.append(run["id"]) or [row])
        worker = RunFeedbackWorker(store, "live", sub)
        apply, checkpoint = source.store.apply, store.set_config

        def crash_apply(*args, **kwargs):
            if failure_point == "after_commit":
                apply(*args, **kwargs)
            raise RuntimeError("publication interrupted")

        def crash_cursor(*args):
            raise RuntimeError("checkpoint interrupted")

        if failure_point == "checkpoint":
            monkeypatch.setattr(store, "set_config", crash_cursor)
        else:
            monkeypatch.setattr(source.store, "apply", crash_apply)
        with pytest.raises(RuntimeError, match="interrupted"):
            worker.drain()
        assert store.get_config(worker.cursor_key) is None
        monkeypatch.setattr(source.store, "apply", apply)
        monkeypatch.setattr(store, "set_config", checkpoint)
        recovered = RunFeedbackWorker(store, "live", sub)
        assert recovered.drain()[0]["decision"]["snapshot"]["version"] == 1
        assert recovered.drain() == [] and observed == ["event"]
        assert source.store.snapshot(source.scope)["version"] == 1
    finally:
        close(source)
        store.close()


def test_nonbusiness_termination_and_foreign_owner_never_reach_adapter(tmp_path):
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    seen = []
    try:
        sealed(store, "cancelled", termination="cancelled")
        sealed(store, "broken", termination="infrastructure_error")
        sealed(store, "training", profile="training")
        sealed(store, "foreign", owner="other")
        sealed(store, "unrelated")
        sub = subscription(source, {}, observe=lambda run: seen.append(run["id"]))
        results = RunFeedbackWorker(store, "live", sub).drain()
        assert seen == ["unrelated"]
        assert [r["skip"] for r in results] == ["not_completed", "not_completed", "not_interactive", "unsupported_product_or_task"]
        assert source.store.snapshot(source.scope)["version"] == 0
    finally:
        close(source)
        store.close()


def test_bad_evidence_stays_pending_and_cannot_publish_or_change_adapter(tmp_path):
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    row = example("unverified", "one")
    try:
        sealed(store, "unverified")
        sub = subscription(source, {}, observe=lambda _: [row])
        worker = RunFeedbackWorker(store, "live", sub)
        with pytest.raises(ValueError, match="verified evidence"):
            worker.drain()
        assert store.get_config(worker.cursor_key) is None
        assert source.store.snapshot(source.scope)["version"] == 0
        with pytest.raises(DomainError, match="Immutable"):
            RunFeedbackWorker(store, "live", replace(sub, adapter_hash=digest("changed")))
    finally:
        close(source)
        store.close()


async def test_background_delivery_requires_no_per_run_manual_apply(tmp_path):
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    row = example("later", "one")
    worker = RunFeedbackWorker(store, "live", subscription(source, {"later": row}))
    task = asyncio.create_task(worker.serve())
    try:
        await asyncio.sleep(0)
        sealed(store, "later")
        for _ in range(50):
            if source.store.snapshot(source.scope)["version"] == 1:
                break
            await asyncio.sleep(.02)
        assert source.store.snapshot(source.scope)["version"] == 1
        assert admits(source.current()[1], row) and worker.last_error is None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        close(source)
        store.close()


async def test_slow_adapter_leaves_event_loop_free_and_shutdown_joins_publication(tmp_path):
    source, store = open_source(tmp_path), RunStore(tmp_path / "control.sqlite")
    row = example("slow", "one")
    entered, release = threading.Event(), threading.Event()

    def observe(_):
        entered.set()
        if not release.wait(2):
            raise RuntimeError("Test adapter was not released")
        return [row]

    sealed(store, "slow")
    worker = RunFeedbackWorker(store, "live", subscription(source, {"slow": row}, observe=observe))
    started = time.monotonic()
    task = asyncio.create_task(worker.serve())
    try:
        while not entered.is_set() and time.monotonic() - started < 1:
            await asyncio.sleep(.01)
        assert entered.is_set() and time.monotonic() - started < 1
        task.cancel()
        await asyncio.sleep(.03)
        assert not task.done()  # The stores must stay open until publication finishes.
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        assert source.store.snapshot(source.scope)["version"] == 1
        assert worker.drain() == []
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        close(source)
        store.close()
