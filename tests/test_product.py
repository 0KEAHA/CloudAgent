from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from cloudagent.common import now
from cloudagent.contracts import Command
from cloudagent.product import Product


@pytest.fixture
def product(tmp_path):
    p = Product(tmp_path / "project")
    yield p
    p.close()


def command(product, capability, args=None, *, run="run-a", grant=None, op=None):
    return Command(operation_id=op or uuid4().hex, run_id=run, generation=product.generation,
                   grant_id=grant or product.grant(run, True), capability=capability,
                   args=args or {}, expires_at=now() + 60)


def prepared(product, *, run="run-a", grant=None, revision=0):
    c = command(product, "change.prepare", {"title": "test", "query": {"group_by": "region", "metric": "net_revenue"},
                                           "expected_revision": revision}, run=run, grant=grant)
    plan = product.execute(c)
    return command(product, "change.commit", {"plan_id": plan["plan_id"], "expected_revision": revision},
                   run=run, grant=c.grant_id)


def test_transaction_receipt_and_idempotency_survive_reopen(product):
    cmd = prepared(product)
    first = product.execute(cmd)
    second_connection = Product(product.directory)
    try:
        assert second_connection.execute(cmd) == first
        assert second_connection.inspect()["revision"] == 1
        assert len(second_connection.inspect()["views"]) == 1
        changed = cmd.model_copy(update={"args": {**cmd.args, "expected_revision": 1}})
        assert second_connection.execute(changed)["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    finally:
        second_connection.close()


def test_crash_window_rolls_back_effect_with_receipt(product):
    cmd = prepared(product)
    with pytest.raises(RuntimeError, match="Injected crash"):
        product.execute(cmd, crash_before_receipt=True)
    assert product.inspect()["revision"] == 0
    assert product.inspect()["views"] == []
    assert product.execute(cmd)["ok"]
    assert product.inspect()["revision"] == 1


def test_concurrent_duplicate_commands_use_database_transaction(product):
    cmd = prepared(product)
    second = Product(product.directory)
    try:
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(p.execute, cmd) for p in (product, second)]
            results = [f.result() for f in futures]
        assert results[0] == results[1]
        assert product.inspect()["revision"] == 1
    finally:
        second.close()


def test_revision_conflict_does_not_overwrite_intervening_change(product):
    a, b = prepared(product), prepared(product, run="run-b")
    assert product.execute(a)["ok"]
    assert product.execute(b)["error"]["code"] == "REVISION_CONFLICT"
    assert len(product.inspect()["views"]) == 1


def test_read_only_and_cross_run_grants_are_enforced(product):
    grant = product.grant("run-a", False)
    write = command(product, "change.prepare", {"title": "x", "query": {}, "expected_revision": 0}, grant=grant)
    assert product.execute(write)["error"]["code"] == "PERMISSION_DENIED"
    read = command(product, "project.describe", grant=grant)
    assert product.execute(read)["ok"]
    other = read.model_copy(update={"run_id": "run-b"})
    assert product.execute(other)["error"]["code"] == "PERMISSION_DENIED"


def test_freeze_and_generation_fence_late_writes(product):
    cmd = prepared(product)
    snapshot = product.freeze(cmd.run_id)
    assert snapshot["frozen"]
    assert product.execute(cmd)["error"]["code"] == "ENV_FROZEN"
    stale = cmd.model_copy(update={"generation": "old-instance"})
    assert product.execute(stale)["error"]["code"] == "STALE_GENERATION"
    assert product.inspect()["views"] == []


def test_local_cancellation_closes_grant_and_preserves_committed_evidence(product):
    cmd = prepared(product)
    product.execute(cmd)
    product.revoke(cmd.run_id)
    final = product.finish_local(cmd.run_id, cmd.grant_id, cmd.generation)
    assert len(final["snapshot"]["views"]) == 1
    assert product.execute(cmd)["error"]["code"] == "PERMISSION_DENIED"


def test_export_publication_before_db_receipt_is_reconciled(product):
    commit = prepared(product)
    view = product.execute(commit)
    export = command(product, "report.export", {"view_id": view["view_id"], "expected_revision": view["revision"]}, grant=commit.grant_id)
    with pytest.raises(RuntimeError):
        product.execute(export, crash_before_receipt=True)
    assert len(list((product.directory / "reports").glob("*.json"))) == 1
    assert product.inspect()["reports"] == []  # orphan file is not an acknowledged effect
    assert product.execute(export)["ok"]
    assert len(product.inspect()["reports"]) == 1


def test_arbitrary_sql_and_paths_are_not_capabilities(product):
    cmd = command(product, "data.aggregate", {"group_by": "region; DROP TABLE orders", "metric": "net_revenue"})
    assert product.execute(cmd)["error"]["code"] == "INVALID_ARGUMENTS"
    assert product.execute(cmd)["error"]["code"] == "INVALID_ARGUMENTS"
    changed = cmd.model_copy(update={"args": {"group_by": "region", "metric": "net_revenue"}})
    assert product.execute(changed)["error"]["code"] == "IDEMPOTENCY_CONFLICT"
    assert len(product.inspect()["orders"]) == 6


def test_net_revenue_excludes_cancelled_and_subtracts_refunds(product):
    result = product.execute(command(product, "data.aggregate", {"group_by": "region", "metric": "net_revenue"}))
    assert {r["dimension"]: r["value"] for r in result["rows"]} == {"华东": 160000, "华南": 70000, "华北": 110000, "西部": 65000}


def test_maximum_operation_id_still_produces_valid_capability_handles(product):
    prepare = command(product, "change.prepare", {"title": "x", "query": {}, "expected_revision": 0}, op="a" * 100)
    result = product.execute(prepare)
    commit = command(product, "change.commit", {"plan_id": result["plan_id"], "expected_revision": 0}, grant=prepare.grant_id, op="b" * 100)
    view = product.execute(commit)
    assert view["ok"]
    export = command(product, "report.export", {"view_id": view["view_id"], "expected_revision": 1}, grant=prepare.grant_id)
    assert product.execute(export)["ok"]
