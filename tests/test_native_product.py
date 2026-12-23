from copy import deepcopy
from uuid import uuid4

import httpx
import pytest

from cloudagent.common import DomainError, digest, now
from cloudagent.contracts import Command
from cloudagent.evidence import operation_fact
from cloudagent.native_product import NativeProduct
from cloudagent.native_replay import normalized, table_digest

RECIPE = [{"op": "core/text-transform", "columnName": "value", "expression": 'grel:value + "x"'}]
CATALOG = {digest(RECIPE): RECIPE}


class NativeFixture:
    project_id = "123"
    server_hash = digest("fixture-server")

    def __init__(self):
        self.operations, self.applies = [], 0
        self.unknown = False

    def observe(self):
        return {"history_ids": list(range(len(self.operations))), "operations": deepcopy(self.operations)}

    def apply(self, operations):
        self.applies += 1
        if self.unknown:
            raise httpx.ReadTimeout("Outcome unknown")
        self.operations.extend(normalized(operations))
        return {"code": "ok"}

    def export_csv(self):
        return b"id,value\n1,xx\n" if self.operations else b"id,value\n1,x\n"

    def export_project(self):
        return b"unit-test-archive-not-native-efficacy"

    def close(self):
        pass


def open_product(path, api, **kwargs):
    identity = {"project_id": api.project_id, "server_hash": api.server_hash,
                "input_table_digest": table_digest(b"id,value\n1,x\n")[0], "catalog_hash": digest(CATALOG)}
    return NativeProduct(path, api, identity, CATALOG, **kwargs)


def command(core, *, write=True):
    return Command(operation_id=uuid4().hex, run_id="fixture", generation=core.generation,
                   grant_id=core.grant("fixture", write), capability="recipe.apply",
                   args={"recipe_hash": digest(RECIPE), "expected_revision": 0}, expires_at=now() + 600)


def test_recover_effect_before_native_receipt_without_resending(tmp_path):
    api = NativeFixture()

    def interrupted():
        raise RuntimeError("worker died")

    core = open_product(tmp_path, api, after_effect=interrupted)
    cmd = command(core)
    with pytest.raises(RuntimeError, match="worker died"):
        core.execute(cmd)
    assert api.applies == 1 and len(api.operations) == 1
    assert core.db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0
    core.close()
    core = open_product(tmp_path, api, create=False)
    result = core.execute(cmd)
    assert result["ok"] and api.applies == 1
    assert core.execute(cmd) == result
    assert operation_fact(cmd, result)["id"] == cmd.operation_id
    core.close()


def test_recover_native_commit_before_authority_receipt(tmp_path):
    api = NativeFixture()
    core = open_product(tmp_path, api)
    cmd = command(core)
    with pytest.raises(RuntimeError, match="Injected crash"):
        core.execute(cmd, crash_before_receipt=True)
    assert not core.native.pending() and api.applies == 1
    core.close()
    core = open_product(tmp_path, api, create=False)
    assert core.execute(cmd)["ok"] and api.applies == 1
    final = core.freeze(cmd.run_id, grant_id=cmd.grant_id, generation=cmd.generation)
    assert final["snapshot"]["revision"] == 1
    # Missing data cannot be hidden by a cached successful finalization.
    artifact = final["snapshot"]["reports"][0]["content"]["artifacts"]["csv"]["sha256"]
    (core.native.directory / "artifacts" / artifact).unlink()
    with pytest.raises(DomainError, match="absent or changed"):
        core.freeze(cmd.run_id, grant_id=cmd.grant_id, generation=cmd.generation)
    core.close()


def test_unknown_or_partial_effect_fences_without_policy_score_or_retry(tmp_path):
    api = NativeFixture()
    api.unknown = True
    core = open_product(tmp_path, api)
    cmd = command(core)
    for request in (cmd, cmd, cmd.model_copy(update={"operation_id": "another"})):
        result = core.execute(request)
        assert result["error"]["code"] == "NATIVE_OUTCOME_UNKNOWN" and "operation_receipt" not in result
    assert api.applies == 1 and core.db.execute("SELECT COUNT(*) FROM operations").fetchone()[0] == 0
    with pytest.raises(DomainError):
        operation_fact(cmd, result)
    with pytest.raises(DomainError, match="do not reapply"):
        core.freeze(cmd.run_id, grant_id=cmd.grant_id, generation=cmd.generation)
    core.close()


def test_grants_catalog_and_foreign_native_changes_are_checked(tmp_path):
    api = NativeFixture()
    core = open_product(tmp_path, api)
    assert core.execute(command(core, write=False))["error"]["code"] == "PERMISSION_DENIED"
    cmd = command(core)
    unknown = cmd.model_copy(update={"args": {"recipe_hash": digest("unknown"), "expected_revision": 0}})
    assert core.execute(unknown)["error"]["code"] == "PERMISSION_DENIED"
    assert api.applies == 0
    api.operations = [{"op": "foreign edit"}]
    assert core.execute(command(core))["error"]["code"] == "NATIVE_STATE_CHANGED"
    assert api.applies == 0
    core.close()


def test_only_reviewed_expression_aliases_are_normalized():
    a = [{"op": "core/text-transform", "expression": "value", "description": "display",
          "engineConfig": {"facets": [{"expression": "value"}]},
          "edits": [{"from": ["value"], "to": "grel:value"}]}]
    b = deepcopy(a)
    b[0]["expression"] = b[0]["engineConfig"]["facets"][0]["expression"] = "grel:value"
    b[0]["description"] = "different display"
    assert normalized(a) == normalized(b)
    b[0]["edits"][0]["from"] = ["grel:value"]
    assert normalized(a) != normalized(b)
    b[0]["expression"] = 'grel:value + "x"'
    assert normalized(a) != normalized(b)


@pytest.mark.parametrize("expiration", ["grant", "command"])
def test_expired_write_authority_can_only_reconcile_already_admitted_effect(tmp_path, monkeypatch, expiration):
    api = NativeFixture()

    def interrupted():
        raise RuntimeError("worker died")

    core = open_product(tmp_path, api, after_effect=interrupted)
    cmd = command(core)
    with pytest.raises(RuntimeError):
        core.execute(cmd)
    if expiration == "grant":
        core.db.execute("UPDATE grants SET expires=0,revoked=1 WHERE id=?", (cmd.grant_id,))
    else:
        monkeypatch.setattr("cloudagent.product.now", lambda: cmd.expires_at + 1)
    assert not core.execute(cmd)["ok"]
    final = core.freeze(cmd.run_id, grant_id=cmd.grant_id, generation=cmd.generation)
    assert api.applies == 1 and len(final["snapshot"]["operations"]) == 1
    assert final["snapshot"]["operations"][0]["payload_hash"] == cmd.payload_hash()
    with pytest.raises(DomainError, match="unrelated"):
        core.finish_local(cmd.run_id, "unrelated-grant", cmd.generation)
    # No recorded intent: readback authorization must not become a new write.
    unseen = cmd.model_copy(update={"operation_id": "unseen"})
    with pytest.raises(DomainError, match="cannot create"):
        core.native.execute(unseen, RECIPE, allow_dispatch=False)
    assert api.applies == 1
    core.close()
