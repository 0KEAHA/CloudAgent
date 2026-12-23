"""Operator-provisioned native project, sharing existing grants/MCP/receipt kernel.

The model selects a content hash from an approved catalog, never arbitrary GREL.
Provisioning a native fixture is separate from this local product plug-in.
"""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import Field

from .common import DomainError, atomic_json, canonical, digest, transaction
from .contracts import Contract
from .native_replay import NativeReplayJournal, table_digest
from .product import Product


class ApplyRecipe(Contract):
    recipe_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_revision: int = Field(ge=0)


class InspectRecipe(Contract):
    pass


def native_tools():
    return [{"type": "function", "function": {"name": name, "description": description,
                                               "parameters": schema.model_json_schema()}}
            for name, description, schema in (
                ("recipe_inspect", "Read assigned input identity, revision and approved recipe hashes.", InspectRecipe),
                ("recipe_apply", "Apply one approved recipe to the isolated native input and seal output.", ApplyRecipe))]


class NativeProduct(Product):
    storage_version = 5
    supported_versions = (0, 5)
    model_tools = staticmethod(native_tools)

    def __init__(self, directory: Path, api, identity, recipes, *, create=True, after_effect=None):
        self.recipes = json.loads(json.dumps(recipes))
        if not recipes or any(digest(ops) != key or not ops for key, ops in recipes.items()):
            raise ValueError("Recipes must be nonempty approved content-addressed artifacts")
        if identity.get("catalog_hash") != digest(self.recipes):
            raise ValueError("Recipe catalog differs from provisioned identity")
        existing = (directory / "project.sqlite").exists()
        if existing and not (directory / "native/native.sqlite").exists():
            raise DomainError("ENVIRONMENT_LOST", "Native journal disappeared; never recreate it")
        if not existing and not create:
            raise DomainError("ENVIRONMENT_LOST", "Assigned authority store disappeared")
        self.native = NativeReplayJournal(directory / "native", api, identity)
        self.after_effect = after_effect
        try:
            if not existing:
                if self.native.db.execute("SELECT 1 FROM native_intents LIMIT 1").fetchone():
                    raise DomainError("ENVIRONMENT_LOST", "Authority store was lost after a native intent")
                if api.observe()["history_ids"] or table_digest(api.export_csv())[0] != identity["input_table_digest"]:
                    raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Native project is not the original input")
            super().__init__(directory, orders=[], create=create)
        except BaseException:
            self.native.close()
            raise

    def verify_identity(self, generation, input_digest=None):
        super().verify_identity(generation)
        if input_digest is not None and input_digest != digest(self.native.identity):
            raise DomainError("INPUT_SNAPSHOT_MISMATCH", "Native fixture identity changed")

    def _authorize(self, command):
        super()._authorize(command)
        if command.capability == "recipe.apply" and not self.db.execute(
                "SELECT allow_write FROM grants WHERE id=?", (command.grant_id,)).fetchone()[0]:
            raise DomainError("PERMISSION_DENIED", "No local grant to change this native project", 403)

    def _dispatch(self, command):
        revision = int(self._meta("revision"))
        if command.capability == "recipe.inspect":
            InspectRecipe.model_validate(command.args)
            return {"ok": True, "revision": revision, "input_digest": digest(self.native.identity),
                    "approved_recipes": sorted(self.recipes)}
        if command.capability != "recipe.apply":
            raise DomainError("UNKNOWN_TOOL", "This product exposes only native recipe capabilities")
        spec = ApplyRecipe.model_validate(command.args)
        self._revision(spec.expected_revision)
        if revision != 0:
            raise DomainError("NATIVE_PROJECT_USED", "Provision a new isolated input for another recipe")
        if spec.recipe_hash not in self.recipes:
            raise DomainError("PERMISSION_DENIED", "Recipe is absent from the operator-approved catalog", 403)
        receipt = self.native.execute(command, self.recipes[spec.recipe_hash], after_effect=self.after_effect)
        return self._effect_result(receipt)

    def _effect_result(self, receipt):
        if not receipt["completed"]:
            return {"ok": False, "error": {"code": "RECIPE_REJECTED", "message": "Native preflight rejected recipe"},
                    "native_receipt_hash": digest(receipt)}
        content = {"schema": "native-output/1", "native_receipt_hash": digest(receipt),
                   "recipe_hash": receipt["recipe_hash"], "table_digest": receipt["table_digest"],
                   "row_count": receipt["row_count"], "artifacts": receipt["artifacts"]}
        artifact = digest(content)
        atomic_json(self.directory / "reports" / (artifact + ".json"), content)
        self.db.execute("UPDATE meta SET value='1' WHERE key='revision'")
        return {"ok": True, "revision": 1, "artifact_id": artifact, "digest": digest(content),
                "recipe_hash": receipt["recipe_hash"], "native_receipt_hash": digest(receipt)}

    def _reconcile_for_close(self, run_id, grant_id, generation):
        # Control-plane readback may outlive a revoked/expired write grant. The
        # original bound identity is still required, and dispatch is disabled.
        grant = self.db.execute("SELECT * FROM grants WHERE id=? AND run_id=?", (grant_id, run_id)).fetchone()
        if grant is None or generation != self.generation:
            raise DomainError("CONTROL_SCOPE_MISMATCH", "Cannot reconcile an unrelated native run")
        for command in self.native.commands_for_run(run_id):
            if self.db.execute("SELECT 1 FROM operations WHERE id=?", (command.operation_id,)).fetchone():
                continue
            admitted = self.db.execute("SELECT * FROM grants WHERE id=? AND run_id=?",
                                       (command.grant_id, run_id)).fetchone()
            if (admitted is None or not admitted["allow_write"] or command.generation != generation
                    or command.capability != "recipe.apply"):
                raise DomainError("CONTROL_SCOPE_MISMATCH", "Native intent has no original write authority")
            spec = ApplyRecipe.model_validate(command.args)
            if spec.recipe_hash not in self.recipes:
                raise DomainError("NATIVE_STATE_CHANGED", "Original recipe is unavailable")
            receipt = self.native.execute(command, self.recipes[spec.recipe_hash], allow_dispatch=False)
            with transaction(self.db):
                result = self._effect_result(receipt)
                result = {**result, "operation_receipt": {"operation_id": command.operation_id,
                    "payload_hash": command.payload_hash(), "result_digest": digest(result)}}
                self.db.execute("INSERT INTO operations VALUES (?,?,?,?)", (command.operation_id, run_id,
                                command.payload_hash(), canonical(result)))

    def freeze(self, run_id, *, grant_id=None, generation=None):
        with self.lock:
            self._reconcile_for_close(run_id, grant_id, generation)
            return super().freeze(run_id, grant_id=grant_id, generation=generation)

    def finish_local(self, run_id, grant_id, generation):
        with self.lock:
            self._reconcile_for_close(run_id, grant_id, generation)
            return super().finish_local(run_id, grant_id, generation)

    def _snapshot(self, run_id):
        if self.native.pending():
            raise DomainError("NATIVE_OUTCOME_UNKNOWN", "Unreconciled native effect cannot be finalized")
        receipts = self.native.completed_receipts()
        for receipt in receipts:
            if not self.db.execute("SELECT 1 FROM operations WHERE id=?", (receipt["operation_id"],)).fetchone():
                raise DomainError("NATIVE_OUTCOME_UNKNOWN", "Replay original command to reconcile its local receipt")
        if receipts:
            last = receipts[-1]
            if self.native.api.observe() != last["state"] or table_digest(self.native.api.export_csv())[0] != last["table_digest"]:
                raise DomainError("NATIVE_STATE_CHANGED", "Native state differs from last sealed result")
        elif (self.native.api.observe()["history_ids"] or
              table_digest(self.native.api.export_csv())[0] != self.native.identity["input_table_digest"]):
            raise DomainError("NATIVE_STATE_CHANGED", "Unmodified native input changed before finalization")
        snapshot = super()._snapshot(run_id)
        snapshot["input_digest"] = digest(self.native.identity)
        snapshot["native_identity"] = self.native.identity
        return snapshot

    def _finalized(self, run_id, mode):
        saved = super()._finalized(run_id, mode)
        if saved is not None:
            self.native.completed_receipts()  # Cached metadata must not mask missing raw artifacts.
        return saved

    def close(self):
        with self.lock:
            super().close()
            self.native.close()
