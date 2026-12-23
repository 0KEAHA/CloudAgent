"""Data-only argument partitioning for bounded procedural-experience repair.

Candidates contain field names, never historical values or generated code.
Enumeration is not permission to execute: a trusted adapter supplies isolated
snapshots, validates each bound call, and checks outcomes independently.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Literal

from pydantic import Field, model_validator

from .common import DomainError, digest
from .contracts import Contract, Identifier
from .recipe_contracts import Hash


class ToolProcedure(Contract):
    kind: Literal["tool-procedure/1"] = "tool-procedure/1"
    tool: Identifier
    schema_hash: Hash
    argument_fields: list[Identifier] = Field(min_length=2, max_length=64)
    shared_fields: list[Identifier] = Field(min_length=1, max_length=63)
    steps: list[list[Identifier]] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def partition(self):
        fields, shared = set(self.argument_fields), set(self.shared_fields)
        if (len(fields) != len(self.argument_fields) or len(shared) != len(self.shared_fields)
                or not shared < fields):
            raise ValueError("Distinct shared identity/control fields must be a strict subset of arguments")
        for step in self.steps:
            if len(set(step)) != len(step) or not shared < set(step) or not set(step) <= fields:
                raise ValueError("Each step needs shared fields and a nonempty, unique subset of mutable fields")
        counts = Counter(k for step in self.steps for k in step)
        if any(counts[k] != (len(self.steps) if k in shared else 1) for k in fields):
            raise ValueError("Every mutable field must occur exactly once; no dropped or repeated writes")
        return self


def single_field_splits(parent: ToolProcedure) -> list[ToolProcedure]:
    """Enumerate both orders for EVERY mutable field; do not name a winning field.

    Only single-call parents and two-step single-field partitions are supported.
    Shared fields (e.g. identity and explicit confirmation) are adapter-owned.
    Their semantic safety cannot be inferred from JSON Schema or a field name.
    """
    parent = ToolProcedure.model_validate(parent.model_dump())
    if len(parent.steps) != 1:
        raise ValueError("This repair operator accepts a single combined call")
    mutable = set(parent.argument_fields) - set(parent.shared_fields)
    if len(mutable) < 2:
        return []
    proposals = {}
    for field in sorted(mutable):
        separate = sorted([*parent.shared_fields, field])
        remainder = sorted(set(parent.argument_fields) - {field})
        for steps in ([separate, remainder], [remainder, separate]):
            candidate = ToolProcedure.model_validate({**parent.model_dump(), "steps": steps})
            proposals[digest(candidate.model_dump())] = candidate
    return [proposals[key] for key in sorted(proposals)]


def bind_procedure(procedure: ToolProcedure, arguments: dict, *, tool: str, schema_hash: str) -> list[dict]:
    """Bind CURRENT task values only, without executing or adding permissions.

    A changed argument shape requires a new applicability decision; unknown
    fields cannot be silently dropped and missing fields cannot be filled using
    a historical entity ID. Schema/authorization validation remains mandatory
    in the product adapter before executing these data-only calls.
    """
    procedure = ToolProcedure.model_validate(procedure.model_dump())
    if procedure.tool != tool or procedure.schema_hash != schema_hash:
        raise DomainError("PROCEDURE_CONTRACT_CHANGED", "Use the pinned tool and schema or revalidate the procedure")
    if not isinstance(arguments, dict) or set(arguments) != set(procedure.argument_fields):
        raise DomainError("PROCEDURE_ARGUMENT_SHAPE_CHANGED", "Do not guess values or drop new fields")
    return [{"name": procedure.tool, "arguments": {key: deepcopy(arguments[key]) for key in step}}
            for step in procedure.steps]
