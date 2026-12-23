from copy import deepcopy

import pytest
from pydantic import ValidationError

from cloudagent.common import DomainError, digest
from cloudagent.tool_procedure import ToolProcedure, bind_procedure, single_field_splits


def combined(fields=("id", "confirm", "alpha", "beta", "gamma")):
    return ToolProcedure(tool="update_record", schema_hash=digest("schema"),
        argument_fields=list(fields), shared_fields=["id", "confirm"], steps=[list(fields)])


def test_enumeration_does_not_select_a_business_field_or_store_current_values():
    parent = combined()
    proposals = single_field_splits(parent)
    assert len(proposals) == 6
    for field in ("alpha", "beta", "gamma"):
        separate = {"id", "confirm", field}
        assert any(set(p.steps[0]) == separate for p in proposals)
        assert any(set(p.steps[1]) == separate for p in proposals)
    for candidate in proposals:
        current = {"id": "new-entity", "confirm": True, "alpha": {"nested": [1]}, "beta": 2, "gamma": 3}
        original = deepcopy(current)
        calls = bind_procedure(candidate, current, tool="update_record", schema_hash=digest("schema"))
        assert all(c["arguments"]["id"] == "new-entity" for c in calls)
        assert all(c["arguments"]["confirm"] is True for c in calls)
        assert sum("alpha" in c["arguments"] for c in calls) == 1
        next(c for c in calls if "alpha" in c["arguments"])["arguments"]["alpha"]["nested"].append(2)
        assert current == original
        rebound = bind_procedure(candidate, {**current, "id": "different-entity"},
                                 tool="update_record", schema_hash=digest("schema"))
        assert all(c["arguments"]["id"] == "different-entity" for c in rebound)


@pytest.mark.parametrize("steps", [
    [["id", "confirm", "alpha"], ["id", "confirm", "beta"]],  # dropped gamma
    [["id", "confirm", "alpha"], ["id", "confirm", "alpha", "beta", "gamma"]],
    [["id", "alpha"], ["id", "confirm", "beta", "gamma"]],
    [["id", "confirm"], ["id", "confirm", "alpha", "beta", "gamma"]],
    [["id", "confirm", "alpha"], ["id", "confirm", "beta", "gamma", "other"]],
])
def test_partition_cannot_lose_duplicate_or_invent_writes(steps):
    with pytest.raises(ValidationError):
        ToolProcedure.model_validate({**combined().model_dump(), "steps": steps})


def test_binding_refuses_contract_drift_or_argument_shape_drift():
    parent = combined()
    args = dict.fromkeys(parent.argument_fields, "value")
    for changed in ({**args, "unreviewed": 1}, {k: v for k, v in args.items() if k != "beta"}):
        with pytest.raises(DomainError) as error:
            bind_procedure(parent, changed, tool=parent.tool, schema_hash=parent.schema_hash)
        assert error.value.code == "PROCEDURE_ARGUMENT_SHAPE_CHANGED"
    for tool, schema in (("delete_record", parent.schema_hash), (parent.tool, digest("new schema"))):
        with pytest.raises(DomainError) as error:
            bind_procedure(parent, args, tool=tool, schema_hash=schema)
        assert error.value.code == "PROCEDURE_CONTRACT_CHANGED"


def test_small_or_previously_split_calls_do_not_trigger_unbounded_search():
    assert single_field_splits(combined(("id", "confirm", "alpha"))) == []
    assert len(single_field_splits(combined(("id", "confirm", "alpha", "beta")))) == 2
    with pytest.raises(ValueError, match="single combined"):
        single_field_splits(single_field_splits(combined())[0])
