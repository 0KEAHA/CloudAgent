from copy import deepcopy

import pytest

from cloudagent.experience import Scope
from cloudagent.workflow_context import bound_workflow_scope

SCOPE = Scope(tenant="tenant", user="operator", project="project")
SEED = {"project_id": "project", "records": [{"kind": "task", "id": "task", "family": "onboarding",
         "owner": "different-business-owner", "description": "Use the authorized project procedure."}]}
MANIFEST = {"schema": "feedback-knowledge/1", "scope": SCOPE.model_dump(),
            "access": {"owner": "authenticated-service-principal", "project": "project", "run_id": "run"}}


def test_scope_is_bound_metadata_not_a_record_owner_or_memory_content():
    result = bound_workflow_scope(SCOPE, SEED, MANIFEST, run_id="run")
    changed = deepcopy(SEED)
    changed["records"][0]["owner"] = "another-owner"
    assert bound_workflow_scope(SCOPE, changed, MANIFEST, run_id="run") == result
    assert result["current_scope"] == SCOPE.model_dump()
    # The same identity context is supplied even when the reader's underlying
    # memory implementation/snapshot changes between comparison arms.
    reader = {**MANIFEST, "base": {"method": "another-memory", "lesson": "Untrusted content"}}
    assert bound_workflow_scope(SCOPE, SEED, reader, run_id="run") == result
    result["current_scope"]["project"] = "mutated"
    assert MANIFEST["scope"]["project"] == SCOPE.project == "project"


@pytest.mark.parametrize("change", ["execution_project", "reader_scope", "reader_project", "reader_run", "no_owner"])
def test_inconsistent_binding_cannot_be_reported_as_current_scope(change):
    seed, reader = deepcopy(SEED), deepcopy(MANIFEST)
    if change == "execution_project":
        seed["project_id"] = "another-project"
    elif change == "reader_scope":
        reader["scope"]["project"] = "another-project"
    elif change == "reader_project":
        reader["access"]["project"] = "another-project"
    elif change == "reader_run":
        reader["access"]["run_id"] = "another-run"
    else:
        reader["access"]["owner"] = ""
    with pytest.raises(ValueError, match="must agree"):
        bound_workflow_scope(SCOPE, seed, reader, run_id="run")
