"""Local work-record schemas. These encode data integrity, never the task answer."""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

RecordId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,100}$")]
Text = Annotated[str, StringConstraints(min_length=1, max_length=1000)]
Kind = Literal["user", "catalog", "request", "asset", "task", "problem", "expense"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Record(Schema):
    id: RecordId


class User(Record):
    kind: Literal["user"] = "user"
    name: Text
    email: Text


class CatalogItem(Record):
    kind: Literal["catalog"] = "catalog"
    name: Text


class ItemRequest(Record):
    kind: Literal["request"] = "request"
    item_id: RecordId
    user_id: RecordId
    quantity: int = Field(strict=True, ge=1, le=1000)
    status: Literal["draft", "submitted", "cancelled"] = "draft"


class Asset(Record):
    kind: Literal["asset"] = "asset"
    user_id: RecordId
    model: Text
    asset_tag: Text
    serial_number: Text
    vendor: Text
    model_category: Text
    depreciation: Text
    acquisition_method: Text
    expenditure_type: Text
    asset_function: Text


class Task(Record):
    kind: Literal["task"] = "task"
    owner: RecordId
    family: Literal["onboarding", "problem_cleanup", "expense_cleanup", "change"]
    description: str = Field(min_length=1, max_length=8000)
    status: Literal["open", "in_progress", "closed_complete", "closed_incomplete"] = "open"


class Problem(Record):
    kind: Literal["problem"] = "problem"
    owner: RecordId
    short_description: Text
    priority: int = Field(strict=True, ge=1, le=5)
    description: str = Field(default="", max_length=8000)
    duplicate_of: RecordId | None = Field(default=None, description="Setting this reference marks this record as "
                                        "a duplicate of the target. The record still exists; there is no separate mark action.")


class Expense(Record):
    kind: Literal["expense"] = "expense"
    owner: RecordId
    short_description: Text
    amount_cents: int = Field(strict=True, ge=0, le=1_000_000_000)
    occurred_on: date
    task_id: RecordId | None = None


WorkRecord = Annotated[User | CatalogItem | ItemRequest | Asset | Task | Problem | Expense,
                       Field(discriminator="kind")]


def validate_records(records):
    """Foreign keys, unique identities and acyclic links, without cleanup policy."""
    by_id = {r.id: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate record id")
    unique = set()
    for r in records:
        refs = []
        if isinstance(r, ItemRequest):
            refs.extend([(r.item_id, "catalog"), (r.user_id, "user")])
        if isinstance(r, Asset):
            refs.append((r.user_id, "user"))
        if isinstance(r, Expense) and r.task_id:
            refs.append((r.task_id, "task"))
        if isinstance(r, Problem) and r.duplicate_of:
            refs.append((r.duplicate_of, "problem"))
        for key, kind in refs:
            if key == r.id or key not in by_id or by_id[key].kind != kind:
                raise ValueError("Invalid record reference")
        field = "email" if isinstance(r, User) else "asset_tag" if isinstance(r, Asset) else None
        if field:
            key = (r.kind, str(getattr(r, field)).casefold())
            if key in unique:
                raise ValueError("Duplicate business identity")
            unique.add(key)
        if isinstance(r, Problem):
            visited, current = set(), r
            while current.duplicate_of:
                if current.id in visited:
                    raise ValueError("Cyclic duplicate relation")
                visited.add(current.id)
                current = by_id.get(current.duplicate_of)
                if not isinstance(current, Problem):
                    raise ValueError("Invalid duplicate target")


class WorkflowSeed(Schema):
    schema_version: Literal["workflow/1"] = "workflow/1"
    project_id: RecordId
    records: list[WorkRecord] = Field(max_length=1000)

    @model_validator(mode="after")
    def consistent(self):
        validate_records(self.records)
        return self


class ReadRecord(Schema):
    id: RecordId


class QueryRecords(Schema):
    kind: Kind
    offset: int = Field(default=0, strict=True, ge=0)
    limit: int = Field(default=50, strict=True, ge=1, le=100)


class WriteRecord(Schema):
    record: WorkRecord
    expected_revision: int = Field(strict=True, ge=0, description="Global PROJECT revision, not per record or table. "
                                  "Every successful create/update/delete increments it by one, including earlier calls in a batch.")


class DeleteRecord(ReadRecord):
    expected_revision: int = Field(strict=True, ge=0, description="Global PROJECT revision, not per record or table. "
                                  "Every successful create/update/delete increments it by one, including earlier calls in a batch.")


def workflow_tools():
    entries = [
        ("workflow_query", "List current local records by kind with pagination; returns revision. "
         "This does not select the right business actions or scope for your task.", QueryRecords),
        ("workflow_read", "Read one current local record and revision.", ReadRecord),
        ("workflow_create", "Create one record at current revision; validates references and identities, "
         "not task completion. Requires local write grant.", WriteRecord),
        ("workflow_update", "Replace one existing record, retaining id/kind. Checks integrity, "
         "not the business policy or whether closing a task is correct.", WriteRecord),
        ("workflow_delete", "Delete one record at current revision; rejects broken references. "
         "Does not choose which expense or problem should be kept.", DeleteRecord),
    ]
    return [{"type": "function", "function": {"name": name, "description": description,
             "parameters": schema.model_json_schema()}} for name, description, schema in entries]
