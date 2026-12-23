from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .workflow_contracts import WorkflowSeed

Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,100}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Order(Contract):
    order_id: Identifier
    region: Literal["华东", "华南", "华北", "西部"]
    amount_cents: int = Field(ge=0, le=1_000_000_000)
    refund_cents: int = Field(ge=0, le=1_000_000_000)
    status: Literal["paid", "cancelled"] = "paid"

    @model_validator(mode="after")
    def refund_bound(self):
        if self.refund_cents > self.amount_cents:
            raise ValueError("refund exceeds payment")
        return self


class Query(Contract):
    group_by: Literal["region", "status"] = "region"
    metric: Literal["net_revenue", "gross_revenue", "order_count"] = "net_revenue"


class Prepare(Contract):
    title: str = Field(min_length=1, max_length=100)
    query: Query
    expected_revision: int = Field(ge=0)


class Commit(Contract):
    plan_id: Identifier
    expected_revision: int = Field(ge=0)


class Export(Contract):
    view_id: Identifier
    expected_revision: int = Field(ge=0)
    sections: list[Literal["regional_summary", "exceptions", "status_breakdown"]] | None = Field(
        default=None, min_length=2, max_length=3)

    @model_validator(mode="after")
    def report_sections(self):
        if self.sections is not None and (len(set(self.sections)) != len(self.sections)
                or not {"regional_summary", "exceptions"}.issubset(self.sections)):
            raise ValueError("A structured report requires unique summary and exceptions sections")
        return self


class ReviewEntry(Contract):
    region: Literal["华东", "华南", "华北", "西部"]
    action: Literal["release", "watch", "review", "insufficient"]


class ReviewExport(Contract):
    view_id: Identifier
    expected_revision: int = Field(ge=0)
    facts_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy_manifest_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    entries: list[ReviewEntry] = Field(min_length=1, max_length=4)


class Command(Contract):
    protocol_version: Literal["2"] = "2"
    operation_id: Identifier
    run_id: str
    generation: str
    grant_id: str
    capability: str
    args: dict = Field(default_factory=dict)
    expires_at: float

    def payload_hash(self) -> str:
        from .common import digest

        return digest(self.model_dump())


class Target(Contract):
    kind: Literal["device", "sandbox"]
    device_id: Identifier | None = None
    generation: str | None = None
    grant_id: str | None = None
    input_digest: str | None = None

    @model_validator(mode="after")
    def complete_device(self):
        if self.kind == "device" and not all([self.device_id, self.generation, self.grant_id]):
            raise ValueError("device target requires device_id, generation and grant_id")
        if self.kind == "sandbox" and any([self.device_id, self.generation, self.grant_id, self.input_digest]):
            raise ValueError("sandbox identity is allocated by the service")
        return self


class SessionRequest(Contract):
    session_id: UUID
    device_id: Identifier
    generation: Identifier
    release: str = "stable"
    title: str = Field(default="新会话", min_length=1, max_length=100)


class RunRequest(Contract):
    run_id: UUID
    idempotency_key: str = Field(min_length=1, max_length=150)
    prompt: str = Field(min_length=1, max_length=128000)
    release: str = "stable"
    profile: Literal["interactive", "training"]
    target: Target
    session_id: UUID | None = None
    binding_id: str | None = None
    orders: list[Order] | None = Field(default=None, min_length=1, max_length=5000)
    workflow_seed: WorkflowSeed | None = None
    max_calls: int = Field(default=12, ge=1, le=64)
    max_tokens: int = Field(default=1024, ge=32, le=8192)
    queue_seconds: int = Field(default=60, ge=1, le=3600)
    execution_seconds: int = Field(default=180, ge=1, le=3600)

    @model_validator(mode="after")
    def profile_target(self):
        if self.profile == "interactive" and self.target.kind != "device":
            raise ValueError("interactive uses an authorized device")
        if self.profile == "training" and self.target.kind == "device" and not self.target.input_digest:
            raise ValueError("training devices require an initial input digest")
        if self.profile == "interactive" and (self.orders is not None or self.binding_id is not None
                                              or self.workflow_seed is not None):
            raise ValueError("interactive data stays local and model binding is service-owned")
        if self.profile == "training" and self.session_id is not None:
            raise ValueError("training attempts cannot inherit an interactive conversation")
        if self.profile == "training" and not self.binding_id:
            raise ValueError("training requires an episode-specific model binding")
        if self.orders is not None and len({o.order_id for o in self.orders}) != len(self.orders):
            raise ValueError("duplicate order_id")
        if self.orders is not None and self.workflow_seed is not None:
            raise ValueError("Choose one product input schema")
        return self


class BindingRequest(Contract):
    endpoint: str = Field(max_length=2000)
    token: str = Field(min_length=16, max_length=4000)
    model: str = Field(min_length=1, max_length=200)
    policy_epoch: str = Field(min_length=1, max_length=100)
    ttl_seconds: int = Field(default=600, ge=30, le=7200)


DEFAULT_ORDERS = [
    Order(order_id="o1", region="华东", amount_cents=120000, refund_cents=10000),
    Order(order_id="o2", region="华东", amount_cents=50000, refund_cents=0),
    Order(order_id="o3", region="华南", amount_cents=90000, refund_cents=20000),
    Order(order_id="o4", region="华南", amount_cents=80000, refund_cents=0, status="cancelled"),
    Order(order_id="o5", region="华北", amount_cents=110000, refund_cents=0),
    Order(order_id="o6", region="西部", amount_cents=70000, refund_cents=5000),
]

DEFAULT_PROMPT = "按公司的净收入定义，按地区汇总订单，保存分析视图并导出报告，不上传订单明细。"
