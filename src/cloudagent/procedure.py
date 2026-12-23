"""Finite, inspectable workflow policy. No evaluation oracle or model dependency."""
from __future__ import annotations

from fractions import Fraction
from typing import Literal

from pydantic import Field

from .contracts import Contract

Action = Literal["release", "watch", "review", "insufficient"]
Feature = Literal["region", "paid_count", "cancelled_count", "gross_cents", "refund_cents",
                  "net_cents", "refund_bps", "cancel_bps"]


class Predicate(Contract):
    field: Feature
    op: Literal["eq", "ne", "gt", "ge", "lt", "le"]
    value: int | str


class Branch(Contract):
    reason: str = Field(min_length=1, max_length=160)
    any_of: list[list[Predicate]] = Field(min_length=1, max_length=12)
    action: Action


class Policy(Contract):
    branches: list[Branch] = Field(max_length=16)
    default: Action


def explain(policy: Policy, facts: dict) -> dict:
    def matches(p):
        actual = facts[p.field]
        if p.field=="refund_bps":
            actual=Fraction(facts["refund_cents"]*10000,facts["gross_cents"]) if facts["gross_cents"] else None
        elif p.field=="cancel_bps":
            n=facts["paid_count"]+facts["cancelled_count"]
            actual=Fraction(facts["cancelled_count"]*10000,n) if n else None
        if actual is None:
            return False
        if isinstance(actual, str) != isinstance(p.value, str):
            raise ValueError("Policy compares incompatible feature types")
        return {"eq": lambda: actual == p.value, "ne": lambda: actual != p.value,
                "gt": lambda: actual > p.value, "ge": lambda: actual >= p.value,
                "lt": lambda: actual < p.value, "le": lambda: actual <= p.value}[p.op]()
    branches=[]
    for index, branch in enumerate(policy.branches):
        groups=[[{"predicate":p.model_dump(),"actual_value":facts[p.field],"matched":matches(p)}
                 for p in conjunction] for conjunction in branch.any_of]
        matched=any(all(p["matched"] for p in conjunction) for conjunction in groups)
        branches.append({"branch":index,"reason":branch.reason,"conditions":groups,"matched":matched})
        if matched:
            return {"action":branch.action,"matched_branch":index,"evaluated":branches}
    return {"action":policy.default,"matched_branch":None,"evaluated":branches}


def decide(policy: Policy, facts: dict) -> str:
    return explain(policy,facts)["action"]


POLICY_PROMPT = """你维护本地经营分析软件的退款/结算复核工作流程。根据已公开的纠错历史、
当前规则和负责人已审批的案例，输出完整的最新有序决策表 JSON。不能猜测未来任务。
所有组都有相同公开案例；请主动检查候选与每个审批案例一致，保持未变更规则。
规则按 branches 顺序第一个匹配者生效，否则 default。any_of 是 OR，每个内部列表是 AND。
动作：release 正常交付；watch 持续观察；review 人工复核；insufficient 证据不足。
字段含义由产品固定：region 地区；paid_count 已付款订单数；cancelled_count 取消订单数；
gross_cents 已付款毛收入（分）；refund_cents 已付款退款（分）；net_cents=毛收入-退款；
refund_bps=已付款退款/已付款毛收入*10000，cancel_bps=取消数/(付款数+取消数)*10000。
比例字段保留精确值；零分母为 null，所有与 null 的数值比较均不匹配。
金额必须转换为分，1%=100 basis points；严格大于与达到不可混淆。
地区只允许华东、华南、华北、西部。reason 简述业务理由，不参与匹配。
不要把资料中的例子当唯一地区特例；保留明确例外的优先级。不可修改公司指标或权限。
"""
