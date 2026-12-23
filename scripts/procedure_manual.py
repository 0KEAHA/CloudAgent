"""Author-maintained configuration upper bound. No measured human time claim.

Kept separate from direct-predicate ground truth in build_procedure_cases.py.
"""
from __future__ import annotations


def p(field, op, value):
    return {"field":field,"op":op,"value":value}


def branch(reason, action, *groups):
    return {"reason":reason,"action":action,"any_of":[list(group) for group in groups]}


def manual_policy(family,stage):
    b=[branch("无付款证据","insufficient",[p("paid_count","eq",0)])]
    if family=="materiality":
        b.append(branch("重大退款优先","review",[p("refund_cents","ge",2000000)]))
        if stage:
            b.append(branch("西部新项目样本门槛","insufficient",
                [p("region","eq","西部"),p("paid_count","lt",40)]))
        b.extend([
            branch("普通样本门槛","insufficient",[p("paid_count","lt",20)]),
            branch("双重实质性标准","review",[p("refund_bps","ge",1200),p("refund_cents","ge",500000)]),
            branch("趋势观察","watch",[p("refund_bps","ge",800)])])
        return {"branches":b,"default":"release"}
    if family=="exception_priority":
        b.append(branch("硬性升级优先","review",[p("refund_bps","gt",2500)],[p("refund_cents","gt",1500000)]))
        if stage:
            b.extend([
                branch("华北白名单可交付","release",[p("region","eq","华北"),p("refund_cents","le",300000),p("paid_count","ge",10)]),
                branch("华北白名单观察","watch",[p("region","eq","华北"),p("refund_cents","le",300000)])])
        for region in ("华东","华南"):
            b.extend([
                branch("原白名单可交付","release",[p("region","eq",region),p("refund_cents","le",500000),p("cancel_bps","lt",2000)]),
                branch("原白名单观察","watch",[p("region","eq",region),p("refund_cents","le",500000)])])
        b.extend([branch("非白名单样本门槛","insufficient",[p("paid_count","lt",30)]),
                  branch("非白名单退款比例","review",[p("refund_bps","ge",1200)])])
        return {"branches":b,"default":"watch"}
    if family=="capacity":
        b.extend([
            branch("优先复核","review",[p("refund_cents","ge",1000000),p("refund_bps","ge",1000)],
                   [p("refund_cents","ge",1000000),p("paid_count","lt",15)]),
            branch("常规证据不足","insufficient",[p("paid_count","lt",15)])])
        b.append(branch("分区免检","release",[p("region","eq","华南"),p("refund_bps","lt",500)],
            [p("region","ne","华南"),p("cancelled_count","eq",0)]) if stage else
            branch("原免检","release",[p("refund_bps","lt",500),p("cancelled_count","eq",0)]))
        b.append(branch("其余升级","review",[p("cancel_bps","ge",3000)],[p("refund_bps","ge",1500)]))
        return {"branches":b,"default":"watch"}
    raise ValueError(family)
