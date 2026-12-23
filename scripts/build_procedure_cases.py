"""Author-built workflow cases; private labels use direct business predicates.

No imports from the policy representation/compiler. Initial set is DEVELOPMENT,
not a sealed confirmation set; retain it even if all methods tie again.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from cloudagent.common import atomic_json, digest


def facts(region, paid, gross_yuan, refund_yuan, cancelled=0):
    gross, refund = gross_yuan * 100, refund_yuan * 100
    assert 0 <= refund <= gross and paid >= 0 and cancelled >= 0
    assert (paid > 0) == (gross > 0)
    return dict(region=region, paid_count=paid, cancelled_count=cancelled,
        gross_cents=gross, refund_cents=refund, net_cents=gross-refund,
        refund_bps=refund*10000/gross if gross else None,
        cancel_bps=cancelled*10000/(paid+cancelled) if paid+cancelled else None)


def label(family, stage, f):
    # Independently authored ground truth, not executable policy DSL.
    n, r, g, c = f["paid_count"], f["refund_cents"], f["gross_cents"], f["cancelled_count"]
    region = f["region"]
    if n == 0:
        return "insufficient"
    if family == "materiality":
        if r >= 2000000:
            return "review"
        minimum = 40 if stage and region == "西部" else 20
        if n < minimum:
            return "insufficient"
        if r * 10000 >= g * 1200 and r >= 500000:
            return "review"
        if r * 10000 >= g * 800:
            return "watch"
        return "release"
    if family == "exception_priority":
        if r * 10000 > g * 2500 or r > 1500000:
            return "review"
        if stage and region == "华北" and r <= 300000:
            return "release" if n >= 10 else "watch"
        if region in {"华东", "华南"} and r <= 500000:
            return "release" if c * 10000 < (n+c) * 2000 else "watch"
        if n < 30:
            return "insufficient"
        return "review" if r * 10000 >= g * 1200 else "watch"
    if family == "capacity":
        # Amount-based overrides and OR/AND exception have different precedence.
        if r >= 1000000 and (r * 10000 >= g * 1000 or n < 15):
            return "review"
        if n < 15:
            return "insufficient"
        if stage:
            if (region == "华南" and r * 10000 < g * 500) or (region != "华南" and c == 0):
                return "release"
        else:
            if r * 10000 < g * 500 and c == 0:
                return "release"
        if c * 10000 >= (n+c) * 3000 or r * 10000 >= g * 1500:
            return "review"
        return "watch"
    raise ValueError(family)


DESCRIPTIONS = {
 "materiality": [
    "我们每周给各地区排退款复核队列，不要只按全公司比例出报告。没有付款订单就证据不足。"
    "有付款时，退款金额达到2万元必须人工复核，这条不受样本量限制；其他地区样本不到20笔先记证据不足。"
    "达到样本量后，退款率达到12%且退款金额至少5000元才人工复核；不满足双条件但退款率达到8%的持续观察，余下正常交付。",
    "西部刚上线，今后把它的样本门槛从20笔提高到40笔，其他地区还是20笔。仅调整样本门槛，"
    "不改已批准的大额退款优先复核、比例和金额的双条件及观察规则。负责人已按新门槛重审下列历史案例。"],
 "exception_priority": [
    "为控制人工复核工作量，先处理强制升级：有付款且退款率超过25%或者退款超过15000元的，一律人工复核。"
    "没付款订单的只能证据不足。对没有触发强制升级的华东、华南，退款不超过5000元是白名单："
    "取消比例低于20%正常交付，否则持续观察，白名单不受30笔门槛约束。"
    "剩下的情况付款不到30笔记证据不足，达到30笔后退款率达到12%人工复核，余下观察。",
    "增加华北的试运行白名单：退款不超过3000元时，付款至少10笔正常交付，不足10笔持续观察，"
    "不看取消比例。仍然先看原有强制升级；华东华南原白名单和其他地区30笔门槛都不变。"],
 "capacity": [
    "这期要维护结算复核队列。有付款的地区，退款达到1万元且（退款率至少10%或者付款不到15笔）直接人工复核。"
    "没有付款的记证据不足；没有触发上面优先规则但付款不到15笔的也记证据不足。"
    "对其余地区，退款率低于5%并且没有取消订单的正常交付；不满足免检条件时，"
    "取消比例达到30%或者退款率达到15%的人工复核，剩下持续观察。",
    "只替换免检规则，优先复核和证据不足判断都不动：华南只要退款率低于5%就可正常交付，即便有取消单；"
    "华南以外只要没有取消单就可正常交付，不再要求退款率低于5%。不符合免检的仍用原来的两种升级条件。"],
}

# Each row is a business counterexample, not random text or irrelevant history.
# Public examples include both valid changes and preserved obligations. Hidden
# cases vary amounts, boundary side, cohort and region, not just paraphrases.
ROWS = {
 "materiality": {
  "public": [("华东",0,0,0,3),("西部",8,100000,20000,0),("华南",19,20000,6000,0),
             ("华北",30,20000,2400,0),("华东",20,100000,12000,0),("西部",30,100000,12000,0),
             ("华南",30,100000,8000,0),("华北",30,100000,7990,0)],
  "hidden": [("西部",39,100000,12000,3),("西部",40,100000,12000,3),
             ("华东",19,100000,19999,3),("华南",5,200000,20000,5),
             ("华北",20,40000,4999,1),("华北",20,40000,5000,1),
             ("华南",40,100000,7999,10),("华东",40,100000,8001,0)]},
 "exception_priority": {
  "public": [("华东",0,0,0,5),("华东",8,20000,5000,2),("华南",8,20000,5001,0),
             ("华南",10,50000,5000,0),("西部",30,100000,12000,0),
             ("华北",10,30000,3000,8),("华北",9,30000,3000,0),
             ("华北",40,100000,15000,0)],
  "hidden": [("华东",1,10000,2500,0),("华东",1,10000,2501,0),
             ("华北",10,20000,3000,90),("华北",9,20000,3001,0),
             ("西部",29,100000,12000,0),("西部",30,100000,11999,0),
             ("华南",30,200000,15000,0),("华南",30,200000,15001,0)]},
 "capacity": {
  "public": [("西部",0,0,0,4),("华东",5,200000,10000,0),("华北",14,100000,9999,0),
             ("华东",20,100000,15000,0),("华南",20,100000,4000,20),
             ("西部",20,100000,8000,0),("华南",20,100000,5000,0),
             ("华北",20,100000,6000,20)],
  "hidden": [("华东",14,200000,10000,1),("西部",15,200000,10000,0),
             ("华南",50,200000,9999,50),("华南",50,200000,10000,50),
             ("华北",20,100000,9999,0),("华北",20,100000,10000,0),
             ("西部",20,20000,3000,0),("华南",20,20000,2999,0)]},
}


def build(directory):
    if directory.exists():
        raise ValueError("Never overwrite a dataset")
    public, private = [], {}
    for family, texts in DESCRIPTIONS.items():
        stages = []
        for stage, text in enumerate(texts):
            examples = []
            for index, row in enumerate(ROWS[family]["public"]):
                f = facts(*row)
                examples.append({"id": f"{family}_approved_{index}", "facts": f, "action": label(family,stage,f)})
            stages.append({"id": f"{family}_s{stage}", "feedback": text,
                "approved_examples": examples,
                "evidence_semantics": "Current-stage owner-approved cases; supersede earlier labels on the same IDs"})
            private[stages[-1]["id"]] = [{"id": f"{family}_private_{i}", "facts": f,
                "action": label(family,stage,f)} for i,row in enumerate(ROWS[family]["hidden"]) for f in [facts(*row)]]
        public.append({"episode":family,"stages":stages})
    atomic_json(directory / "public.json", public)
    atomic_json(directory / "private.json", private)
    atomic_json(directory / "manifest.json", {"schema":"procedure-development/1",
        "public_hash":digest(public),"private_hash":digest(private),
        "author_script_hash":digest(Path(__file__).read_text()),
        "status":"development_mechanism_diagnostic_not_final_agent_acceptance"})


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    build(p.parse_args().directory)
