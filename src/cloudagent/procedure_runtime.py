"""Cloud-side deterministic execution of a learned finite procedure.

Shared by all arms; no hidden oracle, model-shaped fixture, or local cloud policy.
Coordinator still owns every command identity, grant, receipt and checkpoint.
"""
from __future__ import annotations

import json
from copy import deepcopy

from .common import DomainError, canonical, digest
from .procedure import Policy, decide
from .runtime import Proposal


class ProcedureRuntime:
    id,schema="procedure/1",1

    def initial(self,prompt,release,history=None):
        if history:
            raise DomainError("CHECKPOINT_INCOMPATIBLE","Procedure requires an explicit pinned policy")
        payload=json.loads(prompt)
        manifest=payload["manifest"]
        Policy.model_validate(manifest["policy"])
        if payload["manifest_digest"]!=digest(manifest):
            raise DomainError("MANIFEST_MISMATCH","Policy manifest digest differs")
        return {"schema":1,"input":payload,"observations":[],"calls":[]}

    def messages(self,state):
        return [{"role":"user","content":canonical(state["input"])},
                *[{"role":"tool","tool_call_id":c["id"],"content":canonical(o)}
                  for c,o in zip(state["calls"],state["observations"],strict=True)]]

    def next(self,state,release,max_tokens):
        i=len(state["observations"])
        if state["observations"] and not state["observations"][-1].get("ok"):
            return Proposal("finish",reason="invalid_action",answer="Procedure tool rejected; inspect receipt")
        if i==0:
            name,args="project_describe",{}
        elif i==1:
            name,args="change_prepare",{"title":"地区退款复核工作清单","query":{"group_by":"region","metric":"net_revenue"},
                "expected_revision":state["observations"][0]["revision"]}
        elif i==2:
            name,args="change_commit",{"plan_id":state["observations"][1]["plan_id"],
                "expected_revision":state["observations"][0]["revision"]}
        elif i==3:
            name,args="data_review",{}
        elif i==4:
            facts=state["observations"][3]
            policy=Policy.model_validate(state["input"]["manifest"]["policy"])
            name,args="report_review",{"view_id":state["observations"][2]["view_id"],
                "expected_revision":facts["revision"],"facts_digest":facts["facts_digest"],
                "policy_manifest_digest":state["input"]["manifest_digest"],
                "entries":[{"region":f["region"],"action":decide(policy,f)} for f in facts["facts"]]}
        else:
            return Proposal("finish",reason="completed",answer="复核清单已按固定流程导出。")
        return Proposal("tool",call={"id":f"procedure_{i}","type":"function",
            "function":{"name":name,"arguments":canonical(args)}})

    def accept_tool(self,state,call,result):
        # Pure replayable transition: reject wrong step identity before mutation.
        expected=self.next(state,{},0)
        if expected.kind!="tool" or expected.call!=call:
            raise DomainError("RUNTIME_STATE_MISMATCH","Procedure command changed")
        state=deepcopy(state)
        state["calls"].append(call)
        state["observations"].append(result)
        return state

    def accept_model(self,state,response):
        raise DomainError("RUNTIME_STATE_MISMATCH","Compiled procedure does not sample during delivery")
