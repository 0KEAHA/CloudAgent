"""Business discrimination checks, not just schema acceptance."""
import copy
import runpy
from pathlib import Path

from cloudagent.procedure import Policy, decide, explain

ROOT=Path(__file__).parents[1]
CASES=runpy.run_path(str(ROOT/"scripts/build_procedure_cases.py"))
MANUAL=runpy.run_path(str(ROOT/"scripts/procedure_manual.py"))["manual_policy"]


def test_manual_policy_matches_independent_business_truth_for_all_authored_cases():
    for family,groups in CASES["ROWS"].items():
        for stage in (0,1):
            policy=Policy.model_validate(MANUAL(family,stage))
            for raw in groups["public"]+groups["hidden"]:
                facts=CASES["facts"](*raw)
                assert decide(policy,facts)==CASES["label"](family,stage,facts),(family,stage,facts)


def test_diagnostic_distinguishes_real_business_faults_and_explains_them():
    cases=[]
    unit=MANUAL("materiality",1)
    unit["branches"][1]["any_of"][0][0]["value"]=20000
    cases.append(("currency_unit", "materiality",1,unit))
    priority=MANUAL("materiality",1)
    priority["branches"][1],priority["branches"][2]=priority["branches"][2],priority["branches"][1]
    cases.append(("materiality_override_lost","materiality",1,priority))
    scope=MANUAL("materiality",1)
    scope["branches"][2]["any_of"][0].pop(0)
    cases.append(("regional_change_applied_globally","materiality",1,scope))
    boundary=MANUAL("exception_priority",0)
    boundary["branches"][1]["any_of"][0][0]["op"]="ge"
    cases.append(("strict_boundary","exception_priority",0,boundary))
    conjunction=MANUAL("capacity",0)
    conjunction["branches"][1]["any_of"]=[[p] for p in copy.deepcopy(conjunction["branches"][1]["any_of"][0])]
    cases.append(("and_changed_to_or","capacity",0,conjunction))
    for name,family,stage,mutant in cases:
        rows=CASES["ROWS"][family]
        wrong=[]
        for raw in rows["public"]+rows["hidden"]:
            facts=CASES["facts"](*raw)
            if decide(Policy.model_validate(mutant),facts)!=CASES["label"](family,stage,facts):
                wrong.append(facts)
        assert wrong,name
        trace=explain(Policy.model_validate(mutant),wrong[0])
        assert trace["evaluated"] and "actual_value" in trace["evaluated"][0]["conditions"][0][0]
