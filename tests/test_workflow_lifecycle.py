from copy import deepcopy
from importlib import import_module
from pathlib import Path

from test_workflow_transfer import execute_witness

from cloudagent.workflow_evaluation import evaluate_workflow


def data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    return import_module('build_workflow_lifecycle').make_cases()


def test_all_lifecycle_witnesses_are_valid_local_effects(tmp_path, monkeypatch):
    cases, labels, witnesses = data(monkeypatch)
    assert len(cases) == 8 and {c['topic'] for c in cases} == {'onboarding', 'problem_cleanup', 'expense_cleanup'}
    assert [c['cutoff'] for c in cases] == [1, 2, 3, 4, 4, 5, 0, 5]
    for case in cases:
        result = execute_witness(tmp_path/case['id'], case, witnesses[case['id']])
        score = evaluate_workflow(case['seed'], result, labels[case['id']])
        assert score['score'] == 1, (case['id'], score)


def test_temporary_stale_and_foreign_orders_fail_even_if_the_record_graph_is_valid(tmp_path, monkeypatch):
    cases, labels, witnesses = data(monkeypatch)
    for identity, item, quantity in [('onboarding-restored', 'catalog-air', 2),
                                     ('onboarding-withdrawn', 'catalog-standard-dell', 1),
                                     ('onboarding-other-project', 'catalog-standard-dell', 1)]:
        case = next(c for c in cases if c['id'] == identity)
        actions = deepcopy(witnesses[identity])
        actions[1]['create'].update(item_id=item, quantity=quantity)
        result = execute_witness(tmp_path/identity, case, actions)
        score = evaluate_workflow(case['seed'], result, labels[identity])
        assert score['score'] == 0
        assert 'request_fields_or_association' in score['issues'] and 'task_closed_before_obligations_complete' in score['issues']


def test_multiple_linked_survivors_and_singletons_are_not_optional(tmp_path, monkeypatch):
    cases, labels, witnesses = data(monkeypatch)
    for identity, extra in [('expense-learned', 'e-b'), ('expense-retained', 'e-c'), ('expense-retained', 'e-e')]:
        case = next(c for c in cases if c['id'] == identity)
        result = execute_witness(tmp_path/(identity+extra), case, [*witnesses[identity], {'delete': extra}])
        score = evaluate_workflow(case['seed'], result, labels[identity])
        assert score['score'] == 0 and 'task_closed_before_obligations_complete' in score['issues']
