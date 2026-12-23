from copy import deepcopy
from importlib import import_module
from pathlib import Path

import pytest
from test_workflow_product import command

from cloudagent.workflow_contracts import WorkflowSeed
from cloudagent.workflow_evaluation import evaluate_workflow
from cloudagent.workflow_product import WorkflowProduct


def cases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    return import_module('build_workflow_transfer').make_cases()


def execute_witness(tmp_path, case, actions, *, change=None):
    initial = WorkflowSeed.model_validate(case['seed'])
    product = WorkflowProduct(tmp_path, initial)
    grant = product.grant('witness', True)
    revision = 0
    try:
        for action in actions:
            if 'create' in action:
                name, args = 'create', {'record': action['create']}
            elif 'update' in action:
                row = next(r for r in case['seed']['records'] if r['id'] == action['update']['id'])
                name, args = 'update', {'record': {**row, **action['update']['fields']}}
            else:
                name, args = 'delete', {'id': action['delete']}
            result = product.execute(command(product, name, {**args, 'expected_revision': revision}, grant=grant, run='witness'))
            assert result['ok'], result
            revision += 1
        if change:
            row = next(r for r in case['seed']['records'] if r['id'] == change['id'])
            assert product.execute(command(product, 'update', {'record': {**row, **change['fields']},
                'expected_revision': revision}, grant=grant, run='witness'))['ok']
            revision += 1
        task = next(r for r in case['seed']['records'] if r['id'] == case['task_id'])
        assert product.execute(command(product, 'update', {'record': {**task, 'status': 'closed_complete'},
            'expected_revision': revision}, grant=grant, run='witness'))['ok']
        return product.finish_local('witness', grant, product.generation)
    finally:
        product.close()


def test_each_independently_authored_witness_satisfies_actual_effect_evaluator(tmp_path, monkeypatch):
    public, criteria, witnesses, coverage = cases(monkeypatch)
    assert len(public) == 6 and len(coverage) == 6
    for case in public:
        result = execute_witness(tmp_path / case['id'], case, witnesses[case['id']])
        score = evaluate_workflow(case['seed'], result, criteria[case['id']])
        assert score['score'] == 1, (case['id'], score)


@pytest.mark.parametrize('family', ['problem_cleanup', 'expense_cleanup'])
def test_declared_ties_accept_alternative_roots(tmp_path, monkeypatch, family):
    public, criteria, witnesses, _ = cases(monkeypatch)
    identity = family + '-transfer-1'
    case = next(c for c in public if c['id'] == identity)
    actions = deepcopy(witnesses[identity])
    if family == 'problem_cleanup':
        actions[0] = {'update': {'id': 'r-8', 'fields': {'duplicate_of': 'r-3', 'description': 'Duplicate'}}}
    else:
        actions = [{'delete': 'x-7'} if a == {'delete': 'x-2'} else a for a in actions]
    result = execute_witness(tmp_path, case, actions)
    assert evaluate_workflow(case['seed'], result, criteria[identity])['score'] == 1


def test_partial_group_cleanup_and_wrong_current_override_are_not_success(tmp_path, monkeypatch):
    public, criteria, witnesses, _ = cases(monkeypatch)
    for identity in ['problem_cleanup-transfer-2', 'onboarding-transfer-1']:
        case = next(c for c in public if c['id'] == identity)
        actions = deepcopy(witnesses[identity])
        if identity.startswith('problem'):
            actions = actions[:2]
        else:
            actions[1]['create']['item_id'] = 'cat-pro'
        result = execute_witness(tmp_path / identity, case, actions)
        score = evaluate_workflow(case['seed'], result, criteria[identity])
        assert score['score'] == 0 and 'task_closed_before_obligations_complete' in score['issues']
