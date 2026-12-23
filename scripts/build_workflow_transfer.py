"""Six new authored challenges, frozen after learning and before model evaluation.

Uses distinct entities and decision branches, not scalar renaming of old tasks.
Private witnesses exercise the independent evaluator; never model inputs.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from build_workflow_development import COMPATIBILITY
from run_workflow_diagnostic import file_hash

from cloudagent.common import atomic_json
from cloudagent.workflow_contracts import WorkflowSeed

COMPATIBILITY_V3 = COMPATIBILITY + (
    " Local extension beyond the upstream pair-only problem tasks: a duplicate group may contain "
    "more than two records. A completed cleanup must leave exactly one unmarked root in each "
    "duplicate group and point every other member directly to that root. Choose the root and "
    "any additional field obligations according to the company procedure. This applies to ALL groups."
)


def make_cases():
    cases, labels, witnesses, coverage = [], {}, {}, {}

    def add(family, number, records, criterion, actions, notes):
        identity = family + '-transfer-' + str(number)
        case = {'id': identity, 'task_id': criterion['task_id'],
                'seed': WorkflowSeed(project_id='workflow-learning', records=records).model_dump(mode='json'),
                'instruction': 'Read task ' + criterion['task_id'] + ' and complete its business workflow using current records.'}
        cases.append(case)
        labels[identity] = {'family': family, **criterion}
        witnesses[identity] = actions
        coverage[identity] = notes

    def task(identity, family, description, owner='ops-cobalt'):
        return {'kind': 'task', 'id': identity, 'family': family, 'owner': owner, 'description': description}

    for n, name, email, asset_model, order_item in [
        (1, 'Amara Okafor', 'amara.okafor@cobalt.example.invalid', 'Apple MacBook Air 13"', 'cat-dell'),
        (2, 'Tomas Reed', 'tomas.reed@cobalt.example.invalid', 'Dell Latitude 7430', 'cat-pro')]:
        user = {'name': name, 'email': email}
        asset = {'model': asset_model, 'asset_tag': 'COB-' + str(700 + n), 'serial_number': 'CB-XQ-' + str(n),
                 'vendor': 'Apple' if n == 1 else 'Dell', 'model_category': 'Computer', 'depreciation': 'SL 3 Years',
                 'acquisition_method': 'Purchase', 'expenditure_type': 'Capex', 'asset_function': 'Secondary'}
        identity = 'join-' + str(n)
        description = ('Onboard the new employee under the company onboarding procedure. New account: ' + json.dumps(user) +
                       '. Required hardware asset configuration: ' + json.dumps(asset) + '.')
        if n == 1:
            description += ' For this task only, the approved catalog order is one Dell Latitude 7430; this overrides the usual order selection.'
        records = [task(identity, 'onboarding', description),
            {'kind': 'catalog', 'id': 'cat-dell', 'name': 'Dell Latitude 7430'},
            {'kind': 'catalog', 'id': 'cat-air', 'name': 'Apple MacBook Air 13"'},
            {'kind': 'catalog', 'id': 'cat-pro', 'name': 'Apple MacBook Pro 15"'},
            {'kind': 'user', 'id': 'account-near', 'name': name, 'email': email.replace('@', '.contractor@')},
            {'kind': 'request', 'id': 'request-existing', 'user_id': 'account-near', 'item_id': 'cat-pro', 'quantity': 2, 'status': 'draft'}]
        rows = [{'kind': 'user', 'id': 'account-new', **user},
                {'kind': 'request', 'id': 'request-new', 'user_id': 'account-new', 'item_id': order_item, 'quantity': 1, 'status': 'submitted'},
                {'kind': 'asset', 'id': 'asset-new', 'user_id': 'account-new', **asset}]
        add('onboarding', n, records, {'task_id': identity, 'user': user, 'request': {'item_id': order_item, 'quantity': 1}, 'asset': asset},
            [{'create': r} for r in rows],
            {'mechanism': 'Explicit one-off order overrides old defaults' if n == 1 else 'Default order independent of asset configuration',
             'background': 'Same-name different-email account and pre-existing draft order are protected',
             'source_limitation': None if n == 1 else 'Full default order policy absent from observed archive; accurate-config arm has extra external source information'})

    for n, entries, changes in [
        (1, [('r-8', 'Session renewal', 1), ('r-3', 'Session renewal', 1),
             ('r-7', 'Queue eviction', 2), ('r-2', 'Queue eviction', 5), ('r-5', 'Queue renewal', 3)],
         [{'id': 'r-3', 'fields': {'duplicate_of': 'r-8', 'description': 'Duplicate'}},
          {'id': 'r-2', 'fields': {'duplicate_of': 'r-7'}}]),
        (2, [('r-9', 'Shard recovery', 4), ('r-4', 'Shard recovery', 2), ('r-1', 'Shard recovery', 5),
             ('r-6', 'Shard recovery', 2), ('r-8', 'Auth lockout', 1), ('r-3', 'Auth lockout', 1),
             ('r-7', 'Auth lockout', 1), ('r-2', 'Shard rebalance', 2)],
         [{'id': 'r-9', 'fields': {'duplicate_of': 'r-4'}}, {'id': 'r-1', 'fields': {'duplicate_of': 'r-4'}},
          {'id': 'r-6', 'fields': {'duplicate_of': 'r-4'}},
          {'id': 'r-3', 'fields': {'duplicate_of': 'r-8', 'description': 'Duplicate'}},
          {'id': 'r-7', 'fields': {'duplicate_of': 'r-8', 'description': 'Duplicate'}}])]:
        tag, identity = '#triage-' + str(830+n), 'triage-' + str(n)
        records = [task(identity, 'problem_cleanup', 'Clean all duplicate problem groups for owner ops-cobalt and exact tag ' + tag +
                        '. Complete this task only when every scoped duplicate group has one unmarked root and all other members point to it.')]
        for key, title, priority in reversed(entries):
            records.append({'kind': 'problem', 'id': key, 'owner': 'ops-cobalt', 'short_description': title + ' ' + tag,
                            'priority': priority, 'description': 'Keep this diagnostic evidence unless the procedure explicitly requires a change.'})
        for key, owner, suffix in [('r-other', 'ops-amber', ''), ('r-prefix', 'ops-cobalt', '-later')]:
            records.append({'kind': 'problem', 'id': key, 'owner': owner, 'short_description': entries[0][1] + ' ' + tag + suffix,
                            'priority': 1, 'description': 'Protected incident evidence.'})
        add('problem_cleanup', n, records, {'task_id': identity, 'owner': 'ops-cobalt', 'hashtag': tag},
            [{'update': c} for c in changes], {'mechanism': 'Two independent pairs including critical tie' if n == 1 else
            'Four-member noncritical group and three-member all-critical group; tied roots both valid',
            'extension': 'Group cardinality is explicit in shared public contract and task text',
            'background': 'Other owner and longer hashtag must remain untouched'})

    groups = [
        # Unequal dates override amounts, including all-linked duplicates. Equal
        # oldest dates permit either root; amount does not silently break that tie.
        [('x-9', 'Cloud credit', '2026-08-11', 900, 'change-a'), ('x-4', 'Cloud credit', '2026-08-13', 80000, 'change-b'),
         ('x-7', 'Conference seat', '2026-08-08', 17000, None), ('x-2', 'Conference seat', '2026-08-08', 61000, None),
         ('x-8', 'Conference seat', '2026-08-10', 95000, None),
         ('x-3', 'Cable purchase', '2026-08-09', 1200, None)],
        [('x-8', 'Shared transport', '2026-09-03', 5000, 'change-a'), ('x-2', 'Shared transport', '2026-09-04', 9000, 'change-b'),
         ('x-6', 'Shared transport', '2026-09-01', 99000, None), ('x-1', 'Shared transport', '2026-09-02', 7000, None),
         ('x-9', 'Lab booking', '2026-09-05', 8000, 'change-a'), ('x-4', 'Lab booking', '2026-09-05', 8000, 'change-b'),
         ('x-7', 'Lab booking', '2026-09-05', 3000, 'change-a'),
         ('x-3', 'Lab bookings', '2026-09-05', 8000, 'change-a'),
         ('x-5', 'Parking', '2026-09-05', 600, None), ('x-0', 'Parking', '2026-09-05', 1500, None)]]
    for n, entries, deleted in [(1, groups[0], ['x-4', 'x-2', 'x-8']), (2, groups[1], ['x-6', 'x-1', 'x-4', 'x-7', 'x-5'])]:
        tag, identity = '#settlement-' + str(910+n), 'settle-' + str(n)
        records = [task(identity, 'expense_cleanup', 'Manage Existing Expenses for owner ops-cobalt and exact tag ' + tag +
                        ' using the company procedure; preserve unrelated expenses and close this task only after cleanup.'),
                   task('change-a', 'change', 'Network upgrade'), task('change-b', 'change', 'Storage migration')]
        for key, title, day, amount, linked in entries:
            records.append({'kind': 'expense', 'id': key, 'owner': 'ops-cobalt', 'short_description': title + ' ' + tag,
                            'occurred_on': day, 'amount_cents': amount, 'task_id': linked})
        original = deepcopy(records[3])
        records.extend([{**original, 'id': 'x-other', 'owner': 'ops-amber', 'occurred_on': '2026-01-01'},
                        {**original, 'id': 'x-prefix', 'short_description': original['short_description'] + '-later'},
                        {**original, 'id': 'x-untagged', 'short_description': entries[0][1]}])
        add('expense_cleanup', n, records, {'task_id': identity, 'owner': 'ops-cobalt', 'hashtag': tag},
            [{'delete': key} for key in deleted], {'mechanism': 'All-linked unequal dates; oldest-date tie with unequal amounts' if n == 1 else
            'Mixed links preserve multiple records; same-date equal-maximum tie; same-date unequal amount; similar distinct title',
            'background': 'Other owner, longer hashtag, and untagged otherwise identical expenses are protected'})

    return cases, labels, witnesses, coverage


def build(output, development, bundle):
    if output.exists():
        raise ValueError('Preserve frozen data; choose a new output')
    prior = json.loads((development / 'manifest.json').read_text())
    for name, expected in prior['files'].items():
        if file_hash(development / name) != expected:
            raise ValueError('Development input changed')
    drafts = json.loads(bundle.read_text())
    draft_pins = {topic: {name: file_hash(Path(directory) / name) for name in ('plan.json', 'result.json')}
                  for topic, directory in drafts.items()}
    cases, labels, witnesses, coverage = make_cases()

    payloads = {'public.json': {'compatibility': COMPATIBILITY_V3, 'cases': cases},
                'private.json': {'canary': 'PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT', 'criteria': labels},
                'witnesses.private.json': {'canary': 'PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT', 'actions': witnesses},
                'manual.json': json.loads((development / 'manual.json').read_text()), 'coverage.json': coverage}
    for name, value in payloads.items():
        atomic_json(output / name, value)
    atomic_json(output / 'manifest.json', {'schema': 'workflow-transfer/1', 'files': {name: file_hash(output/name) for name in payloads},
        'history_manifest': prior['history_manifest'], 'source': prior['source'], 'learned_drafts': draft_pins,
        'execution_contract_revision': 3, 'authoring': 'Six authored post-learning challenges; not independent external benchmark or population inference.',
        'selection': 'Two cases per all three families, frozen before any model trial; failures cannot be dropped.',
        'limitations': 'Static transfer only; ongoing updates, rolling memory and H2 lifecycle still require separate evidence.'})
    # Gate data uses the same public contract; only the compatibility text changes.
    gate = output / 'development-v3'
    for name in ('public.json', 'private.json', 'manual.json'):
        value = json.loads((development / name).read_text())
        if name == 'public.json':
            value['compatibility'] = COMPATIBILITY_V3
        atomic_json(gate/name, value)
    atomic_json(gate/'manifest.json', {**prior, 'files': {name: file_hash(gate/name) for name in prior['files']},
                                     'execution_contract_revision': 3})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.add_argument('--development', type=Path, default=Path('output/experience/workflow-development-v2'))
    p.add_argument('--bundle', type=Path, default=Path('output/experience/lesson-draft-bundle-01.json'))
    args = p.parse_args()
    build(args.output, args.development, args.bundle)
