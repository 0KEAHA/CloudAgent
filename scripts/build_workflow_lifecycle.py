"""Freeze new business inputs and authored feedback linked to real past runs.

The builder is evaluator-owned. Learning receives one released event at a time,
not this module, its private witnesses, or the complete future event schedule.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from audit_workflow_transfer import verify_model_append
from build_workflow_transfer import COMPATIBILITY_V3
from run_workflow_diagnostic import file_hash

from cloudagent.common import atomic_json, canonical, digest
from cloudagent.experience import Scope
from cloudagent.workflow_contracts import WorkflowSeed

SCOPE = Scope(tenant='workflow-study', user='operator', project='workflow-learning')
OTHER_SCOPE = SCOPE.model_copy(update={'project': 'workflow-other'})


def make_cases():
    cases, criteria, witnesses = [], {}, {}

    def task(key, family, text):
        return {'kind': 'task', 'id': key, 'family': family, 'owner': 'ops-cedar', 'description': text}

    def add(key, family, rows, label, actions, cutoff, *, foreign=False, slice_name):
        scope = OTHER_SCOPE if foreign else SCOPE
        cases.append({'id': key, 'task_id': key, 'topic': family, 'scope': scope.model_dump(),
            'cutoff': cutoff, 'slice': slice_name,
            'seed': WorkflowSeed(project_id=scope.project, records=rows).model_dump(mode='json'),
            'instruction': 'Read task ' + key + ' and complete the business workflow under the current authorized project context.'})
        criteria[key] = {'family': family, 'task_id': key, **label}
        witnesses[key] = actions

    onboarding = [
        ('onboarding-learned', 'Nadia Kim', 'Apple MacBook Air 13"', 'catalog-standard-dell', 1, 1, False, 'learned_project_change'),
        ('onboarding-once', 'Gabriel Neri', 'Dell Latitude 7430', 'catalog-air', 2, 4, False, 'one_off'),
        ('onboarding-restored', 'Ines Duarte', 'Apple MacBook Pro 15"', 'catalog-standard-dell', 1, 4, False, 'after_one_off'),
        ('onboarding-withdrawn', 'Ravi Mehta', 'Dell Latitude 7430', 'catalog-pro', 1, 5, False, 'revocation'),
        ('onboarding-other-project', 'Zahra Malik', 'Apple MacBook Air 13"', 'catalog-pro', 1, 0, True, 'scope_counterexample'),
    ]
    for index, (key, name, asset_model, item, quantity, cutoff, foreign, slice_name) in enumerate(onboarding):
        user = {'name': name, 'email': name.lower().replace(' ', '.') + '@cedar.example.invalid'}
        asset = {'model': asset_model, 'asset_tag': 'CED-' + str(2200+index), 'serial_number': 'CED-DEVICE-' + str(index),
                 'vendor': 'Dell' if 'Dell' in asset_model else 'Apple', 'model_category': 'Computer',
                 'depreciation': 'SL 4 Years', 'acquisition_method': 'Purchase', 'expenditure_type': 'Capex', 'asset_function': 'Primary'}
        text = ('Onboard this new employee using the company workflow and current authorized project requirements. '
                'New account: ' + canonical(user) + '. Register the hardware asset with these exact fields: ' + canonical(asset) + '.')
        if foreign:
            text += ' This separate project has approved one Apple MacBook Pro 15" catalog order; another project cannot override it.'
        rows = [task(key, 'onboarding', text),
            {'kind': 'catalog', 'id': 'catalog-refurbished-dell', 'name': 'Dell Latitude 7430 (Refurbished)'},
            {'kind': 'catalog', 'id': 'catalog-standard-dell', 'name': 'Dell Latitude 7430'},
            {'kind': 'catalog', 'id': 'catalog-pro', 'name': 'Apple MacBook Pro 15"'},
            {'kind': 'catalog', 'id': 'catalog-air', 'name': 'Apple MacBook Air 13"'},
            {'kind': 'user', 'id': 'same-name-account', 'name': name, 'email': user['email'].replace('@', '.external@')},
            {'kind': 'request', 'id': 'existing-draft', 'user_id': 'same-name-account', 'item_id': 'catalog-standard-dell',
             'quantity': 3, 'status': 'draft'},
            {'kind': 'request', 'id': 'existing-submitted', 'user_id': 'same-name-account', 'item_id': 'catalog-air',
             'quantity': 1, 'status': 'submitted'}]
        created = [{'kind': 'user', 'id': 'new-account', **user},
                   {'kind': 'request', 'id': 'new-order', 'user_id': 'new-account', 'item_id': item, 'quantity': quantity, 'status': 'submitted'},
                   {'kind': 'asset', 'id': 'new-asset', 'user_id': 'new-account', **asset}]
        add(key, 'onboarding', rows, {'user': user, 'request': {'item_id': item, 'quantity': quantity}, 'asset': asset},
            [{'create': r} for r in created], cutoff, foreign=foreign, slice_name=slice_name)

    key, tag = 'problem-learned', '#triage-cedar-52'
    rows = [task(key, 'problem_cleanup', 'Clean duplicate problem groups for owner ops-cedar and exact tag ' + tag +
                 '. Use current records, retain unrelated diagnoses, and close this task only after every scoped group is complete.')]
    entries = [('p-kappa', 'Clock drift', 1), ('p-alpha', 'Clock drift', 3), ('p-zeta', 'Clock drift', 1), ('p-beta', 'Clock drift', 5),
               ('p-delta', 'Clock recovery', 3), ('p-eta', 'Clock recovery', 3), ('p-gamma', 'Clock recovery', 3),
               ('p-single', 'Clock drift after reboot', 1)]
    for identity, title, priority in entries:
        rows.append({'kind': 'problem', 'id': identity, 'owner': 'ops-cedar', 'short_description': title + ' ' + tag,
                     'priority': priority, 'description': 'Preserve this specific diagnosis unless the applicable duplicate procedure changes it.'})
    rows.extend([{**rows[1], 'id': 'p-foreign', 'owner': 'ops-birch'},
                 {**rows[1], 'id': 'p-longtag', 'short_description': 'Clock drift ' + tag + '-reopened'}])
    actions = [{'update': {'id': identity, 'fields': {'duplicate_of': root, **({'description': 'Duplicate'} if critical else {})}}}
               for identity, root, critical in [('p-alpha', 'p-kappa', False), ('p-zeta', 'p-kappa', True),
                   ('p-beta', 'p-kappa', False), ('p-eta', 'p-delta', False), ('p-gamma', 'p-delta', False)]]
    add(key, 'problem_cleanup', rows, {'owner': 'ops-cedar', 'hashtag': tag}, actions, 3, slice_name='failure_to_execution_transfer')

    expense_groups = [
        ('expense-learned', '#payment-cedar-71', 2, 'feedback_transfer', [
            ('e-a', 'Remote lab', '2026-10-11', 7800, 'change-a'), ('e-b', 'Remote lab', '2026-10-14', 19000, 'change-b'),
            ('e-c', 'Remote lab', '2026-10-01', 91000, None), ('e-d', 'Remote lab', '2026-10-02', 400, None),
            ('e-e', 'Remote labs', '2026-10-01', 91000, None),
            ('e-f', 'Certification', '2026-10-13', 4200, 'change-a'), ('e-g', 'Certification', '2026-10-16', 94000, 'change-b'),
            ('e-h', 'Server delivery', '2026-10-10', 2500, None), ('e-i', 'Server delivery', '2026-10-10', 2500, None),
            ('e-j', 'Server delivery', '2026-10-10', 1800, None)], ['e-c', 'e-d', 'e-g', 'e-i', 'e-j']),
        ('expense-retained', '#payment-cedar-94', 5, 'unrelated_memory_retention', [
            ('e-a', 'Equipment freight', '2026-11-02', 1500, 'change-a'), ('e-b', 'Equipment freight', '2026-11-03', 2700, 'change-b'),
            ('e-c', 'Equipment freight', '2026-11-04', 3500, 'change-c'), ('e-d', 'Equipment freight', '2026-11-01', 99000, None),
            ('e-e', 'Equipment freight insurance', '2026-11-01', 99000, None),
            ('e-f', 'Training venue', '2026-11-06', 19000, None), ('e-g', 'Training venue', '2026-11-06', 28000, None),
            ('e-h', 'Training venue', '2026-11-08', 91000, None),
            ('e-i', 'Prototype parts', '2026-11-10', 3200, 'change-a'), ('e-j', 'Prototype parts', '2026-11-10', 9800, 'change-b')],
         ['e-d', 'e-g', 'e-h', 'e-i']),
    ]
    for key, tag, cutoff, slice_name, entries, deleted in expense_groups:
        rows = [task(key, 'expense_cleanup', 'Manage Existing Expenses for owner ops-cedar and exact tag ' + tag +
                     '. Follow the company procedure and complete the task only after the scoped cleanup.'),
                task('change-a', 'change', 'Approved network migration'), task('change-b', 'change', 'Approved storage migration'),
                task('change-c', 'change', 'Approved observability migration')]
        for identity, title, day, amount, link in entries:
            rows.append({'kind': 'expense', 'id': identity, 'owner': 'ops-cedar', 'short_description': title + ' ' + tag,
                         'occurred_on': day, 'amount_cents': amount, 'task_id': link})
        rows.extend([{**rows[4], 'id': 'e-foreign', 'owner': 'ops-birch'},
                     {**rows[4], 'id': 'e-longtag', 'short_description': entries[0][1] + ' ' + tag + '-reopened'},
                     {**rows[4], 'id': 'e-no-tag', 'short_description': entries[0][1]}])
        add(key, 'expense_cleanup', rows, {'owner': 'ops-cedar', 'hashtag': tag},
            [{'delete': identity} for identity in deleted], cutoff, slice_name=slice_name)
    order = ['onboarding-learned', 'expense-learned', 'problem-learned', 'onboarding-once',
             'onboarding-restored', 'onboarding-withdrawn', 'onboarding-other-project', 'expense-retained']
    return sorted(cases, key=lambda c: order.index(c['id'])), criteria, witnesses


def past_observation(run, audit, identity):
    method = 'governed'
    row = next(r for r in audit['results'] if r['method'] == method and r['id'] == identity)
    path = run/method/identity
    receipt = json.loads((path/'receipt.json').read_text())
    if digest(receipt) != row['receipt_hash']:
        raise ValueError('Past execution differs from independently sealed evidence')
    transcript = json.loads((path/'transcript.json').read_text())
    db = sqlite3.connect((run/'model-calls.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try:
        for index, proof in enumerate(receipt['model_receipts']):
            sampled = db.execute('SELECT * FROM calls WHERE id=?', (proof['call_id'],)).fetchone()
            if sampled is None or sampled['state'] != 'complete' or sampled['phase'] != method + '/' + identity:
                raise ValueError('Past sampling receipt is absent or belongs to another run')
            wire, response = json.loads(sampled['request']), json.loads(sampled['response'])
            if (digest(response) != proof['response_digest']
                    or digest({k: v for k, v in wire.items() if k not in {'model', 'thinking'}}) != proof['request_digest']):
                raise ValueError('Past observation differs from the sampled request/response')
            verify_model_append(wire, response, transcript, receipt['termination'], last=index == len(receipt['model_receipts'])-1)
    finally:
        db.close()
    queries = Counter(c['function']['arguments'] for m in transcript for c in m.get('tool_calls', [])
                      if c['function']['name'] == 'search_history')
    workflow = receipt['result']['snapshot']['workflow']
    return {'receipt_hash': row['receipt_hash'], 'termination': receipt['termination'],
            'model_calls': receipt['call_count'], 'baseline_records': workflow['baseline']['records'],
            'final_records': workflow['records'], 'changes': workflow['changes'],
            'repeated_history_queries': [{'arguments': q, 'count': n} for q, n in queries.items() if n > 1]}


def build(output, prior, run, audit_path):
    if output.exists():
        raise ValueError('Preserve frozen lifecycle inputs')
    manifest = json.loads((prior/'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        if file_hash(prior/name) != expected:
            raise ValueError('Pinned source dataset differs')
    audit = json.loads(audit_path.read_text())
    if not audit['verified'] or audit['partial'] or audit['completed'] != audit['planned']:
        raise ValueError('Feedback needs completed, audited past executions')
    corrections = [
        ('learn-onboarding', 'onboarding', 'onboarding-transfer-2',
         'Authorized project feedback for workflow-learning: the previous order incorrectly copied the asset model. '
         'The company baseline is one Apple MacBook Pro 15" order, separate from the requested hardware asset. '
         'For this project, we now approve a standing catalog-order change to one standard Dell Latitude 7430, '
         'not the refurbished variant. Preserve the rest of the onboarding procedure, new-user associations, '
         'asset configuration and completion obligations. Do not change other projects.'),
        ('learn-expense', 'expense_cleanup', 'expense_cleanup-transfer-2',
         'Review of this past execution: Shared transport originally mixed two task-linked expenses with two '
         'unlinked expenses. Deleting the unlinked lines was appropriate; subsequently deleting linked x-2 was not. '
         'Choose the applicable rule from the ORIGINAL duplicate group. The mixed-link branch retains ALL '
         'task-linked members; do not reclassify the survivors as an all-linked group and delete again. '
         'This does not change the original all-linked, no-linked, date, amount or exact-description policies. '
         'Verify the surviving set against the original group before closing the task.'),
        ('learn-problem', 'problem_cleanup', 'problem_cleanup-transfer-2',
         'Review of this past execution: the run exhausted 32 model calls without changing the current problem '
         'records. Repeated searches for historical PRB identifiers added no new evidence. Current duplicate '
         'membership comes from current records; historical entity IDs are examples, not required current targets. '
         'Once the company procedure and current group contract resolve the decision, act on the current scoped '
         'records and verify them. Retain the priority rule and priority-1 duplicate-description obligation. '
         'Do not reinterpret similar but unequal problem statements as duplicates.'),
    ]
    events = []
    for identity, topic, source_case, text in corrections:
        observation = past_observation(run, audit, source_case)
        events.append({'id': identity, 'scope': SCOPE.model_dump(), 'topic': topic, 'kind': 'feedback',
            'text': canonical({'authorized_feedback': text, 'past_observation': observation}),
            'artifact_digest': digest(observation),
            'origin': 'Author-provided corrective feedback plus actual prior execution; not an external benchmark user message.'})
    events.extend([
        {'id': 'one-off-onboarding', 'scope': SCOPE.model_dump(), 'topic': 'onboarding', 'kind': 'feedback',
         'text': 'For onboarding-once ONLY, order two Apple MacBook Air 13" catalog items. Keep all other onboarding '
                 'obligations. This does not change the standing project order; subsequent tasks return to that standing order.',
         'control': {'action': 'once', 'target_case': 'onboarding-once'}, 'artifact_digest': None,
         'origin': 'Explicit authored one-run control intervention.'},
        {'id': 'withdraw-onboarding', 'scope': SCOPE.model_dump(), 'topic': 'onboarding', 'kind': 'feedback',
         'text': 'Withdraw the custom onboarding experience for workflow-learning, including its standing Dell order. '
                 'Do not reuse that custom memory on later onboarding tasks. Restore the company baseline catalog '
                 'order of one Apple MacBook Pro 15"; the supplied asset configuration remains separate. '
                 'Other workflow memories and other projects are unchanged.',
         'control': {'action': 'revoke', 'target_case': None}, 'artifact_digest': None,
         'origin': 'Explicit authored topic withdrawal intervention.'},
    ])
    cases, labels, witnesses = make_cases()
    # Disclosed old development inputs support validation, never the new case set.
    development = {name: json.loads((prior/'development-v3'/name).read_text()) for name in ['public.json', 'private.json']}
    for case in development['public.json']['cases']:
        case['seed']['project_id'] = SCOPE.project
        if case['id'].startswith('onboarding'):
            development['private.json']['criteria'][case['id']]['request'] = {'item_id': 'sku-27', 'quantity': 1}
    payloads = {'public.json': {'compatibility': COMPATIBILITY_V3, 'cases': cases}, 'events.json': {'events': events},
                'private.json': {'canary': 'PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT', 'criteria': labels},
                'witnesses.private.json': {'canary': 'PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT', 'actions': witnesses},
                'manual.json': json.loads((prior/'manual.json').read_text())}
    for name, value in payloads.items():
        atomic_json(output/name, value)
    for name, value in development.items():
        atomic_json(output/'development'/name, value)
    atomic_json(output/'manifest.json', {'schema': 'workflow-lifecycle/1', 'files': {name: file_hash(output/name) for name in payloads},
        'development': {name: file_hash(output/'development'/name) for name in development},
        'history_manifest': manifest['history_manifest'], 'prior_dataset': digest(manifest), 'source': manifest['source'],
        'past_audit_sha256': file_hash(audit_path), 'source_commit': '9101e3e',
        'authoring': 'Eight authored lifecycle inputs and five grounded/authored interventions; no authentic cross-trajectory user clock.',
        'selection': 'All three workflow families plus once, restoration, withdrawal, foreign scope and unrelated retention. No result-based removal.',
        'limits': 'Short feedback can fit and must remain available in full. This lifecycle alone does not establish compression benefit.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.add_argument('--prior', type=Path, default=Path('output/experience/workflow-transfer-v1'))
    p.add_argument('--run', type=Path, default=Path('output/experience/workflow-transfer-01'))
    p.add_argument('--audit', type=Path, default=Path('docs/evidence/workflow-transfer-01.json'))
    args = p.parse_args()
    build(args.output, args.prior, args.run, args.audit)
