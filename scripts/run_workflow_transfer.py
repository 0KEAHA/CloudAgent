"""Frozen six-arm new-input comparison; score only after all planned runs seal."""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
from pathlib import Path

from run_workflow_diagnostic import execute, file_hash, usage

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import atomic_json, canonical, digest
from cloudagent.config import initialize
from cloudagent.experience import Scope
from cloudagent.experience_model import MeteredModel
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.long_memory import EvidenceArchive
from cloudagent.memory_capsules import CapsuleStore
from cloudagent.workflow_evaluation import evaluate_workflow

METHODS = ['raw', 'summary', 'ordinary', 'governed', 'rolling', 'manual']
TITLES = {'onboarding': 'Onboarding a new user', 'problem_cleanup': 'Problem List Cleanup',
          'expense_cleanup': 'Managing Your Existing Expenses'}
CONTEXT = ('Use the deployed knowledge tools when needed. Their representations are fallible and the complete '
           'original archive is available through search_history/read_state. Historical goals, planned actions '
           'and actual outcomes are distinct evidence. Current task scope and explicit requirements apply; '
           'archive order is not an authority or calendar clock.')


def publication(spec):
    db = sqlite3.connect(Path(spec['journal']).resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try:
        records = db.execute('SELECT body,hash FROM decisions WHERE event_id=?', (spec['event_id'],)).fetchall()
        if len(records) != 1:
            raise ValueError('Publication identity is absent or ambiguous')
        record = records[0]
        decision = json.loads(record['body'])
        if digest(decision) != record['hash']:
            raise ValueError('Publication receipt changed')
        return decision
    finally:
        db.close()


def prepare_readers(args, manifest):
    config = json.loads(args.memories.read_text())
    snapshots, provenance, readers = {}, {}, {}
    for method in ('ordinary', 'governed'):
        snapshots[method], provenance[method] = {}, {}
        for topic in TITLES:
            decision = publication(config[method][topic])
            if decision['topic'] != topic:
                raise ValueError('Wrong publication topic')
            snapshots[method][topic] = decision['snapshot']
            provenance[method][topic] = decision
    rolling = json.loads(Path(config['rolling']).read_text())
    if not rolling['complete']:
        raise ValueError('Rolling construction incomplete')
    snapshots['rolling'] = {topic: rolling['snapshot'] for topic in TITLES}
    provenance['rolling'] = rolling
    for method in METHODS:
        for topic in TITLES:
            memory = None
            if method == 'summary':
                completed = json.loads((args.summary.parent/'summary.json').read_text())
                memory = CapsuleStore(args.summary, manifest['history_manifest'], readonly=True)
                if not completed['complete'] or digest(memory.snapshot()) != completed['manifest_hash']:
                    raise ValueError('Summary differs from frozen completed build')
            base = FrozenKnowledgeReader(EvidenceArchive(args.archive, manifest['history_manifest'], readonly=True), memory)
            reader = base
            if method in snapshots:
                snapshot = snapshots[method][topic]
                reader = LessonKnowledgeReader(base, snapshot, scope=Scope.model_validate(snapshot['scope']),
                    topic='all_workflows' if method == 'rolling' else topic, owner='demo-trainer')
            readers[method + '-' + topic] = reader
    return readers, snapshots, provenance


async def run(args):
    if not 1 <= args.max_new_runs <= 36:
        raise ValueError('Stage must be between 1 and 36 planned runs')
    manifest = json.loads((args.dataset/'manifest.json').read_text())
    if manifest['schema'] != 'workflow-transfer/1':
        raise ValueError('Not the frozen transfer protocol')
    for name, expected in manifest['files'].items():
        if file_hash(args.dataset/name) != expected:
            raise ValueError('Frozen input changed')
    public = json.loads((args.dataset/'public.json').read_text())
    manual = json.loads((args.dataset/'manual.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    readers, snapshots, provenance = prepare_readers(args, manifest)
    model = MeteredModel(args.output, args.env, budget=args.budget)
    settings = initialize(args.output/'service')
    app = create_app(args.output/'service/cloud', settings, model=model, readers=readers)
    cases = {c['id']: c for c in public['cases']}
    selected = set(args.case or cases)
    if not selected <= set(cases):
        raise ValueError('Unknown requested case; do not silently change the diagnostic')
    plan = [(method, case['id']) for index, case in enumerate(public['cases'])
            for method in METHODS[index % len(METHODS):] + METHODS[:index % len(METHODS)]
            if case['id'] in selected]
    sources = [*Path('src/cloudagent').glob('*.py'), Path(__file__), Path('scripts/run_workflow_diagnostic.py'),
               Path('scripts/build_workflow_transfer.py')]
    experiment = {'schema': 'workflow-transfer-comparison/1', 'dataset': manifest, 'plan': plan, 'snapshots': snapshots,
        'provenance': provenance, 'methods': METHODS, 'context_limit': 256000, 'max_calls': 32, 'max_tokens': 1600,
        'budget_usd_high': args.budget, 'source_hashes': {str(p): file_hash(p) for p in sources},
        'releases': {key: app.state.releases.resolve(key) for key in readers}, 'context': CONTEXT,
        'case_selection': sorted(selected),
        'claim': 'Authored static-transfer challenges; a selected subset is diagnostic, not held-out confirmation or H2 lifecycle.'}
    experiment_path = args.output/'experiment.json'
    if experiment_path.exists() and json.loads(experiment_path.read_text()) != json.loads(canonical(experiment)):
        raise ValueError('Frozen experiment changed; do not silently resume a different comparison')
    atomic_json(experiment_path, experiment)
    completed_file = args.output/'completed.json'
    completed = json.loads(completed_file.read_text()) if completed_file.exists() else []
    if [(r['method'], r['id']) for r in completed] != plan[:len(completed)]:
        raise ValueError('Completion journal is not a unique plan prefix')
    for row in completed:
        receipt = json.loads((args.output/row['method']/row['id']/'receipt.json').read_text())
        if digest(receipt) != row['receipt_hash']:
            raise ValueError('Completed receipt changed')
    # No untracked/ambiguous sample is automatically reissued after a crash.
    for method, identity in plan[len(completed):]:
        if (args.output/method/identity/'request.json').exists():
            raise ValueError('An untracked attempt exists: reconcile its hosted receipt before continuation')
    if app.state.store.active():
        raise ValueError('An existing hosted attempt is active; reconcile before scheduling another stage')
    try:
        from cloudagent.serving import ThreadServer

        with ThreadServer(app) as server:
            client = CloudClient(f'http://127.0.0.1:{server.port}', settings['trainer_token'])
            try:
                for method, identity in plan[len(completed):len(completed)+args.max_new_runs]:
                    case = cases[identity]
                    topic = identity.split('-transfer-')[0]
                    context = {'compatibility': public['compatibility'], 'task': case['instruction'], 'knowledge': CONTEXT,
                        'source_policy': [p for p in manual['policies'] if p['title'] == TITLES[topic]] if method == 'manual' else []}
                    receipt = await execute(app, client, model, case, context, method,
                        args.output/method/identity, 32, method + '-' + topic)
                    completed.append({'method': method, 'id': identity, 'receipt_hash': digest(receipt),
                        'call_count': receipt['call_count'], 'cost': usage(model, method + '/' + identity)})
                    atomic_json(completed_file, completed)
                    print(json.dumps({'completed': len(completed), 'planned': len(plan), 'method': method,
                        'case': identity, 'total_cost': usage(model)['usd_high']}), flush=True)
            finally:
                await client.close()
        if len(completed) == len(plan):
            # Only after every arm/case seals; no intermediate label/score feedback.
            labels = json.loads((args.dataset/'private.json').read_text())['criteria']
            results = []
            for row in completed:
                receipt = json.loads((args.output/row['method']/row['id']/'receipt.json').read_text())
                score = evaluate_workflow(cases[row['id']]['seed'], receipt['result'], labels[row['id']])
                results.append({**row, 'score': score})
            atomic_json(args.output/'results.json', results)
            atomic_json(args.output/'summary.json', {'results': results, 'cost': usage(model), 'methods': {
                m: {'success': sum(r['score']['score'] for r in results if r['method'] == m),
                    'n': sum(r['method'] == m for r in results), 'query_cost': usage(model, m + '/')}
                for m in METHODS}, 'claim': experiment['claim']})
    finally:
        atomic_json(args.output/'cost.json', usage(model))
        model.db.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--memories', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--env', type=Path, required=True)
    p.add_argument('--max-new-runs', type=int, default=6)
    p.add_argument('--budget', type=float, default=1.0)
    p.add_argument('--case', action='append', help='Explicit diagnostic subset; original case/method order is preserved')
    p.add_argument('--archive', type=Path, default=Path('output/experience/long-memory-diagnostic-01/archive.sqlite'))
    p.add_argument('--summary', type=Path, default=Path('output/experience/long-memory-capsules-256k-01/memory.sqlite'))
    asyncio.run(run(p.parse_args()))
