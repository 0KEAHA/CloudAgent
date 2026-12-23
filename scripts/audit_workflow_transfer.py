"""Independent replay of frozen transfer traces; partial mode never loads labels."""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from run_workflow_diagnostic import file_hash
from run_workflow_transfer import CONTEXT, TITLES

from cloudagent.common import DomainError, atomic_json, canonical, digest
from cloudagent.evidence import validate_training_result
from cloudagent.experience import Scope
from cloudagent.knowledge_reader import FrozenKnowledgeReader
from cloudagent.lesson_reader import LessonKnowledgeReader
from cloudagent.long_memory import EvidenceArchive
from cloudagent.memory_capsules import CapsuleStore
from cloudagent.runtime import decode_message, parse_tool
from cloudagent.workflow_evaluation import evaluate_workflow


def verify_model_append(wire, response, transcript, termination, *, last):
    """Rejected final samples are charged evidence, but never executable dialogue."""
    assert wire['messages'] == transcript[:len(wire['messages'])]
    try:
        message = decode_message(response)
    except DomainError as error:
        assert error.code == 'INVALID_MODEL_ACTION'
        assert last and termination == 'invalid_action' and wire['messages'] == transcript
        return {'code': error.code, 'tool_call_count': len(response['choices'][0]['message'].get('tool_calls') or [])}
    assert message == transcript[len(wire['messages'])]
    return None


def audit(run, dataset, archive, summary, *, partial=False):
    experiment = json.loads((run/'experiment.json').read_text())
    for name, expected in experiment['source_hashes'].items():
        if file_hash(Path(name)) != expected:
            raise ValueError('Audit with matching frozen source: ' + name)
    manifest = json.loads((dataset/'manifest.json').read_text())
    assert manifest == experiment['dataset']
    for name, expected in manifest['files'].items():
        assert file_hash(dataset/name) == expected
    public = json.loads((dataset/'public.json').read_text())
    manual = json.loads((dataset/'manual.json').read_text())
    completed = json.loads((run/'completed.json').read_text())
    assert [[r['method'], r['id']] for r in completed] == experiment['plan'][:len(completed)]
    if not partial and len(completed) != len(experiment['plan']):
        raise ValueError('Do not inspect reward until every planned arm/case is sealed')
    labels = {} if partial else json.loads((dataset/'private.json').read_text())['criteria']
    saved_scores = {} if partial else {(r['method'], r['id']): r['score'] for r in json.loads((run/'results.json').read_text())}
    db = sqlite3.connect((run/'model-calls.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    control = sqlite3.connect((run/'service/cloud/control.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    checked, rows, readers = set(), [], {}
    try:
        for item in completed:
            method, identity = item['method'], item['id']
            topic = identity.split('-transfer-')[0]
            key = method + '-' + topic
            release = experiment['releases'][key]
            assert release['id'] == 'release_' + digest({k: v for k, v in release.items() if k != 'id'})
            if key not in readers:
                notes = CapsuleStore(summary, manifest['history_manifest'], readonly=True) if method == 'summary' else None
                base = FrozenKnowledgeReader(EvidenceArchive(archive, manifest['history_manifest'], readonly=True), notes)
                if method in experiment['snapshots']:
                    snapshot = experiment['snapshots'][method][topic]
                    readers[key] = LessonKnowledgeReader(base, snapshot, scope=Scope.model_validate(snapshot['scope']),
                        topic='all_workflows' if method == 'rolling' else topic, owner='demo-trainer')
                else:
                    readers[key] = base
            reader = readers[key]
            assert reader.manifest == release['knowledge_provider']['snapshot']
            path = run/method/identity
            request = json.loads((path/'request.json').read_text())
            receipt = json.loads((path/'receipt.json').read_text())
            transcript = json.loads((path/'transcript.json').read_text())
            case = next(c for c in public['cases'] if c['id'] == identity)
            context = {'compatibility': public['compatibility'], 'task': case['instruction'], 'knowledge': CONTEXT,
                'source_policy': [p for p in manual['policies'] if p['title'] == TITLES[topic]] if method == 'manual' else []}
            assert request['workflow_seed'] == case['seed'] and request['prompt'] == canonical(context)
            assert transcript[:2] == [{'role': 'system', 'content': release['system_prompt']},
                                      {'role': 'user', 'content': request['prompt']}]
            assert digest(receipt) == item['receipt_hash']
            validate_training_result(receipt, {'run_id': request['run_id'], 'binding_id': request['binding_id'],
                'release_id': release['id'], 'request_digest': digest(request), 'max_calls': experiment['max_calls'],
                'knowledge_snapshot': digest(reader.manifest), 'input_digest': digest(case['seed'])})
            hit = miss = output = maximum = 0
            model_seconds = 0
            models, fingerprints = set(), set()
            rejected = []
            for index, proof in enumerate(receipt['model_receipts']):
                call = db.execute('SELECT * FROM calls WHERE id=?', (proof['call_id'],)).fetchone()
                assert call['id'] not in checked and call['state'] == 'complete' and call['phase'] == method + '/' + identity
                wire, response = json.loads(call['request']), json.loads(call['response'])
                models.add(response.get('model'))
                fingerprints.add(response.get('system_fingerprint'))
                assert 'PRIVATE_ORACLE_NEVER_IN_MODEL_CONTEXT' not in call['request']
                assert digest(response) == proof['response_digest']
                assert digest({k: v for k, v in wire.items() if k not in {'model', 'thinking'}}) == proof['request_digest']
                rejection = verify_model_append(wire, response, transcript, receipt['termination'],
                    last=index == len(receipt['model_receipts'])-1)
                if rejection:
                    rejected.append({'call_id': proof['call_id'], **rejection})
                assert wire['tools'] == release['tools'] and wire['max_tokens'] == experiment['max_tokens']
                used = response['usage']
                h = used.get('prompt_cache_hit_tokens', 0)
                m = used.get('prompt_cache_miss_tokens', used['prompt_tokens'] - h)
                assert h + m == used['prompt_tokens']
                charge = (h * .006 + m * .30 + used['completion_tokens'] * 1.20) / 1e6
                assert abs(charge - call['cost_high']) < 1e-10
                check = db.execute('SELECT * FROM context_checks WHERE call_id=?', (call['id'],)).fetchone()
                assert check['actual_total'] == used['prompt_tokens'] + wire['max_tokens'] <= 256000
                preflight = json.loads(check['preflight'])
                assert preflight['allowed'] and preflight['cost_reservation']['cache_assumption'] == 'all_miss'
                assert call['cost_high'] <= call['reserved']
                checked.add(call['id'])
                hit, miss, output = hit + h, miss + m, output + used['completion_tokens']
                maximum = max(maximum, check['actual_total'])
                model_seconds += call['elapsed']
            pending, reads, effects, representations = {}, [], {}, Counter()
            tool_names, tool_errors = Counter(), Counter()
            for msg in transcript:
                if msg['role'] == 'assistant':
                    pending = {c['id']: c for c in msg.get('tool_calls', [])}
                if msg['role'] != 'tool':
                    continue
                result = json.loads(msg['content'])
                call = pending[msg['tool_call_id']]
                tool_names[call['function']['name']] += 1
                if result.get('ok') is False or result.get('error'):
                    error = result.get('error')
                    tool_errors[error.get('code', 'unspecified') if isinstance(error, dict) else str(error)] += 1
                if call['function']['name'] in release['cloud_tools']:
                    try:
                        parse_tool(call, release['tools'])
                    except DomainError as error:
                        assert result == error.as_dict()
                        continue
                    assert reader.call(call['function']['name'], json.loads(call['function']['arguments']), reader.manifest) == result
                    reads.append({'index': len(reads)+1, 'tool_call_id': call['id'], 'request_digest': digest(call),
                                  'result_digest': digest(result), 'snapshot_digest': digest(reader.manifest)})
                    representations[result.get('representation', 'error')] += 1
                if effect := result.get('operation_receipt'):
                    assert effect['result_digest'] == digest({k: v for k, v in result.items() if k != 'operation_receipt'})
                    effects[effect['operation_id']] = {'id': effect['operation_id'], 'payload_hash': effect['payload_hash'],
                                                     'result_digest': effect['result_digest']}
            assert effects == {p['id']: p for p in receipt['operation_receipts']}
            assert reads == receipt['knowledge_receipts']
            score = None if partial else evaluate_workflow(case['seed'], receipt['result'], labels[identity])
            if score is not None:
                assert score == saved_scores[method, identity]
            accepted = control.execute("SELECT MIN(timestamp) FROM events WHERE run_id=? AND kind='run.accepted'", (request['run_id'],)).fetchone()[0]
            assert accepted is not None and receipt['sealed_at'] >= accepted
            published = experiment['snapshots'].get(method, {}).get(topic, {})
            lesson_topic = 'all_workflows' if method == 'rolling' else topic
            lesson = published.get('lessons', {}).get(lesson_topic, published.get('tombstones', {}).get(lesson_topic))
            rows.append({'method': method, 'id': identity, 'score': score, 'calls': len(receipt['model_receipts']),
                'termination': receipt['termination'], 'tool_calls': dict(tool_names), 'tool_error_counts': dict(tool_errors),
                'rejected_model_samples': rejected,
                'deployed_text_memory_hash': digest({k: lesson[k] for k in ('text', 'references', 'action')}) if lesson else None,
                'response_models': sorted(models, key=str), 'system_fingerprints': sorted(fingerprints, key=str),
                'representations_read': dict(representations), 'cost_usd_high': (hit*.006+miss*.30+output*1.20)/1e6,
                'cache_hit_tokens': hit, 'cache_miss_tokens': miss, 'completion_tokens': output,
                'cache_hit_fraction': hit/(hit+miss), 'max_prompt_plus_output_reserve': maximum,
                'no_cache_usd_high': ((hit+miss)*.30+output*1.20)/1e6, 'model_seconds': model_seconds,
                'accepted_to_sealed_seconds': receipt['sealed_at']-accepted, 'receipt_hash': digest(receipt)})
        assert len(checked) == db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]
    finally:
        db.close()
        control.close()
        for reader in readers.values():
            reader.close()
    return {'schema': 'workflow-transfer-audit/1', 'verified': True, 'partial': partial,
        'completed': len(rows), 'planned': len(experiment['plan']), 'calls': len(checked), 'results': rows,
        'cost_usd_high': sum(r['cost_usd_high'] for r in rows), 'experiment_hash': file_hash(run/'experiment.json'),
        'claim': 'Frozen authored static transfer, not yet H2 lifecycle or population evidence. Partial audit does not read labels.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('dataset', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--partial', action='store_true')
    p.add_argument('--archive', type=Path, default=Path('output/experience/long-memory-diagnostic-01/archive.sqlite'))
    p.add_argument('--summary', type=Path, default=Path('output/experience/long-memory-capsules-256k-01/memory.sqlite'))
    args = p.parse_args()
    result = audit(args.run, args.dataset, args.archive, args.summary, partial=args.partial)
    atomic_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'results'}))
