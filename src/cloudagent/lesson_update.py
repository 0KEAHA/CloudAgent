"""One recoverable update from a released feedback event and retained experience.

No evaluation or future-task dependency. Ordinary/A can fork the identical draft;
rolling uses the same interface with its previous global representation.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import DomainError, atomic_json, canonical, digest
from .experience import Scope
from .lesson_grounding import ground_proposal
from .lesson_learning import recoverable_call
from .lesson_store import LessonProposal

INSTRUCTION = '''Update the assigned procedural experience using the released feedback and the prior memory.
The feedback may contain author-authorized corrections and actual PAST execution observations. Distinguish
the correction from the agent's earlier claims, planned actions and recorded effects. A successful API
call or an old final answer does not establish a correct business outcome. Do not transfer old entity IDs
into new tasks. Scope is assigned by the application; current explicit instructions always apply.
Preserve still-valid procedure, prerequisites, branches, exceptions and uncertainty. Integrate the new
feedback without erasing unrelated knowledge. Local ingestion order is the feedback clock; original
archive order is not a clock. No future task, private evaluator label or validation score is available.
Return only a JSON LessonProposal. Use persistent duration. Use upsert for a warranted updated complete
memory, ignore if the existing memory needs no change. You cannot revoke memory or create a one-run
control here: explicit user controls are handled separately for every method. Cite exact short quotes
from the provided sources. Retained memory is fallible, not independently verified business truth.
Source IDs/hashes must be copied from observed sources, not invented. References are provenance only.
'''


async def update_lesson(model, store, event: dict, output: Path, *, logical_topic: str, global_memory=False,
                        retained_source_view="full"):
    if retained_source_view not in {"full", "cited_excerpts"}:
        raise ValueError('Unknown retained source view')
    if 'control' in event:
        raise ValueError('Explicit controls are not learned guesses')
    scope = Scope.model_validate(event['scope'])
    prefix = store.event_history(scope, event['sequence'])
    if not prefix['events'] or prefix['events'][-1] != event:
        raise ValueError('Update event is not the exact released journal entry')
    plan_file = output/'plan.json'
    retained = json.loads(plan_file.read_text()) if plan_file.exists() else None
    parent = retained['parent'] if retained else store.snapshot(scope)
    published = None
    if digest(store.snapshot(scope)) != digest(parent):
        try:
            published = store.decision(scope, event['id'])
        except DomainError as error:
            raise ValueError('Parent advanced without this update being finalized; reconcile instead of resampling') from error
        if published['parent_hash'] != digest(parent):
            raise ValueError('Published update belongs to a different parent')
    if 'run_id' in parent:
        raise ValueError('Update requires a persistent parent')
    past = {e['id']: e for e in prefix['events']}
    for record in [*parent['lessons'].values(), *parent['tombstones'].values()]:
        if record['source_event'] not in past or record['source_event_hash'] != digest(past[record['source_event']]):
            raise ValueError('Parent contains a future or unverifiable publication')
    old = parent['lessons'].get(event['topic'])
    previous = {k: old[k] for k in ('text', 'references', 'action')} if old else None
    sources = {event['id']: store.source(scope, event['id'], through=event['sequence'])}
    for ref in (old or {}).get('references', []):
        source = store.source(scope, ref['source_id'], through=event['sequence'], public_archive=ref['public_archive'])
        if source['source_hash'] != ref['source_hash'] or ref['quote'] not in source['text']:
            raise ValueError('Retained citation differs from its original source')
        sources[source['source_id']] = source
    if retained_source_view == 'cited_excerpts':
        # Keep full new evidence. For older sources only resend exact passages
        # already cited by this parent, retaining the ORIGINAL source identity.
        # Publication still checks every quote against the complete source.
        for identity, source in list(sources.items()):
            if identity != event['id']:
                quotes = list(dict.fromkeys(r['quote'] for r in old['references'] if r['source_id'] == identity))
                sources[identity] = {**source, 'text': '\n\n[... omitted ...]\n\n'.join(quotes),
                    'view': 'cited-excerpts/1', 'original_text_hash': source['source_hash']}
    limits = {'words': 1800 if global_memory else 600, 'references': 24 if global_memory else 8,
              'output_tokens': 8192 if global_memory else 4096}
    body = {'messages': [{'role': 'system', 'content': INSTRUCTION + '\nJSON schema:\n' + canonical(LessonProposal.model_json_schema())},
            {'role': 'user', 'content': canonical({'logical_workflow': logical_topic, 'representation': 'global_rolling' if global_memory else 'topic_memory',
                'size_targets': limits, 'existing_memory': previous, 'released_event_source': event['id'],
                'observed_sources': list(sources.values())})}],
            'response_format': {'type': 'json_object'}, 'max_tokens': limits['output_tokens']}
    plan = {'schema': 'lesson-feedback-update/1', 'event': event, 'parent': parent, 'event_prefix_hash': digest(prefix),
            'logical_topic': logical_topic, 'global_memory': global_memory, 'body_hash': digest(body), 'model': model.model,
            'sources': sources, 'source_hashes': {name: digest((Path(__file__).parent/name).read_text()) for name in (
                'lesson_update.py', 'lesson_store.py', 'lesson_grounding.py', 'lesson_learning.py', 'experience_model.py', 'context_policy.py')}}
    if retained_source_view != 'full':
        plan['retained_source_view'] = retained_source_view
    output.mkdir(parents=True, exist_ok=True)
    if retained is not None and retained != plan:
        raise ValueError('Update plan changed; preserve the existing sample instead of resampling')
    atomic_json(plan_file, plan)
    call_id = 'update_' + digest(plan)
    response = await recoverable_call(model, body, 'update/' + ('rolling/' if global_memory else 'topic/') + event['id'], call_id)
    try:
        if response['choices'][0].get('finish_reason') == 'length':
            raise ValueError('Truncated update')
        proposal, grounding = ground_proposal(json.loads(response['choices'][0]['message']['content']),
                                             sources, allow_partial=True, fallback=event['id'])
        if proposal.action not in {'upsert', 'ignore'} or proposal.duration != 'persistent':
            raise ValueError('This learning step has no authority to issue control commands')
        result = {'state': 'drafted', 'proposal': proposal.model_dump(mode='json'), 'citation_grounding': grounding}
    except (ValueError, KeyError, TypeError) as error:
        result = {'state': 'invalid_proposal', 'error': str(error)}
    result = {'schema': 'lesson-feedback-update-result/1', 'plan_hash': digest(plan), 'event_hash': digest(event),
              'parent_hash': digest(parent), 'call_id': call_id, 'response_hash': digest(response), **result}
    if published and (result['state'] != 'drafted' or digest(result['proposal']) != published['candidate_hash']):
        raise ValueError('Final publication does not match the recovered sampled candidate')
    atomic_json(output/'result.json', result)
    return result
