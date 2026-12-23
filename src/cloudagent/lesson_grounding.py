"""Resolve citation metadata against supplied observations, never repair prose.

Application-owned source namespaces/hashes are not tasks for the language model.
An exact quote misplaced within the same observed document may be rebound; no
unseen source, new quotation, cross-document guess, or semantic edit is allowed.
"""
from copy import deepcopy

from .lesson_store import LessonProposal


def ground_proposal(value, sources, groups=None, *, allow_partial=False, fallback=None):
    if allow_partial:
        resolved, references, records = deepcopy(value), [], []
        for index, ref in enumerate(value.get('references', [])):
            try:
                grounded, changes = ground_proposal({**value, 'references': [ref]}, sources, groups)
                references.extend(r.model_dump() for r in grounded.references)
                records.extend({**change, 'index': index} for change in changes)
            except ValueError as error:
                records.append({'index': index, 'supplied': ref, 'rejected': True, 'reason': str(error)})
        if not references and fallback is not None:
            source = sources[fallback]
            references = [{'source_id': fallback, 'source_hash': source['source_hash'],
                           'public_archive': source['public_archive'], 'quote': source['text'][:300]}]
            records.append({'fallback': fallback, 'kind': 'generation-event-provenance-not-business-entailment'})
        resolved['references'] = references
        return LessonProposal.model_validate(resolved), records
    resolved = deepcopy(value)
    repairs = []
    groups = groups or {}
    for index, ref in enumerate(resolved.get('references', [])):
        identity, quote = ref.get('source_id'), ref.get('quote')
        if identity not in sources or not isinstance(quote, str) or not quote:
            raise ValueError('Citation must name an actually observed source and nonempty quote')
        source = sources[identity]
        alternatives = []
        if quote not in source['text']:
            group = groups.get(identity)
            alternatives = sorted(key for key, item in sources.items()
                                  if group is not None and groups.get(key) == group and quote in item['text'])
            if not alternatives:
                raise ValueError('Quote absent from the named source and its observed document')
            identity = alternatives[0]
            source = sources[identity]
        grounded = {**ref, 'source_id': identity, 'source_hash': source['source_hash'],
                    'public_archive': source['public_archive']}
        if grounded != ref:
            repairs.append({'index': index, 'supplied': deepcopy(ref), 'grounded': grounded,
                            'same_document_alternatives': alternatives})
        resolved['references'][index] = grounded
    return LessonProposal.model_validate(resolved), repairs
