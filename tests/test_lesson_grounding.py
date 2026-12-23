import pytest

from cloudagent.common import digest
from cloudagent.lesson_grounding import ground_proposal


def test_grounding_repairs_only_metadata_within_observed_document():
    sources = {key: {'text': text, 'source_hash': digest(text), 'public_archive': True}
               for key, text in [('a-0', 'Open the task.'), ('a-1', 'Close only after completion.'),
                                 ('b-0', 'A different task rule.') ]}
    value = {'action': 'upsert', 'duration': 'persistent', 'text': 'A possibly wrong semantic claim remains unchanged.',
             'references': [{'source_id': 'a-0', 'source_hash': '0'*64, 'quote': 'Close only after completion.'}]}
    actual, repairs = ground_proposal(value, sources, {'a-0': 'document-a', 'a-1': 'document-a', 'b-0': 'document-b'})
    assert actual.text == value['text'] and actual.references[0].source_id == 'a-1'
    assert actual.references[0].public_archive and len(repairs) == 1
    value['references'][0]['quote'] = 'A different task rule.'
    with pytest.raises(ValueError, match='observed document'):
        ground_proposal(value, sources, {'a-0': 'document-a', 'a-1': 'document-a', 'b-0': 'document-b'})
    value['references'][0]['source_id'] = 'unseen'
    with pytest.raises(ValueError, match='actually observed'):
        ground_proposal(value, sources)


def test_partial_reference_mode_does_not_publish_bad_citations_or_edit_prose():
    sources = {'known': {'text': 'Observed policy.', 'source_hash': digest('Observed policy.'), 'public_archive': True}}
    value = {'action': 'upsert', 'duration': 'persistent', 'text': 'Model prose may be fallible.', 'references': [
        {'source_id': 'known', 'source_hash': digest('Observed policy.'), 'quote': 'Observed policy.'},
        {'source_id': 'unseen', 'source_hash': '0'*64, 'quote': 'Invented evidence.'}]}
    proposal, audit = ground_proposal(value, sources, allow_partial=True)
    assert proposal.text == value['text'] and len(proposal.references) == 1
    assert any(row.get('rejected') and row['supplied']['source_id'] == 'unseen' for row in audit)
