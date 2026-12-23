import json

import pytest
from test_lesson_learning import fake_provider
from test_lesson_store import SCOPE, proposal

from cloudagent.common import DomainError, canonical, digest
from cloudagent.experience_model import MeteredModel
from cloudagent.lesson_store import LessonStore
from cloudagent.lesson_update import update_lesson


async def test_released_feedback_update_excludes_future_and_recovers_without_resampling(tmp_path, monkeypatch):
    store = LessonStore(tmp_path/'lesson.sqlite')
    old = store.append_event(SCOPE, 'past', 'expense', 'Keep task-linked lines in a mixed group.', kind='feedback')
    store.apply(SCOPE, old['id'], proposal(old), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    event = store.append_event(SCOPE, 'correction', 'expense', 'Classify the original group, not its survivors.', kind='feedback')
    store.append_event(SCOPE, 'future', 'expense', 'FUTURE_LABEL_CANARY', kind='feedback')
    candidate = {'action': 'upsert', 'duration': 'persistent', 'text': 'Classify the original group before deleting.',
                 'references': [{'source_id': event['id'], 'source_hash': digest(event['text']), 'quote': event['text'], 'public_archive': False}]}
    env = tmp_path/'.env'
    env.write_text('BASE_URL=https://api.deepseek.com\nDEEPSEEK_APIKEY=fixture-never-sent\n')
    model = MeteredModel(tmp_path/'model', env, budget=.1)
    calls = fake_provider(monkeypatch, candidate, search=False)
    parent = store.snapshot(SCOPE)
    result = await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense')
    assert result['state'] == 'drafted' and result['proposal'] == candidate
    assert len(calls) == 1 and 'FUTURE_LABEL_CANARY' not in canonical(calls)
    assert store.snapshot(SCOPE) == parent  # Drafting cannot publish by itself.
    (tmp_path/'draft/result.json').unlink()
    assert await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense') == result
    assert len(calls) == 1
    # Publish, advance again, then recover the old sampled artifact without rolling the head back.
    store.apply(SCOPE, event['id'], result['proposal'], expected_parent=result['parent_hash'], governed=False)
    newest = store.append_event(SCOPE, 'newest', 'expense', 'Another legitimate observation.', kind='feedback')
    store.apply(SCOPE, newest['id'], proposal(newest), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    advanced = store.snapshot(SCOPE)
    (tmp_path/'draft/result.json').unlink()
    assert await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense') == result
    assert len(calls) == 1 and store.snapshot(SCOPE) == advanced
    model.db.execute("UPDATE calls SET state='uncertain'")
    with pytest.raises(DomainError, match='Reconcile'):
        await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense')
    assert len(calls) == 1
    model.db.close()
    store.close()


async def test_parent_from_future_and_control_commands_cannot_be_learning_input(tmp_path):
    store = LessonStore(tmp_path/'lesson.sqlite')
    old = store.append_event(SCOPE, 'old', 'expense', 'Past feedback.', kind='feedback')
    future = store.append_event(SCOPE, 'future', 'expense', 'Future feedback.', kind='feedback')
    store.apply(SCOPE, future['id'], proposal(future), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    with pytest.raises(ValueError, match='future'):
        await update_lesson(None, store, old, tmp_path/'never', logical_topic='expense')
    control = store.append_event(SCOPE, 'withdraw', 'expense', 'Withdraw.', kind='feedback', control={'action': 'revoke'})
    with pytest.raises(ValueError, match='controls'):
        await update_lesson(None, store, control, tmp_path/'never', logical_topic='expense')
    assert not (tmp_path/'never').exists()
    store.close()


async def test_global_update_retains_all_previous_topics_and_partial_provenance_is_bounded(tmp_path, monkeypatch):
    store = LessonStore(tmp_path/'lesson.sqlite')
    old = store.append_event(SCOPE, 'past', 'all_workflows', 'Expense rule. Problem rule. Onboarding rule.', kind='feedback')
    store.apply(SCOPE, old['id'], proposal(old), expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    event = store.append_event(SCOPE, 'correction', 'all_workflows', 'New observation. ' * 1000, kind='feedback')
    candidate = {'action': 'upsert', 'duration': 'persistent', 'text': 'Keep other workflows. Update expenses.', 'references': []}
    env = tmp_path/'.env'
    env.write_text('BASE_URL=https://api.deepseek.com\nDEEPSEEK_APIKEY=fixture-never-sent\n')
    model = MeteredModel(tmp_path/'model', env, budget=.1)
    calls = fake_provider(monkeypatch, candidate, search=False)
    result = await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense', global_memory=True)
    assert result['state'] == 'drafted' and result['proposal']['text'] == candidate['text']
    assert result['citation_grounding'][0]['kind'] == 'generation-event-provenance-not-business-entailment'
    ref = result['proposal']['references'][0]
    assert ref['quote'] in event['text'] and len(ref['quote']) <= 300 and ref['source_hash'] == digest(event['text'])
    given = json.loads(calls[0]['messages'][1]['content'])
    assert 'Problem rule.' in given['existing_memory']['text'] and given['representation'] == 'global_rolling'
    model.db.close()
    store.close()


async def test_cited_excerpt_view_preserves_original_identity_and_recovery(tmp_path, monkeypatch):
    store = LessonStore(tmp_path/'lesson.sqlite')
    past = store.append_event(SCOPE, 'past', 'expense',
        'Keep task-linked lines. OMITTED_OLD_DETAIL_CANARY', kind='observation')
    earlier = proposal(past)
    earlier.references[0].quote = 'Keep task-linked lines.'
    store.apply(SCOPE, past['id'], earlier, expected_parent=digest(store.snapshot(SCOPE)), governed=False)
    event = store.append_event(SCOPE, 'new', 'expense', 'Classify before deleting.', kind='observation')
    candidate = {'action': 'upsert', 'duration': 'persistent', 'text': 'Keep linked lines; classify first.',
                 'references': [earlier.references[0].model_dump()]}
    env = tmp_path/'.env'
    env.write_text('BASE_URL=https://api.deepseek.com\nDEEPSEEK_APIKEY=fixture-never-sent\n')
    model = MeteredModel(tmp_path/'model', env, budget=.1)
    calls = fake_provider(monkeypatch, candidate, search=False)
    result = await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense',
                                 retained_source_view='cited_excerpts')
    given = json.loads(calls[0]['messages'][1]['content'])
    source = next(s for s in given['observed_sources'] if s['source_id'] == 'past')
    assert source['text'] == 'Keep task-linked lines.'
    assert source['source_hash'] == source['original_text_hash'] == digest(past['text'])
    assert 'OMITTED_OLD_DETAIL_CANARY' not in canonical(given['observed_sources'])
    receipt = store.apply(SCOPE, event['id'], result['proposal'], expected_parent=result['parent_hash'], governed=False)
    assert receipt['accepted']
    assert await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense',
                               retained_source_view='cited_excerpts') == result
    assert len(calls) == 1
    with pytest.raises(ValueError, match='plan changed'):
        await update_lesson(model, store, event, tmp_path/'draft', logical_topic='expense')
    model.db.close()
    store.close()
