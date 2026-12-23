import json

import pytest
from test_lesson_store import SCOPE, EmptySource, event, proposal

from cloudagent.common import DomainError, canonical, digest
from cloudagent.lesson_collection import LessonCollectionReader
from cloudagent.lesson_deployment import LessonReleaseSource
from cloudagent.lesson_store import LessonStore
from cloudagent.runtime import QueueRuntime, Releases, TranscriptRuntime


def put(store, identity, topic, observation, **changes):
    source = event(store, identity, observation[:2000], topic=topic)
    candidate = proposal(source, text=changes.pop('text', observation)).model_copy(update=changes)
    return store.apply(SCOPE, identity, candidate, expected_parent=digest(store.snapshot(SCOPE)), governed=False)


def test_pages_discover_topics_then_read_exact_provenance(tmp_path):
    store = LessonStore(tmp_path/'memory.sqlite')
    for i in range(4):
        put(store, f'e{i}', f'topic{i}', f'Mapping diagnostic {i}; preserve actual failures.')
    reader = LessonCollectionReader(EmptySource(), store.snapshot(SCOPE), scope=SCOPE, owner='owner', page_size=2,
                                    prefetch_record_bytes=0)
    first = reader.call('search_knowledge', {'query': 'Mapping'}, reader.manifest)
    second = reader.call('search_experience', {'query': 'Mapping', 'offset': first['next_offset'], 'limit': 2}, reader.manifest)
    topics = [r['topic'] for r in first['matches']+second['matches']]
    assert len(set(topics)) == 4 and second['next_offset'] is None
    for row in first['matches']+second['matches']:
        full = reader.call('read_experience', {'topic': row['topic'], 'page': 0}, reader.manifest)
        value = json.loads(full['text'])
        assert full['record_hash'] == row['record_hash']
        assert value['lesson']['references'][0]['quote'] == value['lesson']['text']
        assert 'validation_id' not in canonical(value) and 'admission' not in canonical(value)
    assert reader.call('search_knowledge', {'query': 'completely_unmatched'}, reader.manifest)['representation'] == 'original'
    assert not reader.call('search_experience', {'query': 'Mapping', 'limit': True}, reader.manifest)['ok']
    reader.close()
    store.close()


def test_scope_allowlist_revocation_and_large_record_pagination(tmp_path):
    store = LessonStore(tmp_path/'memory.sqlite')
    put(store, 'a', 'allowed', 'Mapping '+('long evidence ' * 2000))
    put(store, 'b', 'excluded', 'SECRET_OTHER_TOPIC')
    snapshot = store.snapshot(SCOPE)
    reader = LessonCollectionReader(EmptySource(), snapshot, scope=SCOPE, owner='owner', topics=['allowed'])
    assert not reader.call('read_experience', {'topic': 'excluded', 'page': 0}, reader.manifest)['ok']
    assert reader.call('search_experience', {'query': 'SECRET_OTHER_TOPIC'}, reader.manifest)['matches'] == []
    parts, page = [], 0
    while True:
        result = reader.call('read_experience', {'topic': 'allowed', 'page': page}, reader.manifest)
        assert len(result['text']) <= 8000
        parts.append(result['text'])
        if result['next_page'] is None:
            break
        page = result['next_page']
    assert json.loads(''.join(parts))['lesson']['text'] == snapshot['lessons']['allowed']['text']
    put(store, 'revoke', 'allowed', 'Withdraw the Mapping procedure.', action='revoke', text='')
    latest = LessonCollectionReader(EmptySource(), store.snapshot(SCOPE), scope=SCOPE, owner='owner', topics=['allowed'])
    assert latest.call('search_experience', {'query': 'Mapping'}, latest.manifest)['matches'] == []
    assert json.loads(latest.call('read_experience', {'topic': 'allowed', 'page': 0}, latest.manifest)['text'])['revoked']
    assert reader.call('search_experience', {'query': 'Mapping'}, reader.manifest)['matches']
    with pytest.raises(ValueError, match='scope'):
        LessonCollectionReader(EmptySource(), snapshot, scope=SCOPE.model_copy(update={'user': 'foreign'}), owner='owner')
    with pytest.raises(DomainError, match='changed'):
        reader.call('search_experience', {'query': 'Mapping'}, latest.manifest)
    reader.close()
    latest.close()
    store.close()


def test_small_collection_is_not_silently_cut_to_top_k_and_large_one_can_page(tmp_path):
    store = LessonStore(tmp_path/'memory.sqlite')
    for i in range(5):
        put(store, f'small{i}', f'card{i}', f'Reusable recipe number {i}.')
    small = LessonCollectionReader(EmptySource(), store.snapshot(SCOPE), scope=SCOPE, owner='owner')
    result = small.call('search_knowledge', {'query': 'unmatched words'}, small.manifest)
    assert result['complete'] and len(result['matches']) == 5
    assert result['lexically_matched_topics'] == []
    assert all('record' in r and r['record']['lesson']['references'] for r in result['matches'])
    bounded = LessonCollectionReader(EmptySource(), store.snapshot(SCOPE), scope=SCOPE, owner='owner',
                                     prefetch_record_bytes=100, page_size=2)
    page = bounded.call('search_knowledge', {'query': 'Reusable recipe'}, bounded.manifest)
    assert len(page['matches']) == 2 and page['next_offset'] == 2 and not page.get('complete')
    small.close()
    bounded.close()
    store.close()


def test_collection_deployment_restores_old_view_and_rejects_mode_change(tmp_path):
    store = LessonStore(tmp_path/'memory.sqlite')
    put(store, 'first', 'mapping', 'Mapping default procedure.')
    args = dict(scope=SCOPE, topic='repair_collection', owner='owner', environment_hash=digest('environment'), reader_mode='collection')
    source = LessonReleaseSource(tmp_path/'deployment', store, EmptySource, **args)
    old_key, old = source.current()
    put(store, 'second', 'types', 'Null type procedure.')
    new_key, new = source.current()
    assert old_key != new_key
    assert old.call('search_experience', {'query': 'Null'}, old.manifest)['matches'] == []
    assert new.call('search_experience', {'query': 'Null'}, new.manifest)['matches'][0]['topic'] == 'types'
    expected = {old_key: old.manifest, new_key: new.manifest}
    old.close()
    new.close()
    source.close()
    restarted = LessonReleaseSource(tmp_path/'deployment', store, EmptySource, **args)
    for key, reader in restarted.restore():
        assert reader.manifest == expected[key]
        reader.close()
    with pytest.raises(DomainError, match='changed authority'):
        LessonReleaseSource(tmp_path/'deployment', store, EmptySource, **{**args, 'reader_mode': 'single'})
    restarted.close()
    store.close()


@pytest.mark.parametrize('runtime_type', [QueueRuntime, TranscriptRuntime])
def test_collection_prefetch_uses_current_task_and_is_replayed_as_a_read(tmp_path, runtime_type):
    store = LessonStore(tmp_path/'memory.sqlite')
    put(store, 'first', 'mapping', 'Mapping default procedure.')
    put(store, 'second', 'nulls', 'Null mapping values must not silently pass validation.')
    reader = LessonCollectionReader(EmptySource(), store.snapshot(SCOPE), scope=SCOPE, owner='owner')
    releases = Releases()
    release = releases.register_reader('collection', reader, prefetch=True)
    assert release['knowledge_prefetch'] == {'name': 'search_knowledge', 'query_source': 'current_prompt'}
    runtime = runtime_type()
    state = runtime.initial('Null mapping values', release)
    call = runtime.next(state, release, 1000).call
    assert json.loads(call['function']['arguments']) == {'query': 'Null mapping values'}
    result = reader.call(call['function']['name'], json.loads(call['function']['arguments']), reader.manifest)
    assert result['matches'][0]['topic'] == 'nulls'
    next_state = runtime.accept_tool(state, call, result)
    assert runtime.next(next_state, release, 1000).kind == 'model'
    assert runtime.next(state, release, 1000).call == call  # Original checkpoint still has the same pending read.
    reader.close()
    store.close()
