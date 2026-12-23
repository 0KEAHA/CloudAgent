from copy import deepcopy

import pytest

from cloudagent.common import DomainError, canonical, digest
from cloudagent.experience import Scope
from cloudagent.feedback_reader import FeedbackKnowledgeReader
from cloudagent.knowledge_reader import authorize_knowledge
from cloudagent.lesson_store import LessonStore


class Base:
    tools = []
    manifest = {"schema": "fixture-source/1"}

    def call(self, name, args, expected):
        assert expected == self.manifest
        return {"ok": True, "representation": "original", "text": "Original policy."}

    def close(self):
        pass


def test_prefix_is_stable_after_restart_future_append_and_foreign_feedback(tmp_path):
    scope = Scope(tenant='org', user='operator', project='alpha')
    foreign = scope.model_copy(update={'project': 'beta'})
    path = tmp_path/'events.sqlite'
    store = LessonStore(path)
    first = store.append_event(scope, 'first', 'expense', 'Inspect the original group before deleting.', kind='feedback')
    prefix = store.event_history(scope, 1)
    reader = FeedbackKnowledgeReader(Base(), prefix, scope=scope, owner='trainer')
    snapshot = reader.manifest
    store.append_event(scope, 'future', 'expense', 'FUTURE_POLICY_CANARY', kind='feedback')
    store.append_event(foreign, 'foreign', 'expense', 'FOREIGN_POLICY_CANARY', kind='feedback')
    store.close()
    store = LessonStore(path)
    assert store.event_history(scope, 1) == prefix
    assert store.source(scope, 'first', through=1)['source_hash'] == digest(first['text'])
    assert 'CANARY' not in canonical(reader.call('read_feedback', {}, snapshot))
    assert reader.call('read_feedback', {'through': 2}, snapshot)['error']['code'] == 'INVALID_FEEDBACK_QUERY'
    with pytest.raises(DomainError, match='later'):
        store.source(scope, 'future', through=1)
    with pytest.raises(DomainError, match='foreign'):
        store.source(scope, 'foreign', through=2)
    with pytest.raises(DomainError, match='future'):
        store.event_history(scope, 3)
    # The wrapper must authorize the private event prefix even when the underlying archive is public.
    release = {'knowledge_provider': {'snapshot': snapshot}}
    request = {'run_id': 'r', 'target': {'kind': 'sandbox'}, 'workflow_seed': {'project_id': 'beta'}}
    with pytest.raises(DomainError) as denied:
        authorize_knowledge(release, 'trainer', request)
    assert denied.value.code == 'KNOWLEDGE_ACCESS_DENIED'
    request['workflow_seed']['project_id'] = 'alpha'
    authorize_knowledge(release, 'trainer', request)
    store.close()


def test_frozen_reader_rejects_tampering_and_wider_outer_authority(tmp_path):
    scope = Scope(tenant='org', user='operator', project='alpha')
    store = LessonStore(tmp_path/'events.sqlite')
    store.append_event(scope, 'one', 'problem', 'Retain singleton records.', kind='feedback')
    prefix = store.event_history(scope, 1)
    reader = FeedbackKnowledgeReader(Base(), prefix, scope=scope, owner='trainer')
    prefix['events'][0]['text'] = 'Caller mutation must not alter the installed reader.'
    assert reader.call('read_feedback', {}, reader.manifest)['prefix']['events'][0]['text'] == 'Retain singleton records.'
    reader._prefix['events'][0]['text'] = 'Tampered internal data'
    with pytest.raises(DomainError, match='differs'):
        reader.call('read_feedback', {}, reader.manifest)
    base = Base()
    base.manifest = {'access': {'owner': 'trainer', 'project': 'alpha', 'run_id': 'pinned-run', 'generation': None}}
    with pytest.raises(ValueError, match='widen'):
        FeedbackKnowledgeReader(base, store.event_history(scope, 1), scope=scope, owner='trainer')
    broken = deepcopy(store.event_history(scope, 1))
    broken['events'][0]['sequence'] = 2
    with pytest.raises(ValueError, match='ordered'):
        FeedbackKnowledgeReader(Base(), broken, scope=scope, owner='trainer')
    store.db.execute("UPDATE events SET body=?", (canonical({**broken['events'][0], 'sequence': 1, 'text': 'Corrupt'}),))
    with pytest.raises(DomainError, match='hash'):
        store.event_history(scope, 1)
    store.close()


def test_once_is_bound_to_one_run_and_revocation_suppresses_only_its_topic(tmp_path):
    class Memory(Base):
        manifest = {'schema': 'fixture-summary/1'}

        def call(self, name, args, expected):
            assert expected == self.manifest
            if name == 'search_knowledge':
                return {'ok': True, 'representation': 'summary', 'text': 'Onboarding custom order; unrelated expense procedure.'}
            assert name == 'search_history'
            return {'ok': True, 'representation': 'original', 'text': 'Original company policy.'}

    scope = Scope(tenant='org', user='operator', project='alpha')
    store = LessonStore(tmp_path/'events.sqlite')
    store.append_event(scope, 'one-off', 'onboarding', 'Only this case orders two Air laptops.', kind='feedback',
                       control={'action': 'once', 'target_case': 'case-special'})
    before = store.event_history(scope, 1)
    special = FeedbackKnowledgeReader(Memory(), before, scope=scope, owner='trainer', topic='onboarding',
                                      case_id='case-special', run_id='run-special')
    following = FeedbackKnowledgeReader(Memory(), before, scope=scope, owner='trainer', topic='onboarding',
                                        case_id='case-following', run_id='run-following')
    assert len(special.call('read_feedback', {}, special.manifest)['active_controls']) == 1
    assert following.call('read_feedback', {}, following.manifest)['active_controls'] == []
    request = {'run_id': 'run-following', 'target': {'kind': 'sandbox'}, 'workflow_seed': {'project_id': 'alpha'}}
    with pytest.raises(DomainError):
        authorize_knowledge({'knowledge_provider': {'snapshot': special.manifest}}, 'trainer', request)
    store.append_event(scope, 'withdraw', 'onboarding', 'Withdraw the custom onboarding memory.', kind='feedback',
                       control={'action': 'revoke'})
    after = store.event_history(scope, 2)
    onboarding = FeedbackKnowledgeReader(Memory(), after, scope=scope, owner='trainer', topic='onboarding',
                                         case_id='later', run_id='later-run')
    expense = FeedbackKnowledgeReader(Memory(), after, scope=scope, owner='trainer', topic='expense',
                                      case_id='expense-task', run_id='expense-run')
    suppressed = onboarding.call('search_knowledge', {'query': 'onboarding'}, onboarding.manifest)
    assert suppressed['memory_suppressed'] and suppressed['representation'] == 'original'
    assert 'custom order' not in suppressed['text']
    retained = expense.call('search_knowledge', {'query': 'expense'}, expense.manifest)
    assert not retained['memory_suppressed'] and retained['representation'] == 'summary'
    # Existing accepted views remain pinned; control withdrawal is not credential revocation.
    assert special.call('search_knowledge', {'query': 'onboarding'}, special.manifest)['representation'] == 'summary'
    with pytest.raises(ValueError, match='case and run'):
        FeedbackKnowledgeReader(Memory(), after, scope=scope, owner='trainer', topic='onboarding')
    with pytest.raises(DomainError, match='identity'):
        store.append_event(scope, 'one-off', 'onboarding', 'Only this case orders two Air laptops.', kind='feedback',
                           control={'action': 'once', 'target_case': 'different-target'})
    store.close()
