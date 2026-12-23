import json

import pytest
from test_lesson_store import proposal

from cloudagent.common import DomainError, digest
from cloudagent.experience import Scope
from cloudagent.lesson_branch import fork_publication
from cloudagent.lesson_store import LessonStore


def test_fork_pins_historical_head_without_copying_future_or_foreign_feedback(tmp_path):
    scope = Scope(tenant='org', user='operator', project='alpha')
    source_path, branch_path = tmp_path/'source.sqlite', tmp_path/'episode.sqlite'
    source = LessonStore(source_path)
    first = source.append_event(scope, 'old', 'expense', 'Keep linked expenses.', kind='feedback')
    selected = source.apply(scope, 'old', proposal(first), expected_parent=digest(source.snapshot(scope)), governed=False)
    future = source.append_event(scope, 'new', 'expense', 'FUTURE_CANARY', kind='feedback')
    source.apply(scope, 'new', proposal(future), expected_parent=digest(source.snapshot(scope)), governed=False)
    source.append_event(scope.model_copy(update={'project': 'beta'}), 'foreign', 'expense', 'FOREIGN_CANARY', kind='feedback')
    current = source.snapshot(scope)
    branch = fork_publication(source_path, branch_path, scope, 'old', digest(selected))
    assert branch.snapshot(scope) == selected['snapshot']
    assert branch.decision(scope, 'old') == selected
    assert source.snapshot(scope) == current
    assert branch.event_history(scope, 1)['events'] == [first]
    for identity in ['new', 'foreign']:
        with pytest.raises(DomainError):
            branch.source(scope, identity, through=10)
    feedback = branch.append_event(scope, 'episode-feedback', 'expense', 'A new episode observation.', kind='feedback')
    branch.apply(scope, feedback['id'], proposal(feedback), expected_parent=digest(branch.snapshot(scope)), governed=False)
    assert source.snapshot(scope) == current
    with pytest.raises(FileExistsError):
        fork_publication(source_path, branch_path, scope, 'old', digest(selected))
    branch.close()
    reopened = LessonStore(branch_path)
    assert reopened.snapshot(scope)['version'] == 2
    assert json.loads(branch_path.with_suffix('.fork.json').read_text())['snapshot_hash'] == digest(selected['snapshot'])
    reopened.close()
    source.close()
