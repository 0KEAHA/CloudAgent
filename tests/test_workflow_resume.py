"""Reconciliation of a paid-run identity must not silently resample it."""
import importlib
import json
from pathlib import Path
from uuid import uuid4

import pytest
from test_workflow_hosted import SequenceFixture, expense_actions
from test_workflow_product import seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.config import initialize
from cloudagent.serving import ThreadServer


class RecordedFixture(SequenceFixture):
    model = 'protocol-fixture'

    def __init__(self, actions):
        super().__init__(actions)
        self.calls = []
        self.phases = {}

    def register(self, binding_id, phase):
        self.phases[binding_id] = phase

    async def sample(self, binding, body, call_id):
        self.calls.append(call_id)
        return await super().sample(binding, body, call_id)


async def test_sealed_execution_resumes_without_resampling_and_rejects_changes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    execute = importlib.import_module('run_workflow_diagnostic').execute
    initial = seed()
    case = {'id': 'resume-case', 'seed': initial.model_dump(mode='json')}
    settings = initialize(tmp_path/'service')
    model = RecordedFixture(expense_actions(initial))
    identity, context, path = str(uuid4()), {'task': 'Protocol test'}, tmp_path/'run'
    receipts = []
    # Full service restart, with the same exact request and run identity.
    for attempt in range(2):
        app = create_app(tmp_path/'service/cloud', settings, model=model)
        if attempt:
            saved = json.loads((path/'request.json').read_text())
            model.register(saved['binding_id'], 'fixture/resume-case')
        with ThreadServer(app) as server:
            client = CloudClient(f'http://127.0.0.1:{server.port}', settings['trainer_token'])
            try:
                receipts.append(await execute(app, client, model, case, context, 'fixture', path, 8,
                                              run_id=identity, resume=bool(attempt)))
                if attempt:
                    with pytest.raises(ValueError, match='prompt, input'):
                        await execute(app, client, model, case, {'task': 'changed'}, 'fixture', path, 8,
                                      run_id=identity, resume=True)
                    with pytest.raises(ValueError, match='explicitly reconciled'):
                        await execute(app, client, model, case, context, 'fixture', path, 8)
            finally:
                await client.close()
    assert receipts[0] == receipts[1]
    assert len(model.calls) == 4 and len(set(model.calls)) == 4
    assert receipts[1]['result']['snapshot']['revision'] == 2
