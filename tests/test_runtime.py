import pytest

from cloudagent.common import DomainError
from cloudagent.runtime import QueueRuntime, TranscriptRuntime, decode_message, parse_tool


@pytest.mark.parametrize("arguments", ['{"x":NaN}', '{"x":1e10000}', '[1,2]', '{"metric":'])
def test_invalid_json_actions_become_tool_observations(arguments):
    call = {"id": "call", "type": "function", "function": {"name": "data_aggregate", "arguments": arguments}}
    message = decode_message({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [call]}}]})
    assert message["tool_calls"][0]["function"]["arguments"] == arguments
    with pytest.raises(DomainError) as error:
        parse_tool(call)
    assert error.value.code == "INVALID_ARGUMENTS"


def test_control_operations_are_not_in_the_model_tool_surface():
    call = {"id": "call", "type": "function", "function": {"name": "system_snapshot", "arguments": "{}"}}
    with pytest.raises(DomainError) as error:
        parse_tool(call)
    assert error.value.code == "UNKNOWN_TOOL"


@pytest.mark.parametrize('runtime', [QueueRuntime(), TranscriptRuntime()])
def test_larger_read_batch_remains_sequential_and_exactly_once(runtime):
    release = {'system_prompt': 'Read authorized records.', 'tools': []}
    state = runtime.initial('Read these nine records.', release)
    calls = [{'id': f'call-{i}', 'type': 'function', 'function': {
        'name': 'workflow_read', 'arguments': '{"id":"r-' + str(i) + '"}'}} for i in range(9)]
    response = {'choices': [{'message': {'role': 'assistant', 'content': None, 'tool_calls': calls}}]}
    state = runtime.accept_model(state, response)
    for expected in calls:
        proposal = runtime.next(state, release, 1600)
        assert proposal.kind == 'tool' and proposal.call == expected
        state = runtime.accept_tool(state, expected, {'ok': True, 'record': expected['id']})
    assert runtime.next(state, release, 1600).kind == 'model'
    assert [m['tool_call_id'] for m in runtime.messages(state) if m['role'] == 'tool'] == [c['id'] for c in calls]


def test_larger_batch_still_rejects_duplicate_call_identity():
    calls = [{'id': str(i), 'type': 'function', 'function': {'name': 'workflow_read', 'arguments': '{}'}} for i in range(9)]
    calls[-1]['id'] = calls[0]['id']
    with pytest.raises(DomainError, match='supported text/tool action'):
        decode_message({'choices': [{'message': {'role': 'assistant', 'content': None, 'tool_calls': calls}}]})
