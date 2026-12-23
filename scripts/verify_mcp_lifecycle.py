"""Record real SDK methods across runs, refresh, TTL expiry and reconnection."""
from __future__ import annotations

import asyncio
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import httpx

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import atomic_json
from cloudagent.config import initialize
from cloudagent.contracts import DEFAULT_PROMPT
from cloudagent.device import create_device_app
from cloudagent.serving import ThreadServer
from cloudagent.tunnel import decode_body


async def until(predicate):
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise TimeoutError('Expected lifecycle state did not arrive')


async def verify(directory):
    settings = initialize(directory)
    app = create_app(directory / 'cloud', settings)
    methods, checkpoints = [], {}
    original = app.state.hub.call

    async def observe(device, request, timeout=3):
        methods.append(json.loads(decode_body(request.body))['method'])
        return await original(device, request, timeout)

    app.state.hub.call = observe

    def snapshot(name):
        checkpoints[name] = dict(Counter(methods))

    with ThreadServer(app) as cloud:
        settings['cloud_url'] = f'http://127.0.0.1:{cloud.port}'
        with ThreadServer(create_device_app(directory / 'local', settings)) as device:
            await until(lambda: methods.count('tools/list') == 1)
            snapshot('before_browser_or_run')
            async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{device.port}', trust_env=False) as local:
                page = (await local.get('/')).text
                headers = {'X-Local-Token': re.search(r'name="local-token" content="([^"]+)"', page)[1]}
                selected = (await local.get('/api/sessions/current', headers=headers)).json()
                snapshot('after_browser_session_restore')
                client = CloudClient(settings['cloud_url'], settings['user_token'])
                try:
                    async def run():
                        created = await local.post('/api/runs', headers=headers, json={
                            'session_id': selected['session_id'], 'prompt': DEFAULT_PROMPT, 'allow_write': True})
                        created.raise_for_status()
                        result = await client.wait(created.json()['run_id'], timeout=20)
                        assert result['termination'] == 'completed'

                    await run()
                    snapshot('after_first_run')
                    await run()
                    snapshot('after_second_run')
                    assert checkpoints['after_second_run'] == {
                        'server/discover': 1, 'tools/list': 1, 'tools/call': 12}
                    await client.request('POST', '/v1/devices/desktop-1/tools/refresh')
                    snapshot('after_manual_refresh')
                    app.state.engine.executions['device'].pool.peers['desktop-1'][1].catalog_at = 0
                    await run()
                    snapshot('after_expired_catalog_next_run')
                    old = app.state.hub.connections['desktop-1']
                    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
                        old.close(code=1012), app.state.scheduler_task.get_loop()))
                    await until(lambda: methods.count('tools/list') == 4)
                    snapshot('after_reconnection')
                    assert checkpoints['after_reconnection'] == {
                        'server/discover': 2, 'tools/list': 4, 'tools/call': 18}
                finally:
                    await client.close()
    return {'schema': 'mcp-lifecycle-verification/2', 'package_version': '0.4.0',
            'checkpoints': checkpoints, 'ordered_methods': methods,
            'catalog_expiry_simulated_by_monotonic_timestamp': True}


def main():
    # ThreadServer picks a free port; no pre-existing application is stopped.
    with tempfile.TemporaryDirectory(prefix='cloudagent-lifecycle-') as temporary:
        summary = asyncio.run(verify(Path(temporary)))
    atomic_json(Path('output/verification/mcp-lifecycle.json'), summary)
    print(json.dumps(summary['checkpoints'], indent=2))


if __name__ == '__main__':
    main()
