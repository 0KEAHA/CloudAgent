"""Exercise the CLI in separate processes and retain a credential-free summary."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from cloudagent.client import CloudClient
from cloudagent.common import atomic_json
from cloudagent.config import initialize


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def verify(directory: Path, settings: dict):
    base = f"http://127.0.0.1:{settings['device_port']}"
    async with httpx.AsyncClient(base_url=base, trust_env=False, timeout=3) as local:
        for _ in range(150):
            try:
                if (await local.get("/health")).json().get("connected"):
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
        else:
            raise TimeoutError("Separate cloud/device processes did not connect")
        html = (await local.get("/")).text
        page_token = re.search(r'name="local-token" content="([^"]+)"', html)[1]
        headers = {"X-Local-Token": page_token}
        response = await local.post("/api/runs", headers=headers, json={"allow_write": True})
        response.raise_for_status()
        client = CloudClient(settings["cloud_url"], settings["user_token"])
        try:
            run = await client.wait(response.json()["run_id"], timeout=30)
        finally:
            await client.close()
        state = (await local.get("/api/project", headers=headers)).json()
        assert run["termination"] == "completed"
        assert state["revision"] == 1 and len(state["views"]) == len(state["reports"]) == 1
        assert state["fault_injected"]
    async with httpx2.AsyncClient(headers={"Authorization": "Bearer " + settings["device_token"]},
                                 trust_env=False) as http:
        async with streamable_http_client(base + "/mcp", http_client=http) as (read, write):
            async with ClientSession(read, write) as mcp:
                protocol = await mcp.discover()
                tools = [t.name for t in (await mcp.list_tools()).tools]
    result = await asyncio.create_subprocess_exec(sys.executable, "-m", "cloudagent.cli", "train-demo",
        "--state", str(directory), "--samples", "4", "--concurrency", "2", "--variant", "malformed_once",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        stdout, stderr = await asyncio.wait_for(result.communicate(), timeout=60)
    except BaseException:
        if result.returncode is None:
            try:
                result.kill()
            except ProcessLookupError:
                pass
        await result.communicate()
        raise
    if result.returncode:
        raise RuntimeError(stderr.decode()[-4000:])
    training = json.loads(stdout)
    assert all(r["reward"] == 1 and not r["raw_trace_candidate"] for r in training["results"])
    return {"schema": "mcp-process-verification/1", "package_version": "0.4.0",
        "protocol_versions": protocol.supported_versions, "tools": tools,
        "interactive": {"termination": run["termination"], "revision": state["revision"],
            "views": len(state["views"]), "reports": len(state["reports"]),
            "lost_commit_response_recovered": state["fault_injected"]},
        "training": {"kind": training["kind"], "samples": training["samples"],
            "concurrency": training["client_concurrency"], "rewards": [r["reward"] for r in training["results"]]},
        "session_id": run["session_id"], "gpu_learning_executed": False}


async def verify_restart(settings, session_id):
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{settings['device_port']}", trust_env=False) as local:
        for _ in range(150):
            try:
                if (await local.get('/health')).json().get('connected'):
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
        else:
            raise TimeoutError('Restarted device did not connect')
        page = (await local.get('/')).text
        headers = {'X-Local-Token': re.search(r'name="local-token" content="([^"]+)"', page)[1]}
        session = (await local.get('/api/sessions/current', headers=headers)).json()
        assert session['session_id'] == session_id and session['version'] == 1
        response = await local.post('/api/runs', headers=headers, json={'prompt': '继续分析并保存新视图', 'allow_write': True})
        response.raise_for_status()
        client = CloudClient(settings['cloud_url'], settings['user_token'])
        try:
            run = await client.wait(response.json()['run_id'], timeout=30)
        finally:
            await client.close()
        state = (await local.get('/api/project', headers=headers)).json()
        session = (await local.get('/api/sessions/current', headers=headers)).json()
        assert run['termination'] == 'completed' and run['session_id'] == session_id
        assert state['revision'] == 2 and len(state['views']) == len(state['reports']) == 2
        assert session['version'] == 2 and len(session['turns']) == 2
        return {'cloud_and_device_processes_restarted': True, 'selected_session_preserved': True,
                'turns': len(session['turns']), 'revision': state['revision'], 'termination': run['termination']}


def stop_processes(processes):
    for process in processes:
        process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/verification/mcp-processes.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cloudagent-mcp-") as temporary:
        directory = Path(temporary)
        ports = {free_port(), free_port()}
        while len(ports) < 2:
            ports.add(free_port())
        settings = initialize(directory, *sorted(ports))
        processes, logs = [], []
        try:
            for role in ("cloud", "device"):
                log = (directory / (role + ".log")).open("w")
                logs.append(log)
                command = [sys.executable, "-m", "cloudagent.cli", role, "--state", str(directory)]
                if role == "device":
                    command.append("--drop-commit-ack-once")
                processes.append(subprocess.Popen(command, stdout=log, stderr=log))
            summary = asyncio.run(verify(directory, settings))
            stop_processes(processes)
            processes.clear()
            for role in ('cloud', 'device'):
                log = (directory / (role + '-restart.log')).open('w')
                logs.append(log)
                command = [sys.executable, '-m', 'cloudagent.cli', role, '--state', str(directory)]
                processes.append(subprocess.Popen(command, stdout=log, stderr=log))
            summary['restart'] = asyncio.run(verify_restart(settings, summary.pop('session_id')))
            atomic_json(args.output, summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        finally:
            stop_processes(processes)
            for log in logs:
                log.close()


if __name__ == "__main__":
    main()
