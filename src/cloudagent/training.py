"""Lightning custom adapter: deploy no agent; bind sampler, create run, collect evidence."""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

from .bridge import SamplingBridge, bridge_app
from .client import CloudClient
from .common import DomainError, atomic_json, digest
from .contracts import DEFAULT_ORDERS, Order, RunRequest
from .evidence import validate_training_result
from .serving import ThreadServer
from .training_devices import episode_device


async def remote_episode(config: dict, *, prompt: str, workspace: Path, upstream: str,
                         upstream_token: str, model: str, max_calls: int, max_tokens: int,
                         policy_epoch: str, allow_fixture: bool = False) -> dict:
    workspace.mkdir(parents=True, exist_ok=True)
    if (workspace / "cloudagent-run.json").exists() or (workspace / "sampling.sqlite").exists():
        raise DomainError("ATTEMPT_WORKSPACE_REUSED", "Use a fresh workspace per attempt; retain old evidence for diagnosis")
    if not allow_fixture and not config.get("release", "").startswith("release_"):
        raise DomainError("IMMUTABLE_RELEASE_REQUIRED", "Resolve one release ID before launching the training experiment")
    # No dependency on a private agent repo, no parsing episode IDs out of URLs.
    run_id = str(uuid4())
    bridge = SamplingBridge(workspace / "sampling.sqlite", upstream, upstream_token, model,
                            policy_epoch, allow_fixture=allow_fixture)
    server = None
    for port in config.get("bridge_ports", [0]):
        try:
            server = ThreadServer(bridge_app(bridge), host=config.get("bridge_bind_host", "127.0.0.1"), port=port,
                                  ssl_certfile=config.get("bridge_ssl_certfile"), ssl_keyfile=config.get("bridge_ssl_keyfile"))
            break
        except OSError:
            continue
    if server is None:
        await bridge.close()
        raise RuntimeError("No configured bridge port is available; reduce concurrency or extend the registered pool")
    client = CloudClient(config["cloud_url"], config["trainer_token"])
    create_attempted = False
    started = False
    resources = AsyncExitStack()
    try:
        await asyncio.to_thread(server.__enter__)
        started = True
        base = config.get("bridge_public_base", "http://127.0.0.1:{port}").format(port=server.port)
        binding = await client.request("POST", "/v1/bindings", json={
            "endpoint": base.rstrip("/") + "/v1", "token": bridge.token, "model": model,
            "policy_epoch": policy_epoch, "ttl_seconds": config.get("binding_seconds", 600),
        })
        data = workspace / "cloudagent-input.json"
        orders = [Order.model_validate(o) for o in json.loads(data.read_text())["orders"]] if data.exists() else None
        target = await resources.enter_async_context(episode_device(config, workspace, run_id, orders))
        releases = await client.request("GET", "/v1/releases")
        release_name = config.get("release", "stable")
        release_id = releases["aliases"].get(release_name, release_name)
        if release_id not in {r["id"] for r in releases["releases"]}:
            raise DomainError("RELEASE_UNAVAILABLE", "Pinned training release is not served")
        request = RunRequest(run_id=run_id, idempotency_key=run_id, prompt=prompt,
            release=release_id, profile="training", target=target,
            binding_id=binding["binding_id"], orders=orders, max_calls=max_calls, max_tokens=max_tokens,
            queue_seconds=config.get("queue_seconds", 60), execution_seconds=config.get("execution_seconds", 180))
        # Save enough to diagnose/reattach this attempt; never save API tokens.
        expected = {"run_id": run_id, "binding_id": binding["binding_id"], "release_id": release_id,
                    "input_digest": digest([o.model_dump() for o in (orders if orders is not None else DEFAULT_ORDERS)]),
                    "max_calls": max_calls, "policy_epoch": policy_epoch, "model": model,
                    "request_digest": digest(request.model_dump(mode="json"))}
        expected["execution_target"] = {k: v for k, v in target.items() if k != "grant_id"}
        atomic_json(workspace / "cloudagent-run.json", expected)
        create_attempted = True
        await client.create(request.model_dump(mode="json"))
        run = await client.wait(run_id, timeout=request.queue_seconds + request.execution_seconds + 30)
        receipt = run["receipt"]
        atomic_json(workspace / "cloudagent-result.json", receipt)
        validate_training_result(receipt, expected)
        # bridge asyncio objects belong to its server loop; seal there too.
        loop = server_loop(server)
        manifest = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(bridge.seal(receipt["model_receipts"]), loop))
        atomic_json(workspace / "sampling-manifest.json", manifest)
        if receipt["termination"] not in {"completed", "call_budget", "invalid_action"}:
            raise RuntimeError(f"Cloud attempt is not valid learning data: {receipt['termination']} / {receipt.get('error')}")
        if not receipt["call_set_complete"]:
            raise RuntimeError("Incomplete sampling call set")
        if not allow_fixture and not (receipt["raw_trace_candidate"] and manifest["raw_trace_complete"]):
            raise RuntimeError("No exact raw sampling evidence; fixture samples cannot enter training")
        # Business correctness is evaluated later by Lightning's independent reward.
        return receipt
    except BaseException:
        if create_attempted:
            try:
                await client.request("POST", f"/v1/runs/{run_id}/cancel")
            except Exception:
                pass  # cloud execution/binding deadlines remain the final cleanup bound
        raise
    finally:
        # Cancel ambiguous creates while the bridge is still reachable. The
        # deadline bounds remote cleanup if connectivity is unavailable.
        try:
            await client.close()
            await resources.aclose()
        finally:
            if started or server.thread.ident is not None:
                await asyncio.to_thread(server.close)
            else:
                server.socket.close()
                await bridge.close()


def server_loop(server: ThreadServer):
    return server.server.config.app.state.loop


def from_lightning(config_path: Path):
    config = json.loads(config_path.read_text())
    required = ["AGL_PROMPT_FILE", "AGL_WORKSPACE", "AGL_BASE_URL", "AGL_API_KEY", "AGL_MODEL"]
    for key in required:
        if not os.environ.get(key):
            raise SystemExit(f"Missing {key}; this entry is intended for Lightning custom adapters")
    # The current launcher does not export AGL_EPISODE_ID or a dynamic policy epoch.
    # The sampler endpoint is episode-scoped; its trainer still owns actual weight
    # synchronization. This declared label is NOT cryptographic/version proof.
    epoch = os.environ.get("CA_POLICY_EPOCH", "trainer-owned-session")
    asyncio.run(remote_episode(config, prompt=Path(os.environ["AGL_PROMPT_FILE"]).read_text(),
        workspace=Path(os.environ["AGL_WORKSPACE"]), upstream=os.environ["AGL_BASE_URL"].rstrip("/") + "/v1",
        upstream_token=os.environ["AGL_API_KEY"], model=os.environ["AGL_MODEL"],
        max_calls=int(os.environ.get("AGL_MAX_CALLS", 12)), max_tokens=int(os.environ.get("AGL_MAX_TOKENS", 1024)),
        policy_epoch=epoch))
