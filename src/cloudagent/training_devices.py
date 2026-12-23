"""Trainer-owned device leases; each attempt gets a fresh, retained product directory."""
from __future__ import annotations

import asyncio
import fcntl
import time
from contextlib import asynccontextmanager
from pathlib import Path

from .common import digest, private_dir
from .contracts import DEFAULT_ORDERS
from .device import create_device_app
from .serving import ThreadServer


@asynccontextmanager
async def episode_device(config, workspace, run_id, orders):
    devices = config.get("devices")
    if not devices:
        yield {"kind": "sandbox"}
        return
    directory = private_dir(Path(config["device_pool_directory"]))
    deadline = time.monotonic() + config.get("device_wait_seconds", 600)
    lock = None
    server = None
    try:
        while lock is None:
            for slot in devices:
                candidate = (directory / (slot["device_id"] + ".lock")).open("a")
                try:
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    candidate.close()
                    continue
                lock = candidate
                break
            if lock is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("No training device lease available")
                await asyncio.sleep(0.1)
        initial = orders if orders is not None else DEFAULT_ORDERS
        app = create_device_app(workspace / "device", {
            "cloud_url": config["cloud_url"], "device_id": slot["device_id"],
            "device_token": slot["device_token"], "user_token": "",
        }, orders=initial, freeze_on_finish=True)
        device = app.state.device
        target = {"kind": "device", "device_id": slot["device_id"],
                  "generation": device.product.generation,
                  "grant_id": device.product.grant(run_id, True, config.get("execution_seconds", 180)
                                                   + config.get("queue_seconds", 60) + 120),
                  "input_digest": digest([o.model_dump() for o in initial])}
        server = ThreadServer(app)
        await asyncio.to_thread(server.__enter__)
        connect_deadline = time.monotonic() + config.get("device_connect_seconds", 30)
        while not device.connected:
            if time.monotonic() >= connect_deadline:
                raise TimeoutError("Training device could not connect to cloud")
            await asyncio.sleep(0.05)
        yield target
    finally:
        try:
            if server is not None:
                await asyncio.to_thread(server.close)
        finally:
            if lock is not None:
                lock.close()
