from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import uvicorn

from .common import atomic_json
from .config import initialize, load_settings


def trainer_config(directory: Path, settings: dict) -> Path:
    path = directory / "trainer-client.json"
    if not path.exists():
        atomic_json(path, {"cloud_url": settings["cloud_url"], "trainer_token": settings["trainer_token"],
                           "release": "stable", "queue_seconds": 60, "execution_seconds": 180})
    return path


async def train_demo(directory: Path, settings: dict, samples: int, concurrency: int, variant: str):
    from .bridge import fixture_app
    from .client import CloudClient
    from .contracts import DEFAULT_PROMPT
    from .evaluation import evaluate
    from .serving import ThreadServer
    from .training import remote_episode

    if samples < 1 or concurrency < 1:
        raise SystemExit("samples and concurrency must be positive")
    config = json.loads(trainer_config(directory, settings).read_text())
    client = CloudClient(config["cloud_url"], config["trainer_token"])
    try:
        release_data = await client.request("GET", "/v1/releases")
        # Resolve the alias ONCE per experiment, not once per independently queued sample.
        config["release"] = release_data["aliases"].get(config["release"], config["release"])
    finally:
        await client.close()
    experiment = directory / "experiments" / f"fixture-{time.time_ns()}"
    sem = asyncio.Semaphore(concurrency)
    with ThreadServer(fixture_app(variant)) as fixture:
        async def one(index: int):
            async with sem:
                workspace = experiment / str(index)
                receipt = await remote_episode(config, prompt=DEFAULT_PROMPT, workspace=workspace,
                    upstream=f"http://127.0.0.1:{fixture.port}/v1", upstream_token="fixture-only-token",
                    model="protocol-fixture", max_calls=12, max_tokens=1024, policy_epoch="fixture-not-weights", allow_fixture=True)
                score = evaluate(receipt)
                return {"sample": index, "run_id": receipt["run_id"], "reward": score["reward"],
                        "raw_trace_candidate": receipt["raw_trace_candidate"], "workspace": str(workspace)}
        results = await asyncio.gather(*(one(i) for i in range(samples)))
    summary = {"kind": "protocol_demo_not_rl_training", "release": config["release"],
               "samples": samples, "client_concurrency": concurrency, "variant": variant, "results": results}
    atomic_json(experiment / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(prog="cloudagent")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "cloud", "device", "demo", "train-demo"):
        p = sub.add_parser(name)
        p.add_argument("--state", type=Path, default=Path(".cloudagent"))
        if name == "init":
            p.add_argument("--cloud-port", type=int, default=8765)
            p.add_argument("--device-port", type=int, default=8766)
        if name in ("device", "demo"):
            p.add_argument("--drop-commit-ack-once", action="store_true")
        if name == "train-demo":
            p.add_argument("--samples", type=int, default=4)
            p.add_argument("--concurrency", type=int, default=2)
            p.add_argument("--variant", choices=["good", "wrong_metric", "malformed_once"], default="good")
    p = sub.add_parser("train-episode")
    p.add_argument("--config", type=Path, required=True)
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--partial-credit", action="store_true",
                            help="Reward a verified correct view even if report export is incomplete")
    args = parser.parse_args()
    if args.command == "evaluate":
        from .evaluation import lightning_reward
        print(json.dumps(lightning_reward(json.load(sys.stdin), partial_credit=args.partial_credit), ensure_ascii=False))
        return
    if args.command == "train-episode":
        from .training import from_lightning
        from_lightning(args.config)
        return
    directory = args.state.resolve()
    if args.command == "init":
        settings = initialize(directory, args.cloud_port, args.device_port)
        trainer_config(directory, settings)
        print(f"Initialized {directory}; credentials are in owner-readable files. Do not commit them.")
        return
    if args.command == "cloud":
        settings = json.loads((directory / "cloud" / "server-settings.json").read_text())
    elif args.command == "device":
        settings = json.loads((directory / "local" / "device-settings.json").read_text())
    else:
        settings = load_settings(directory)
    if args.command == "cloud":
        from .cloud import create_app
        uvicorn.run(create_app(directory / "cloud", settings), host="127.0.0.1", port=settings["cloud_port"], log_level="info")
    elif args.command == "device":
        from .device import create_device_app
        uvicorn.run(create_device_app(directory / "local", settings, drop_commit_ack_once=args.drop_commit_ack_once),
                    host="127.0.0.1", port=settings["device_port"], log_level="warning")
    elif args.command == "demo":
        children = []
        try:
            for name in ("cloud", "device"):
                command = [sys.executable, "-m", "cloudagent.cli", name, "--state", str(directory)]
                if name == "device" and args.drop_commit_ack_once:
                    command.append("--drop-commit-ack-once")
                children.append(subprocess.Popen(command))
            print(f"Workbench: http://127.0.0.1:{settings['device_port']} · Ctrl-C stops both processes", flush=True)
            while all(p.poll() is None for p in children):
                time.sleep(0.3)
            raise SystemExit("A demo child exited; inspect its error above")
        except KeyboardInterrupt:
            pass
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    elif args.command == "train-demo":
        asyncio.run(train_demo(directory, settings, args.samples, args.concurrency, args.variant))


if __name__ == "__main__":
    main()
