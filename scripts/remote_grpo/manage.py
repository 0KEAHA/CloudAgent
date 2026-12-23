#!/usr/bin/env python3
"""Small, explicit deployment and evidence helpers for the recorded GRPO run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import urllib.request
from pathlib import Path


def private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, path)


def prepare(args):
    from cloudagent.config import initialize

    state = args.state.resolve()
    if state.exists():
        raise SystemExit("Choose a NEW state directory; existing deployments are never overwritten")
    settings = initialize(state, args.cloud_port, args.cloud_port + 1)
    settings["training_devices"] = {
        f"training-{i}": secrets.token_urlsafe(32) for i in range(2)
    }
    private_json(state / "cloud/server-settings.json", settings)
    private_json(state / "settings.json", settings)
    private_json(state / "trainer-client.json", {
        "cloud_url": f"http://127.0.0.1:{args.cloud_port}",
        "trainer_token": settings["trainer_token"],
        "release": "stable",  # pin once after starting cloud, before training
        "devices": [{"device_id": k, "device_token": v}
                    for k, v in settings["training_devices"].items()],
        "device_pool_directory": str(args.remote_root / "device-leases"),
        "queue_seconds": 300, "execution_seconds": 600, "binding_seconds": 1800,
        "bridge_ports": [18401, 18402],
        "bridge_public_base": "http://127.0.0.1:{port}",
    })
    print(f"Created {state}; credentials remain in owner-readable files")


def pin(args):
    config = json.loads(args.client.read_text())
    request = urllib.request.Request(config["cloud_url"] + "/v1/releases",
        headers={"Authorization": "Bearer " + config["trainer_token"]})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as response:
        releases = json.load(response)
    selected = releases["aliases"].get(config["release"], config["release"])
    if not selected.startswith("release_") or selected not in {r["id"] for r in releases["releases"]}:
        raise SystemExit("Selected immutable release is not served by this cloud")
    config["release"] = selected
    private_json(args.client, config)
    print(f"Pinned {selected}")


def render(args):
    if args.output.exists():
        raise SystemExit("Choose a fresh output configuration")
    root = str(args.remote_root)
    if not args.remote_root.is_absolute() or any(c in root for c in "\n\r#{}[],&*?!|>'\"%@`"):
        raise SystemExit("Use a simple absolute path for this YAML example")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(args.template.read_text().replace("/hy-tmp/cloudagent-training", root))
    print(args.output)


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_model(args):
    manifest = json.loads((args.model / "source-manifest.json").read_text())
    count = 0
    for item in manifest["Data"]["Files"]:
        if item["Type"] != "blob":
            continue
        relative = Path(item["Path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise SystemExit("Invalid manifest path")
        path = args.model / relative
        if path.stat().st_size != item["Size"] or sha256(path) != item["Sha256"]:
            raise SystemExit(f"Model file mismatch: {relative}")
        count += 1
    print(json.dumps({"verified_model_files": count, "model": str(args.model)}))


def verify_run(args):
    import sqlite3
    from contextlib import closing

    from cloudagent.evaluation import lightning_reward
    from cloudagent.learner_audit import verify_sampling, verify_timeline

    run = args.run
    report = json.loads((run / "report.json").read_text())
    if (run / "train.exit").read_text().strip() != "0" or not report["passed"]:
        raise SystemExit("Training did not pass its recorded acceptance checks")
    audit = [json.loads(line) for line in (run / "learner-rank-0.jsonl").read_text().splitlines()]
    steps = [x for x in audit if x["event"] == "native_optimizer_step"]
    if len(steps) != args.steps or not all(x["successful"] and x["grad_norm"] > 0
                                         and x["changed_parameter_tensors"] > 0 for x in steps):
        raise SystemExit("Missing successful, nonzero optimizer updates")
    episodes = []
    for path in sorted(run.glob("episodes/*/episode.json")):
        item = json.loads(path.read_text())
        workspace = path.parent / "workspace"
        progress = lightning_reward({"workspace": str(workspace)}, partial_credit=True)
        strict = lightning_reward({"workspace": str(workspace)})
        if progress["reward"] != item["reward"]:
            raise SystemExit(f"Reward mismatch: {item['episode_id']}")
        receipt = json.loads((workspace / "cloudagent-result.json").read_text())
        uri = (workspace / "sampling.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            replies = [json.loads(row[0]) for row in db.execute("SELECT response FROM samples ORDER BY rowid")]
        sampled_tokens = verify_sampling(item["calls"], replies)
        episodes.append({"sampled_tokens": sampled_tokens, "episode_id": item["episode_id"], "group_id": item["group_id"],
                         "task_id": item["task_id"], "task_digest": item["task_digest"],
                         "policy_version": item["policy_version"],
                         "target": receipt["execution_target"], "reward": item["reward"],
                         "strict_reward": strict["reward"], "calls": len(item["calls"])})
    if len(episodes) != args.steps * args.group_size:
        raise SystemExit("Unexpected episode count")
    if len({x["target"]["generation"] for x in episodes}) != len(episodes):
        raise SystemExit("Environment generation was reused")
    for group_id in {x["group_id"] for x in episodes}:
        group = [x for x in episodes if x["group_id"] == group_id]
        identities = {(x["task_id"], x["task_digest"], x["policy_version"],
                       x["target"]["input_digest"]) for x in group}
        if len(group) != args.group_size or len(identities) != 1:
            raise SystemExit("Incomplete or mixed GRPO group")
    versions = {x["policy_version"] for x in episodes}
    verify_timeline(audit, episodes, args.steps, args.group_size)
    print(json.dumps({"passed": True, "optimizer_steps": len(steps), "episodes": len(episodes),
                      "matched_sampled_tokens": sum(x["sampled_tokens"] for x in episodes),
                      "model_calls": sum(x["calls"] for x in episodes),
                      "strict_successes": sum(x["strict_reward"] == 1 for x in episodes),
                      "policy_versions": sorted(versions)}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare-cloud")
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--remote-root", type=Path, required=True)
    p.add_argument("--cloud-port", type=int, default=28765)
    p.set_defaults(function=prepare)
    p = commands.add_parser("pin-release")
    p.add_argument("--client", type=Path, required=True)
    p.set_defaults(function=pin)
    p = commands.add_parser("render-config")
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--remote-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(function=render)
    p = commands.add_parser("verify-model")
    p.add_argument("--model", type=Path, required=True)
    p.set_defaults(function=verify_model)
    p = commands.add_parser("verify-run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--group-size", type=int, default=4)
    p.set_defaults(function=verify_run)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
