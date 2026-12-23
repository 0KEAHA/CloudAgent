from __future__ import annotations

import json
import secrets
from pathlib import Path

from .common import atomic_json, private_dir


def initialize(directory: Path, cloud_port: int = 8765, device_port: int = 8766) -> dict:
    private_dir(directory)
    path = directory / "settings.json"
    if path.exists():
        settings = json.loads(path.read_text())
        write_deployment_configs(directory, settings)
        return settings
    settings = {
        "schema": 1, "cloud_url": f"http://127.0.0.1:{cloud_port}", "cloud_port": cloud_port,
        "device_port": device_port, "device_id": "desktop-1",
        "user_token": secrets.token_urlsafe(32), "trainer_token": secrets.token_urlsafe(32),
        "device_token": secrets.token_urlsafe(32), "admin_token": secrets.token_urlsafe(32),
        "development_loopback_models": True, "allowed_model_origins": [],
        "interactive_slots": 1, "training_slots": 2,
        "production_model": {"kind": "fixture", "expires_at": 10**12},
    }
    atomic_json(path, settings)
    write_deployment_configs(directory, settings)
    return settings


def write_deployment_configs(directory: Path, settings: dict):
    server = directory / "cloud" / "server-settings.json"
    local = directory / "local" / "device-settings.json"
    if not server.exists():
        atomic_json(server, settings)
    if not local.exists():
        # A device deployment never needs the trainer/admin/provider credentials.
        fields = ("cloud_url", "device_port", "device_id", "user_token", "device_token")
        atomic_json(local, {**{k: settings[k] for k in fields},
                            "production_model": {"kind": settings["production_model"]["kind"]}})


def load_settings(directory: Path) -> dict:
    path = directory / "settings.json"
    if not path.exists():
        raise SystemExit("Run `cloudagent init --state <directory>` first")
    return json.loads(path.read_text())
