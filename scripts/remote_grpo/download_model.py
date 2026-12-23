#!/usr/bin/env python3
"""Restore the recorded public Qwen weights; accept only manifest-matching bytes."""
import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote

from manage import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Directory containing the preserved source-manifest.json")
    args = parser.parse_args()
    files = json.loads((args.model / "source-manifest.json").read_text())["Data"]["Files"]
    for item in files:
        if item["Type"] != "blob":
            continue
        relative = Path(item["Path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise SystemExit("Unsafe manifest path")
        target = args.model / relative
        if target.exists() and target.stat().st_size == item["Size"] and sha256(target) == item["Sha256"]:
            print(f"Verified {relative}", flush=True)
            continue
        partial = target.with_name(target.name + ".part")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if partial.exists() or target.stat().st_size >= item["Size"]:
                raise SystemExit(f"Unexpected existing file; inspect it before retrying: {target}")
            os.replace(target, partial)
        url = "https://modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/" + quote(str(relative))
        print(f"Downloading {relative}", flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "30",
                        "--silent", "--show-error", "--continue-at", "-", "--output", str(partial), url], check=True)
        if partial.stat().st_size != item["Size"] or sha256(partial) != item["Sha256"]:
            raise SystemExit(f"Source no longer matches recorded manifest: {relative}; partial file retained")
        os.replace(partial, target)
        print(f"Verified {relative}", flush=True)


if __name__ == "__main__":
    main()
