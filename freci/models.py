"""Verify or download pinned model files and start a local llama.cpp worker."""

import argparse
import os
import platform
import subprocess
import tarfile
import tempfile
from pathlib import Path

from .common import ROOT, EXP, read, sha

CACHE = Path(os.environ.get("FRECI_MODELS", ROOT / ".models"))


def fetch(entry):
    target = CACHE / entry["file"]
    if target.exists() and sha(target) == entry["sha256"]:
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            ["curl", "-L", "--fail", "--show-error", "--retry", "2", "-o", str(tmp_path), entry["url"]],
            check=True,
        )
        if sha(tmp_path) != entry["sha256"]:
            raise ValueError("Downloaded file checksum mismatch")
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["fetch", "serve", "check"])
    ap.add_argument("stage", nargs="?", choices=["extractor", "resolver"])
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    spec = read(EXP / "models.json")
    mac = platform.system() == "Darwin" and platform.machine() == "arm64"
    for stage in [a.stage] if a.stage else ["extractor", "resolver"]:
        for entry in spec[stage]:
            if a.action == "fetch":
                fetch(entry)
            elif sha(CACHE / entry["file"]) != entry["sha256"]:
                raise ValueError("Bad model: " + entry["file"])
    if a.action == "fetch" and mac:
        archive = fetch(spec["runtime"][0])
        with tarfile.open(archive) as tf:
            tf.extractall(CACHE, filter="data")
    if a.action == "serve":
        if not a.stage:
            ap.error("serve requires extractor or resolver")
        binary = os.environ.get("LLAMA_SERVER", str(CACHE / "llama-b12110/llama-server"))
        port = a.port or (18941 if a.stage == "extractor" else 18947)
        os.execvp(
            binary,
            [
                binary,
                "-m",
                str(CACHE / spec[a.stage][0]["file"]),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                "4096",
                "-np",
                "1",
                "--no-ui",
                "--no-warmup",
                "--alias",
                "freci-" + a.stage,
            ],
        )


if __name__ == "__main__":
    main()
