"""Paths, canonical serialization, and atomic writes for frozen experiment artifacts."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
WORK = Path(os.environ.get("FRECI_WORK", ROOT / ".work"))
OUT = Path(os.environ.get("FRECI_RESULTS", ROOT / "results"))
DATA = Path(os.environ.get("FRECI_DATA", ROOT / "data" / "freci"))
VERSIONS = ("R1", "R3")
SOURCES = ["Author", "Target", "Ally", "Opponent", "Third_Party"]
FRAMES = ["Blame", "Credit", "Exonerate_Blame", "Undermine_Credit", "Framing_Neutral"]
CERTAINTIES = ["Full_Affirmative", "Partial_Affirmative", "Neutral", "Partial_Negative", "Full_Negative"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(packed(obj).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        if lines:
            for v in value:
                f.write(packed(v) + "\n")
        elif isinstance(value, str):
            f.write(value)
        else:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    os.replace(f.name, path)


def keyed(items, key):
    result = {x[key]: x for x in items}
    if len(result) != len(items):
        raise ValueError(f"Duplicate {key}")
    return result


def verify_release(data=DATA):
    manifest = read(EXP / "drive_release.json")
    for name, info in manifest["files"].items():
        if sha(data / name) != info["sha256"]:
            raise ValueError(f"Drive release checksum mismatch: {name}")
    return digest(manifest["files"])
