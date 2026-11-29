"""Fingerprint the current code, study configuration, model revisions and delivered outputs."""

import json
import platform
import re
import subprocess
import sys
from collections import Counter

from .common import EXP, OUT, ROOT, WORK, read, rows, sha, verify_release, write


def startup_ms(stage):
    log = WORK / (stage + "-server.log")
    if not log.exists():
        return None
    for line in log.read_text().splitlines():
        if "model loaded" in line:
            m = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", line)
            if m:
                minutes, seconds, millis, micros = map(int, m.groups())
                return 60000 * minutes + 1000 * seconds + millis + micros / 1000
    return None


def capture():
    release_hash = verify_release()
    hardware = {
        "system": platform.platform(),
        "architecture": platform.machine(),
        "python": sys.version.split()[0],
    }
    if sys.platform == "darwin":
        cmd = subprocess.run(
            ["system_profiler", "SPHardwareDataType", "-json"], capture_output=True, text=True
        )
        if cmd.returncode == 0:
            profile = json.loads(cmd.stdout)["SPHardwareDataType"][0]
            hardware.update(
                {k: profile[k] for k in ("chip_type", "physical_memory", "number_processors") if k in profile}
            )
    cfg = read(EXP / "pilot.json")
    cases = rows(OUT / "case_ledger.jsonl")
    windows = rows(OUT / "extraction_ledger.jsonl")
    paired = rows(OUT / "binding_challenge_judgments.jsonl")
    extra = rows(OUT / "full_schema_dev.jsonl")
    active = {
        "extractor": {c["signature"] for c in windows},
        "laya": {c["laya"]["signature"] for c in [*cases, *paired]},
        "resolver": {c["large"]["signature"] for c in [*cases, *paired]} | {c["signature"] for c in extra},
    }
    experiments = {}
    for stage, keys in active.items():
        observed = [read(p) for p in (WORK / "calls" / stage).glob("*.json")]
        excluded = [c for c in observed if c["signature"] not in keys]
        experiments[stage] = {
            "calls_in_final_ledgers": (
                len(windows)
                if stage == "extractor"
                else len(cases) + len(paired) + (len(extra) if stage == "resolver" else 0)
            ),
            "cached_call_records": len(observed),
            "formative_calls_excluded_from_final_arms": len(excluded),
            "formative_ms_excluded": round(sum(c["elapsed_ms"] for c in excluded), 3),
        }
    source_files = [
        *sorted((ROOT / "freci").glob("*.py")),
        *sorted((ROOT / "tests").glob("*.py")),
        *sorted(EXP.glob("*.json")),
        ROOT / "requirements-laya.txt",
    ]
    result_files = [
        p for p in sorted(OUT.rglob("*")) if p.is_file() and p.name not in ("run_manifest.json", ".DS_Store")
    ]
    write(
        OUT / "run_manifest.json",
        {
            "study": cfg["seed"],
            "release_manifest_hash": release_hash,
            "release_source": read(EXP / "drive_release.json").get("source", "locally verified release"),
            "hardware": hardware,
            "generation": {
                "runtime": read(EXP / "models.json"),
                "build": "b12110 / cd959bae9",
                "context": 4096,
                "parallel_slots": 1,
                "sampling": "greedy",
                "seed": 13,
                "prompt_cache_requested": False,
                "device_selection": "llama.cpp automatic, Mac arm64 Metal build",
                "price_usd": None,
            },
            "laya": read(WORK / "laya_environment.json"),
            "laya_files": read(EXP / "laya_model.json"),
            "model_startup_ms": {
                "extractor": startup_ms("extractor"),
                "resolver": startup_ms("resolver"),
                "laya_latest_process": read(WORK / "laya_environment.json")["load_ms"],
            },
            "scope": {
                "actual_and_oracle_proposals": dict(Counter(c["track"] for c in cases)),
                "natural_windows": sum(w["track"] == "actual" for w in windows),
                "paired_presentations": len(paired),
                "exploratory_full_schema_development_cases": len(extra),
                "independent_human_returns": 0,
            },
            "local_call_cache": experiments,
            "code_and_config_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_files},
            "result_sha256": {str(p.relative_to(OUT)): sha(p) for p in result_files},
        },
    )
    print(f"Fingerprinted {len(source_files)} code/configuration files and {len(result_files)} result files.")


if __name__ == "__main__":
    capture()
