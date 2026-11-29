"""Materialize matched all-large and Laya judgments once, then replay routing policies."""

import argparse
import importlib.metadata
import os
import time
from pathlib import Path
from .common import EXP, WORK, read, write, digest, sha, packed
from .decisions import cases_for, choices, model_state, VERIFIER_TASK, TRIAGE
from .inference import LocalModel, enum, obj, run_cached

LAYA_REV = "7b928d828b7b0e022f929d9bd2e44165aa270148"
LAYA_SHA = "9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204"


def laya_predictor():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    import laya

    path = Path(
        os.environ.get(
            "FRECI_LAYA",
            Path.home()
            / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots"
            / LAYA_REV
            / "multilingual",
        )
    )
    checkpoint = read(EXP / "laya_model.json")
    if checkpoint["revision"] != LAYA_REV or checkpoint["files"]["model.safetensors"] != LAYA_SHA:
        raise ValueError("Laya revision does not match the frozen experiment")
    for name, expected in checkpoint["files"].items():
        if sha(path / name) != expected:
            raise ValueError("Laya checkpoint mismatch: " + name)
    version = importlib.metadata.version("laya")
    if version != "0.4.17":
        raise ValueError("Reproduction requires laya==0.4.17")
    torch.set_num_threads(4)
    start = time.perf_counter()
    model = laya.load(str(path), device="cpu")
    environment = {
        "package": version,
        "torch": torch.__version__,
        "checkpoint": LAYA_REV,
        "sha256": LAYA_SHA,
        "device": "cpu",
        "threads": 4,
        "batch_size": 1,
        "load_ms": (time.perf_counter() - start) * 1000,
    }
    write(WORK / "laya_environment.json", environment)

    def decide(case):
        opts = choices(case)
        questions = {
            "support": {
                "type": "choice",
                "instructions": "Does the passage support the full original FrECI assignment?",
                "criteria": TRIAGE,
            },
            "action": {
                "type": "choice",
                "instructions": "Which listed complete assignment or disposition best fits the passage?",
                "criteria": opts,
            },
        }
        state = model_state(case)
        # Keep labels and delta definitions in the state as well. The head description has its own token limit.
        state += "\nActions: " + packed(opts) + "\n" + VERIFIER_TASK
        ident = [LAYA_REV, LAYA_SHA, version, environment["threads"], state, questions, 4096, 768]

        def generate():
            res = model.predict(state, questions, max_len=4096, head_max_len=768)
            usage = res["usage"]
            if (
                usage.get("truncated")
                or usage.get("state_tokens_dropped", 0)
                or usage.get("truncated_questions")
            ):
                return {
                    "choice": "unresolved",
                    "triage": "insufficient",
                    "score": None,
                    "error": "input truncated",
                    "raw": res,
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": 0,
                }
            ans = res["answers"]
            return {
                "choice": ans["action"]["choice"],
                "triage": ans["support"]["choice"],
                "score": ans["support"]["probabilities"]["supported"],
                "error": None,
                "raw": res,
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": 0,
            }

        c = run_cached("laya", case["case_id"], ident, generate)
        return {k: v for k, v in c.items() if k != "raw"} | {
            "model_revision": LAYA_REV,
            "prompt_revision": digest([VERIFIER_TASK, TRIAGE, "choice-v1"]),
        }

    return decide


def run(stage, port, tracks):
    if stage == "laya":
        decide = laya_predictor()
    else:
        model = LocalModel("resolver", port)

        def decide(case):
            opts = choices(case)
            c = model.call(
                case["case_id"],
                VERIFIER_TASK,
                model_state(case) + "\nActions: " + packed(opts),
                obj({"choice": enum(opts)}),
                28,
            )
            choice = (c["value"] or {}).get("choice", "unresolved")
            return {k: v for k, v in c.items() if k not in ("raw", "value", "timings")} | {"choice": choice}

    for track in tracks:
        cases = cases_for(track)
        output = []
        for case in cases:
            c = decide(case)
            if c["choice"] not in case["options"]:
                raise ValueError("Invalid action")
            output.append({**c, "case_id": case["case_id"], "menu_hash": digest(case["options"])})
        write(WORK / (track + "_" + stage + ".jsonl"), output, lines=True)
        print(stage, track, len(output), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["laya", "resolver"])
    ap.add_argument("--track", choices=["actual", "oracle", "challenge"], action="append")
    ap.add_argument("--port", type=int, default=18947)
    a = ap.parse_args()
    run(a.stage, a.port, a.track or ["actual", "oracle"])
