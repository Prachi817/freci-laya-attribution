"""Local generation and content-addressed call records. No annotation store is opened here."""

import json
import fcntl
import os
import time
import urllib.request

from .common import EXP, WORK, read, write, packed, digest


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def arr(items):
    return {"type": "array", "items": items}


def enum(values):
    return {"enum": list(values)}


def run_cached(stage, case_id, identity, compute):
    signature = digest([stage, identity])
    path = WORK / "calls" / stage / (digest([case_id, signature]) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _read_or_compute(path, stage, case_id, signature, compute)


def _read_or_compute(path, stage, case_id, signature, compute):
    if path.is_file():
        x = read(path)
        if x["signature"] != signature or x["case_id"] != case_id:
            raise ValueError("Call cache identity mismatch")
        return x
    started = time.perf_counter()
    value = compute()
    entry = {
        "stage": stage,
        "case_id": case_id,
        "signature": signature,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
        **value,
    }
    write(path, entry)
    return entry


class LocalModel:
    def __init__(self, stage, port):
        self.stage = stage
        self.url = f"http://127.0.0.1:{port}"
        # FRECI_<STAGE>_MODEL swaps in another models.json entry, e.g. the resolver as extractor.
        model = os.environ.get("FRECI_" + stage.upper() + "_MODEL", stage)
        self.alias = "freci-" + model
        self.files = read(EXP / "models.json")[model]
        self.revision = [f["sha256"] for f in self.files]
        # Fail before writing any rows if the required worker is absent or misconfigured.
        with urllib.request.urlopen(self.url + "/v1/models", timeout=15) as reply:
            models = json.load(reply)["data"]
        if self.alias not in [m["id"] for m in models]:
            raise ValueError(f"Expected model alias {self.alias}")

    def call(self, case_id, system, message, schema, max_tokens):
        prompt = (
            "<|im_start|>system\n"
            + system
            + "<|im_end|>\n<|im_start|>user\n"
            + message
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        payload = {
            "prompt": prompt,
            "json_schema": schema,
            "temperature": 0,
            "seed": 13,
            "n_predict": max_tokens,
            "cache_prompt": False,
            "stop": ["<|im_end|>"],
            "stream": False,
        }
        ident = [self.revision, read(EXP / "models.json")["runtime"], payload]

        def generate():
            req = urllib.request.Request(
                self.url + "/completion",
                data=packed(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as reply:
                raw = json.load(reply)
            txt = raw["content"]
            failure = None
            try:
                if raw.get("stop_type") == "limit" or raw.get("stopped_limit") or raw.get("truncated"):
                    raise ValueError("token or context limit")
                value = json.loads(txt)
            except ValueError as e:
                value = None
                failure = str(e)
            return {
                "model_revision": self.revision,
                "prompt_revision": digest([system, schema]),
                "raw": txt,
                "value": value,
                "error": failure,
                "input_tokens": raw.get("tokens_evaluated"),
                "output_tokens": raw.get("tokens_predicted"),
                "timings": raw.get("timings"),
                "stop_type": raw.get("stop_type"),
                "estimated_cost_usd": None,
            }

        return run_cached(self.stage, case_id, ident, generate)
