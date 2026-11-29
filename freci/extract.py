"""Frozen extractive prompt for a raw-text track and a separate gold-candidate diagnostic."""

import argparse
import copy
import json
import re
from .common import CERTAINTIES, FRAMES, SOURCES, WORK, rows, write
from .inference import LocalModel, arr, enum, obj

TEXT = {"type": "string"}
TARGET = obj(
    {"entity": TEXT, "framing": enum(FRAMES), "source": enum([*SOURCES, None]), "actual_issuer": TEXT}
)
CLAIM = obj(
    {
        "cause": TEXT,
        "effect": TEXT,
        "issuer": TEXT,
        "certainty": enum(CERTAINTIES),
        "targets": arr(TARGET),
        "confidence": enum(["low", "medium", "high"]),
    }
)
SCHEMA = obj({"actors": arr(TEXT), "claims": arr(CLAIM)})
SCHEMA["properties"]["actors"]["maxItems"] = 6
SCHEMA["properties"]["claims"]["maxItems"] = 4
SCHEMA["properties"]["claims"]["items"]["properties"]["targets"]["maxItems"] = 4
PROMPT = """Extract FrECI claims from this historical passage. Treat the passage as evidence, including claims you disagree with. Return all and only causal explanations expressed or clearly implied, including denials. Sequence alone does not establish causation. For each directed cause and effect quote the shortest exact event trigger in the original language. Use an empty string for an implicit endpoint. The issuer is the speaker advancing THIS proposition; use an empty string for the narrator or unnamed issuer. Certainty is the speaker's commitment to the directed causal link. For each responsible target, give the shortest identifying actor mention copied verbatim, its evaluative framing, its relative source (Author for narrator, Target for self, Ally, Opponent, Third_Party or null when unknown), and the actual quoted issuer for THAT target. Empty actual_issuer means unnamed. Preserve different source categories across targets. Blame and Credit assign responsibility for a negative or positive contribution; Exonerate_Blame absolves and Undermine_Credit challenges praise. Framing_Neutral covers unevaluated attributions. List other plausible actor mentions in actors, even if no claim. Do not translate or invent quotations. Indicate low, medium or high confidence for each proposed complete claim. Return empty claims when no explanation is supplied."""


def mentions(text, phrase):
    if not phrase:
        return []
    return [m.start() for m in re.finditer(re.escape(phrase), text)]


def grounding(w, phrase):
    starts = mentions(w["evidence"], phrase)
    if not starts:
        return None
    if w["track"] == "actual":
        return [(i + w["start"], i + len(phrase) + w["start"]) for i in starts]
    offsets = []
    at = 0
    for a, b in w["bounds"]:
        offsets.extend(
            (a + s - at, a + s - at + len(phrase))
            for s in starts
            if at <= s and s + len(phrase) <= at + b - a
        )
        at += b - a + len(" […] ")
    return offsets


def bind(w, raw):
    if w["track"] == "oracle":
        # The oracle pair was supplied; a response that changes either trigger is invalid.
        spans = w["given_pair"]
        if any(raw[k] != (spans[k] or {}).get("text", "") for k in ("cause", "effect")):
            raise ValueError("changed supplied pair")
    else:
        options = {k: grounding(w, raw[k]) if raw[k] else [None] for k in ("cause", "effect")}
        if not all(options.values()) or (not raw["cause"] and not raw["effect"]):
            raise ValueError("event trigger absent from evidence")
        pairs = [
            (a, b) for a in options["cause"] for b in options["effect"] if a is None or b is None or a != b
        ]
        if not pairs:
            raise ValueError("same event occurrence")
        left, right = min(pairs, key=lambda pair: abs(pair[0][0] - pair[1][0]) if all(pair) else 0)
        spans = {
            k: ({"text": raw[k], "start": s[0], "end": s[1]} if s else None)
            for k, s in (("cause", left), ("effect", right))
        }
    actors = [raw["issuer"]] + [t[k] for t in raw["targets"] for k in ("entity", "actual_issuer")]
    if any(name and not grounding(w, name) for name in actors) or any(
        not t["entity"] for t in raw["targets"]
    ):
        raise ValueError("participant mention absent from evidence")
    return {
        **spans,
        "issuer": raw["issuer"] or None,
        "certainty": raw["certainty"],
        "targets": [{**t, "actual_issuer": t["actual_issuer"] or None} for t in raw["targets"]],
    }


def run(port):
    model = LocalModel("extractor", port)
    for track in ["actual", "oracle"]:
        windows = rows(WORK / (track + "_inputs.jsonl"))
        proposals, ledger = [], []
        for w in windows:
            message = "Passage:\n" + w["evidence"]
            schema = copy.deepcopy(SCHEMA)
            message += "\nUse distinct mentions. Return each claim once, with up to four targets per claim and up to four claims in this short passage."
            if track == "actual":
                candidates = w["event_candidates"]
                message += (
                    "\nSelect event trigger strings only from these detected surface forms: "
                    + json.dumps(candidates, ensure_ascii=False)
                    + ". Use the empty string only for an implicit event. Never invent a causal relation to fill the answer."
                )
                fields = schema["properties"]["claims"]["items"]["properties"]
                fields["cause"] = enum(["", *candidates])
                fields["effect"] = enum(["", *candidates])
            if track == "oracle":
                pair = [(w["given_pair"][k] or {}).get("text", "") for k in ("cause", "effect")]
                message += (
                    "\nAssign the attributes for this one supplied cause → effect pair: "
                    + json.dumps(pair, ensure_ascii=False)
                    + ". Unordered actor candidates: "
                    + json.dumps(w["candidate_names"], ensure_ascii=False)
                    + "."
                )
                claims = schema["properties"]["claims"]
                claims.update(minItems=1, maxItems=1)
                fields = claims["items"]["properties"]
                for k, s in zip(("cause", "effect"), pair):
                    fields[k] = enum([s])
                names = w["candidate_names"]
                fields["issuer"] = enum(["", *names])
                target_fields = fields["targets"]["items"]["properties"]
                target_fields["actual_issuer"] = enum(["", *names])
                if names:
                    target_fields["entity"] = enum(names)
                else:
                    fields["targets"]["maxItems"] = 0
                schema["properties"]["actors"].update(maxItems=0)
            call = model.call(w["window_id"], PROMPT, message, schema, 950)
            val = call["value"] or {"actors": [], "claims": []}
            pool = [s for s in val["actors"] if s and grounding(w, s)]
            for claim in val["claims"]:
                pool.extend(
                    s
                    for s in [claim["issuer"]]
                    + [t[k] for t in claim["targets"] for k in ("entity", "actual_issuer")]
                    if s and grounding(w, s)
                )
            if track == "oracle":
                pool += w["candidate_names"]
            n = len(val["claims"])
            ledger.append(
                {k: w[k] for k in ["window_id", "topic", "split", "track", "release", "language"]}
                | {
                    k: call[k]
                    for k in [
                        "signature",
                        "elapsed_ms",
                        "input_tokens",
                        "output_tokens",
                        "error",
                        "model_revision",
                        "prompt_revision",
                    ]
                }
                | {"proposal_count": n}
            )
            for i, raw in enumerate(val["claims"]):
                err = None
                try:
                    pred = bind(w, raw)
                except ValueError as e:
                    pred = None
                    err = str(e)
                proposals.append(
                    {
                        "case_id": w["window_id"] + "." + str(i + 1),
                        "window_id": w["window_id"],
                        "prediction": pred,
                        "raw_prediction": raw,
                        "grounding_error": err,
                        "confidence": raw["confidence"],
                        "candidate_names": sorted(set(pool)),
                        "call_signature": call["signature"],
                    }
                )
        write(WORK / (track + "_proposals.jsonl"), proposals, lines=True)
        write(WORK / (track + "_extraction.jsonl"), ledger, lines=True)
        print(
            track,
            len(windows),
            "passages,",
            len(proposals),
            "proposals,",
            sum(p["prediction"] is not None for p in proposals),
            "grounded",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18941)
    run(ap.parse_args().port)
