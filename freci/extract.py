"""Frozen extractive prompt for a raw-text track and a separate gold-candidate diagnostic."""

import argparse
import copy
import json
import re
from .common import CERTAINTIES, DATA, EXP, FRAMES, SOURCES, WORK, digest, read, rows, write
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

GUIDE = """Label frequencies in training data: about 83% of claims are told by the narrator (issuer ""), about 84% of targets have source Author with actual_issuer "", and almost all certainty is Full_Affirmative or Partial_Affirmative (Partial when hedged, e.g. may, partly, contributed). A claim usually has one to three targets; list every actor the passage holds responsible, not only the most prominent. Use Blame, Credit or Framing_Neutral unless the text explicitly absolves or disputes credit. Name a speaker only when the passage attributes the explanation to them (said, argued, claimed, accused)."""

RULE = """Speaker rule for every target: if the claim issuer is "" (narrator), each target must have source Author and actual_issuer "". If the issuer is a named speaker, each target's actual_issuer is that same speaker and its source is Target, Ally, Opponent or Third_Party relative to that speaker, never Author."""


def train_examples(k=3, margin=120, limit=520):
    """Deterministic worked examples from training topics only; dev and test text never enters the prompt."""
    train = set(read(EXP / "published_topic_splits.json")["train"])
    docs = {d["document_id"]: d for d in rows(DATA / "R1" / "documents.jsonl")}
    targets = {}
    for t in rows(DATA / "R1" / "targets.jsonl"):
        targets.setdefault(t["claim_id"], []).append(t)
    picked, named = [], 0
    claims = [c for c in rows(DATA / "R1" / "causal_claims.jsonl") if docs[c["document_id"]]["topic_id"] in train]
    for c in sorted(claims, key=lambda c: digest(["fewshot-v1", c["claim_id"]])):
        ts = sorted(targets.get(c["claim_id"], []), key=lambda t: t["target_index"])
        rel = c["relation"]
        if not 1 <= len(ts) <= 3 or not rel["cause"]["trigger"] or not rel["effect"]["trigger"]:
            continue
        if any(not t["entity"]["mentions"] or (t["actual_issuer"]["name"] and not t["actual_issuer"]["mention"]) for t in ts):
            continue
        if c["issuer"]["name"] and not c["issuer"]["mention"]:
            continue
        # Two narrator claims and one claim with a named speaker.
        if bool(c["issuer"]["name"]) != (len(picked) == k - 1 and not named):
            continue
        spans = [rel[k]["trigger"] for k in ("cause", "effect")] + [t["entity"]["mentions"][0] for t in ts]
        spans += [x["mention"] for x in [c["issuer"], *[t["actual_issuer"] for t in ts]] if x["mention"]]
        text = docs[c["document_id"]]["text"]
        a = max(0, min(x["start"] for x in spans) - margin)
        b = min(len(text), max(x["end"] for x in spans) + margin)
        if b - a > limit:
            continue
        mention = lambda x: x["mention"]["text"] if x["mention"] else ""
        answer = {
            "actors": [t["entity"]["mentions"][0]["text"] for t in ts],
            "claims": [
                {
                    "cause": rel["cause"]["trigger"]["text"],
                    "effect": rel["effect"]["trigger"]["text"],
                    "issuer": mention(c["issuer"]),
                    "certainty": c["certainty"],
                    "targets": [
                        {
                            "entity": t["entity"]["mentions"][0]["text"],
                            "framing": t["framing"],
                            "source": t["source"],
                            "actual_issuer": mention(t["actual_issuer"]),
                        }
                        for t in ts
                    ],
                    "confidence": "high",
                }
            ],
        }
        words = text[a:b].split()
        words = words[a > 0 : len(words) - (b < len(text))]
        picked.append("Passage:\n" + " ".join(words) + "\nAnswer: " + json.dumps(answer, ensure_ascii=False))
        named += bool(c["issuer"]["name"])
        if len(picked) == k:
            return picked
    raise ValueError("Not enough training examples")


def narrator_rule(raw):
    """Training-data speaker consistency: narrator claims give every target source Author and no
    speaker (97% of train targets); a named speaker is every target's actual issuer (548/548)."""
    raw = copy.deepcopy(raw)
    for t in raw["targets"]:
        if not raw["issuer"]:
            t["source"], t["actual_issuer"] = "Author", ""
        else:
            t["actual_issuer"] = raw["issuer"]
    return raw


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


def run(port, fewshot=False, rule=False, rule_prompt=False):
    model = LocalModel("extractor", port)
    system = PROMPT
    if fewshot:
        # Each example shows one claim; the real passage may hold none or several.
        system += "\n\n" + GUIDE + "\n\nWorked examples from other documents:\n\n" + "\n\n".join(train_examples())
    if rule_prompt:
        system += "\n\n" + RULE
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
            call = model.call(w["window_id"], system, message, schema, 950)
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
                model_raw = raw
                if rule:
                    raw = narrator_rule(raw)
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
                        "model_prediction": model_raw,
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
    ap.add_argument("--fewshot", action="store_true", help="add label guidance and training-topic examples")
    ap.add_argument("--narrator-rule", action="store_true", help="make target speakers consistent with the issuer")
    ap.add_argument("--narrator-prompt", action="store_true", help="state the speaker rule in the prompt")
    a = ap.parse_args()
    run(a.port, a.fewshot, a.narrator_rule, a.narrator_prompt)
