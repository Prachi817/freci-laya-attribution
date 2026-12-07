"""Training rows for fine-tuning Laya on per-actor target decisions, from training topics only.

Each row is one actor of one gold claim, in the prompt format freci.targets shows at test time, with candidates built as
in prepare.py. Train it with `laya-train --data <work>/laya_train.jsonl --eval <work>/laya_heldout.jsonl --out <dir>`.
"""

import argparse
import re
from .common import DATA, EXP, WORK, digest, keyed, read, rows, write
from .metrics import actor
from .targets import FRAMING, QUESTIONS, TARGET, states

HEADS = {
    "target": {"type": "choice", "instructions": QUESTIONS["target"], "criteria": TARGET},
    "framing": {"type": "choice", "instructions": QUESTIONS["framing"], "criteria": FRAMING},
}


def evidence(text, triggers, cap):
    """The oracle passage around both triggers, as prepare.py cuts it."""
    lo, hi = min(m["start"] for m in triggers), max(m["end"] for m in triggers)
    if hi - lo <= cap:
        a = max(0, lo - (cap - (hi - lo)) // 2)
        bounds = [(a, min(len(text), a + cap))]
    else:
        bounds = [
            (max(0, m["start"] - cap // 4), min(len(text), m["end"] + cap // 4))
            for m in sorted(triggers, key=lambda s: s["start"])
        ]
    return " […] ".join(text[a:b] for a, b in bounds)


def build(heldout=4):
    cfg = read(EXP / "pilot.json")
    train = sorted(read(EXP / "published_topic_splits.json")["train"])
    held = set(sorted(train, key=lambda t: digest(["laya-heldout-v1", t]))[:heldout])
    docs = {d["document_id"]: d for d in rows(DATA / "R1" / "documents.jsonl")}
    targets = keyed(rows(DATA / "R1" / "targets.jsonl"), "target_id")
    out = {"train": [], "heldout": []}
    for c in rows(DATA / "R1" / "causal_claims.jsonl"):
        d = docs[c["document_id"]]
        if d["topic_id"] not in train:
            continue
        rel, ts = c["relation"], [targets[i] for i in c["target_ids"]]
        triggers = [rel[k]["trigger"] for k in ("cause", "effect") if rel[k]["trigger"]]
        if not triggers:
            continue
        ev = evidence(d["text"], triggers, cfg["window_characters"][d["text_language"]])
        names = {m["text"] for t in ts for m in t["entity"]["mentions"]}
        names.update(x["text"] for x in [c["issuer"].get("mention")] + [t["actual_issuer"].get("mention") for t in ts] if x)
        names.update(re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}\b", ev)[:3])
        case = {
            "evidence": ev,
            "candidate_names": sorted(n for n in names if n and n in ev),
            "prediction": {
                "cause": rel["cause"]["trigger"],
                "effect": rel["effect"]["trigger"],
                "issuer": c["issuer"]["name"] or None,
            },
        }
        gold = [{"name": t["entity"]["name"], "mentions": [m["text"] for m in t["entity"]["mentions"]], "framing": t["framing"]} for t in ts]
        for name, state in states(case):
            hit = next((g for g in gold if actor(g, name, True)), None)
            expected = {"target": "target"} | {"framing": hit["framing"]} if hit else {"target": "not_target"}
            out["heldout" if d["topic_id"] in held else "train"].append({"state": state, "questions": HEADS, "expected": expected})
    for split, data in out.items():
        write(WORK / f"laya_{split}.jsonl", data, lines=True)
        pos = sum(r["expected"]["target"] == "target" for r in data)
        print(f"{split}: {len(data)} actors, {pos} targets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", type=int, default=4, help="training topics kept out for the trainer's own evaluation")
    build(ap.parse_args().heldout)
