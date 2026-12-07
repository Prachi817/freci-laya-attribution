"""Per-actor target decisions for a fixed oracle pair: Laya, the large model, and confidence routing between them.

Each allowed actor gets two questions: is it a responsibility target of this claim, and if so, how is it framed.
"""

import argparse
import copy
import os
import re
from pathlib import Path
from .common import DATA, EXP, OUT, WORK, digest, keyed, packed, read, rows, write
from .decisions import cases_for
from .evaluate import references
from .extract import narrator_rule
from .inference import LocalModel, enum, obj, run_cached
from .metrics import complete, f1, matching, target_matches

TARGET = {
    "target": "The claim holds this actor responsible for bringing about the cause or the effect.",
    "not_target": "The actor is only mentioned, affected, or involved in another explanation; this claim assigns it no responsibility.",
}
FRAMING = {
    "Blame": "Responsible for a negative contribution (about 32% of training targets).",
    "Framing_Neutral": "Responsible without praise or blame (about 32%).",
    "Credit": "Responsible for a positive contribution (about 17%).",
    "Exonerate_Blame": "The text explicitly absolves the actor of a negative contribution (about 10%).",
    "Undermine_Credit": "The text explicitly disputes the actor's positive contribution (about 9%).",
}
TASK = """Judge one actor for one causal claim, only from the passage. Several actors can be targets of one claim, and many mentioned actors are not targets."""
QUESTIONS = {
    "target": "Does this claim hold the actor responsible?",
    "framing": "If the actor is a target, how does the claim frame its contribution?",
}
HINT = "First decide whether the claim presents the effect as good or bad. Contributing to a bad effect is Blame, to a good effect is Credit; use Framing_Neutral only when the claim takes no side."


def train_actor_examples(k=2, cap=720):
    """Worked per-actor answers for training-topic claims, with candidates built as in prepare.py."""
    train = set(read(EXP / "published_topic_splits.json")["train"])
    docs = {d["document_id"]: d for d in rows(DATA / "R1" / "documents.jsonl")}
    targets = keyed(rows(DATA / "R1" / "targets.jsonl"), "target_id")
    claims = [c for c in rows(DATA / "R1" / "causal_claims.jsonl") if docs[c["document_id"]]["topic_id"] in train]
    out = []
    for c in sorted(claims, key=lambda c: digest(["actor-examples-v1", c["claim_id"]])):
        ts = [targets[i] for i in c["target_ids"]]
        rel = c["relation"]
        if c["issuer"]["name"] or not 2 <= len(ts) <= 3 or not rel["cause"]["trigger"] or not rel["effect"]["trigger"]:
            continue
        text = docs[c["document_id"]]["text"]
        lo = min(rel[x]["trigger"]["start"] for x in ("cause", "effect"))
        hi = max(rel[x]["trigger"]["end"] for x in ("cause", "effect"))
        if hi - lo > cap // 2:
            continue
        a = max(0, lo - (cap - (hi - lo)) // 2)
        evidence = text[a : a + cap]
        names = {m["text"] for t in ts for m in t["entity"]["mentions"]}
        names.update(re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}\b", evidence)[:3])
        names = sorted(n for n in names if n and n in evidence)
        if len(names) - len(ts) < 1:
            continue
        lines = ["Passage: " + " ".join(evidence.split()[1:-1])]
        lines.append("Claim: " + packed({"cause": rel["cause"]["trigger"]["text"], "effect": rel["effect"]["trigger"]["text"], "issuer": "narrator"}))
        for n in names:
            hit = next((t for t in ts if any(m["text"] == n for m in t["entity"]["mentions"])), None)
            lines.append(f"Actor: {n} -> " + (f"target, {hit['framing']}" if hit else "not_target"))
        out.append("\n".join(lines))
        if len(out) == k:
            return out
    raise ValueError("Not enough training examples")


def states(case):
    """One state per allowed actor; the directed pair and issuer stay fixed."""
    p = case["prediction"]
    claim = {
        "cause": (p["cause"] or {}).get("text", ""),
        "effect": (p["effect"] or {}).get("text", ""),
        "issuer": p["issuer"] or "narrator",
    }
    for name in case["candidate_names"]:
        yield name, "\n".join(["Passage: " + case["evidence"], "Claim: " + packed(claim), "Actor: " + name, TASK])


def laya_decider():
    from .verify import LAYA_REV, laya_predictor
    import laya

    if "FRECI_LAYA" in os.environ:
        import torch

        torch.set_num_threads(4)  # A fine-tuned checkpoint cannot match the frozen hashes.
    else:
        laya_predictor()  # Verifies the checkpoint and records the environment.
    path = Path(
        os.environ.get(
            "FRECI_LAYA",
            Path.home() / ".cache/huggingface/hub/models--convaiinnovations--laya/snapshots" / LAYA_REV / "multilingual",
        )
    )
    model = laya.load(str(path), device="cpu")
    heads = {
        "target": {"type": "choice", "instructions": QUESTIONS["target"], "criteria": TARGET},
        "framing": {"type": "choice", "instructions": QUESTIONS["framing"], "criteria": FRAMING},
    }

    def decide(key, state):
        def generate():
            res = model.predict(state, heads, max_len=4096, head_max_len=768)
            ans = res["answers"]
            return {k: {"choice": ans[k]["choice"], "probabilities": ans[k]["probabilities"]} for k in heads} | {
                "input_tokens": res["usage"].get("input_tokens")
            }

        # A fine-tuned checkpoint (FRECI_LAYA) gets its own cache entries.
        ident = [LAYA_REV, state, heads] + ([str(path)] if "FRECI_LAYA" in os.environ else [])
        c = run_cached("laya_targets2", key, ident, generate)
        return {
            "target": c["target"]["choice"] == "target",
            "confidence": max(c["target"]["probabilities"].values()),
            "framing": c["framing"]["choice"],
            "elapsed_ms": c["elapsed_ms"],
        }

    return decide


def large_framer(model, hint=False):
    """Framing question alone; without the hint it repeats the decider's second call."""

    def frame(key, state):
        r = model.call(
            key + ("|framing-hint" if hint else "|framing"),
            TASK,
            state + "\n" + QUESTIONS["framing"] + (" " + HINT if hint else "") + " " + packed(FRAMING),
            obj({"answer": enum(list(FRAMING))}),
            16,
        )
        return {"framing": (r["value"] or {}).get("answer", "Framing_Neutral"), "elapsed_ms": r["elapsed_ms"]}

    return frame


def large_decider(model):
    frame = large_framer(model)

    def decide(key, state):
        first = model.call(
            key + "|target",
            TASK,
            state + "\n" + QUESTIONS["target"] + " " + packed(TARGET),
            obj({"answer": enum(list(TARGET))}),
            16,
        )
        target = (first["value"] or {}).get("answer") == "target"
        framing, elapsed = None, first["elapsed_ms"]
        if target:
            second = frame(key, state)
            framing, elapsed = second["framing"], elapsed + second["elapsed_ms"]
        return {"target": target, "framing": framing, "elapsed_ms": elapsed}

    return decide


def p_target(laya):
    return laya["confidence"] if laya["target"] else 1 - laya["confidence"]


def rebuild(case, picks):
    """Replace the proposed targets with the selected actors; sources and speakers follow the narrator rule."""
    p = case["prediction"]
    raw = narrator_rule(
        {
            "issuer": p["issuer"] or "",
            "targets": [
                {"entity": n, "framing": f, "source": "Author", "actual_issuer": ""} for n, f in picks.items() if f
            ],
        }
    )
    final = copy.deepcopy(p)
    final["targets"] = [{**t, "actual_issuer": t["actual_issuer"] or None} for t in raw["targets"]]
    return final


def score(cases, refs, finals):
    tp = fp = fn = exact = 0
    for c in cases:
        gold, final = refs[c["window_id"]][0], finals[c["case_id"]]
        m = len(matching(gold["targets"], final["targets"], lambda a, b: target_matches(a, b, True)))
        tp, fp, fn = tp + m, fp + len(final["targets"]) - m, fn + len(gold["targets"]) - m
        exact += complete(gold, final, True)
    return round(f1(tp, fp, fn) or 0, 3), exact


def run(port, split, thresholds, examples="none", limit=None, skip=0, union=None, hint=False):
    ws = keyed(rows(WORK / "oracle_inputs.jsonl"), "window_id")
    refs = references(ws, split)
    cases = [c for c in cases_for("oracle") if c["split"] == split and c["prediction"] is not None]
    if limit or skip:
        # Fixed random order, so a shorter run is a prefix of the full one and skip gives unseen claims.
        cases = sorted(cases, key=lambda c: digest(["subset-v1", c["case_id"]]))[skip:][:limit]
    model = LocalModel("resolver", port)
    laya, large, frame = laya_decider(), large_decider(model), large_framer(model, hint)
    shown = ""
    if examples != "none":
        shown = "Worked examples from other documents:\n\n" + "\n\n".join(train_actor_examples()) + "\n\nNow judge:\n"
    log = []
    for c in cases:
        for name, state in states(c):
            key = c["case_id"] + "|" + digest(name)
            # Examples go to the large model only, or to both models.
            r = {
                "case_id": c["case_id"],
                "actor": name,
                "laya": laya(key, shown + state if examples == "both" else state),
                "large": large(key, shown + state),
            }
            # The wider selection asks the large model for the framing of every selected actor.
            if union is not None and (r["large"]["target"] or p_target(r["laya"]) >= union):
                r["framing"] = frame(key, shown + state)
            log.append(r)
    write(WORK / ("oracle_targets_" + split + ".jsonl"), log, lines=True)

    def arm(route):
        picks, escalated, ms = {c["case_id"]: {} for c in cases}, 0, 0
        for r in log:
            use_large = route(r)
            d = r["large"] if use_large else r["laya"]
            picks[r["case_id"]][r["actor"]] = d["framing"] if d["target"] else None
            escalated += use_large
            ms += r["laya"]["elapsed_ms"] * (route is not ALL_LARGE) + r["large"]["elapsed_ms"] * use_large
        f, exact = score(cases, refs, {c["case_id"]: rebuild(c, picks[c["case_id"]]) for c in cases})
        return {"target_f1": f, "complete": exact, "escalated": escalated, "seconds": round(ms / 1000)}

    ALL_LARGE = lambda r: True
    f, exact = score(cases, refs, {c["case_id"]: c["prediction"] for c in cases})
    arms = {
        "extractor": {"target_f1": f, "complete": exact, "escalated": 0, "seconds": 0},
        "laya_only": arm(lambda r: False),
        "large_only": arm(ALL_LARGE),
    }
    for t in thresholds:
        arms[f"laya_router@{t}"] = arm(lambda r, t=t: r["laya"]["confidence"] < t)
    if union is not None:
        both = lambda r: r["large"]["target"] or p_target(r["laya"]) >= union
        for name, use in [(f"union@{union}", both), (f"laya@{union}+framing", lambda r: p_target(r["laya"]) >= union)]:
            picks, calls, ms = {c["case_id"]: {} for c in cases}, 0, 0
            for r in log:
                picks[r["case_id"]][r["actor"]] = r["framing"]["framing"] if use(r) else None
                calls += use(r)
                ms += r["laya"]["elapsed_ms"] + r["large"]["elapsed_ms"] * (use is both) + (r["framing"]["elapsed_ms"] if use(r) else 0)
            f, exact = score(cases, refs, {c["case_id"]: rebuild(c, picks[c["case_id"]]) for c in cases})
            arms[name] = {"target_f1": f, "complete": exact, "escalated": calls, "seconds": round(ms / 1000)}
    write(OUT / ("target_decisions_" + split + ".json"), {"split": split, "claims": len(cases), "actors": len(log), "arms": arms})
    for name, a in arms.items():
        print(
            f"{name:18} target F1 {a['target_f1']:<6} complete {a['complete']}/{len(cases)}"
            f"  escalated {a['escalated']}/{len(log)}  {a['seconds']} s"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18947)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--thresholds", type=float, nargs="*", default=[0.55, 0.65, 0.75])
    ap.add_argument("--examples", choices=["none", "large", "both"], default="none", help="who sees worked per-actor answers from training topics")
    ap.add_argument("--limit", type=int, help="score a fixed random subset of this many claims")
    ap.add_argument("--skip", type=int, default=0, help="skip this many claims of the fixed order first")
    ap.add_argument("--union", type=float, help="also select actors with Laya target probability at least this; the large model frames them")
    ap.add_argument("--hint", action="store_true", help="add the good-or-bad effect hint to the large model's framing question")
    a = ap.parse_args()
    run(a.port, a.split, a.thresholds, a.examples, a.limit, a.skip, a.union, a.hint)
