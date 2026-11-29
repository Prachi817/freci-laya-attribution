"""Prepare a blind review queue and reconcile two separately completed copies."""

import argparse
from collections import defaultdict
from pathlib import Path
from .common import EXP, OUT, read, rows, write, keyed, digest
from .decisions import cases_for

LABELS = ("supported", "contradicted", "insufficient")
FIELDS = (
    "judgment",
    "issuer_correct",
    "target_set_correct",
    "target_sources_correct",
    "certainty_correct",
    "framing_correct",
)


def packet():
    cfg = read(EXP / "pilot.json")
    by_topic = defaultdict(list)
    for c in cases_for("actual"):
        by_topic[c["topic"]].append(c)
    # Round-robin selection based only on the topic and stable ID. Keep sparse groups represented.
    ordered = [
        sorted(items, key=lambda c: digest([cfg["seed"], "review", c["case_id"]]))
        for _, items in sorted(by_topic.items())
    ]
    sample = [pool[i] for i in range(max(map(len, ordered))) for pool in ordered if i < len(pool)][:80]
    result = []
    for c in sample:
        result.append(
            {
                "case_id": c["case_id"],
                "topic": c["topic"],
                "release": c["release"],
                "document_id": c["document_id"],
                "text_language": c["language"],
                "source_language": c["source_language"],
                "evidence": c["evidence"],
                "proposed_claim": {k: v for k, v in c["raw_prediction"].items() if k != "confidence"},
                "reviewer_id": "",
                "judgment": "",
                "issuer_correct": None,
                "target_set_correct": None,
                "target_sources_correct": None,
                "certainty_correct": None,
                "framing_correct": None,
                "evidence_note": "",
                "alternative_reading": "",
            }
        )
    write(OUT / "blind_review.jsonl", result, lines=True)
    print(len(result), "blind review items")


def reconcile(a, b, out):
    expected = keyed(rows(OUT / "blind_review.jsonl"), "case_id")
    reviewers = []
    for file in (a, b):
        data = keyed(rows(file), "case_id")
        if set(data) != set(expected):
            raise ValueError("Review does not cover the frozen packet")
        identities = {x["reviewer_id"].strip() for x in data.values()}
        if len(identities) != 1 or not next(iter(identities)):
            raise ValueError("Identify each reviewer")
        for i, x in data.items():
            if any(x[k] != expected[i][k] for k in ["evidence", "proposed_claim", "document_id"]):
                raise ValueError("Review material changed")
            if x["judgment"] not in LABELS or not x["evidence_note"].strip():
                raise ValueError("Incomplete judgment")
            if any((type(x[k]) is not bool and x[k] != "uncertain") for k in FIELDS[1:]):
                raise ValueError("Incomplete binding review")
        reviewers.append((identities.pop(), data))
    if reviewers[0][0] == reviewers[1][0]:
        raise ValueError("Need distinct independent reviewers")
    queue = []
    for i in expected:
        aa, bb = (reviewers[j][1][i] for j in (0, 1))
        mismatch = [k for k in FIELDS if aa[k] != bb[k]]
        queue.append(
            {
                "case_id": i,
                "review_a": aa,
                "review_b": bb,
                "disagreements": mismatch,
                "status": "needs_adjudication" if mismatch else "agreed",
                "adjudication": None,
            }
        )
    write(out, queue, lines=True)
    print(len(queue), "paired reviews;", sum(bool(x["disagreements"]) for x in queue), "need adjudication")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--returns", nargs=2, type=Path)
    ap.add_argument("--out", type=Path, default=OUT / "adjudication_queue.jsonl")
    args = ap.parse_args()
    if args.returns:
        reconcile(*args.returns, args.out)
    else:
        packet()
