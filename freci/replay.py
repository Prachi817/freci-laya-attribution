"""Replay the delivered study in an isolated directory using frozen model calls and Drive data."""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import ROOT, OUT, WORK, rows, write


def reconstruct(source):
    from .prepare import prepare
    from .evaluate import lock, score
    from .challenge import prepare as make_pairs, score as score_pairs

    prepare()
    cs = rows(source / "case_ledger.jsonl")
    extraction = rows(source / "extraction_ledger.jsonl")
    fields = [
        "case_id",
        "window_id",
        "prediction",
        "raw_prediction",
        "grounding_error",
        "confidence",
        "candidate_names",
        "call_signature",
    ]
    for tr in ("actual", "oracle"):
        items = [c for c in cs if c["track"] == tr]
        write(WORK / (tr + "_proposals.jsonl"), [{k: c[k] for k in fields} for c in items], lines=True)
        write(
            WORK / (tr + "_extraction.jsonl"),
            [
                {k: v for k, v in w.items() if k not in ("document_id", "article_id")}
                for w in extraction
                if w["track"] == tr
            ],
            lines=True,
        )
        for stage, key in [("laya", "laya"), ("resolver", "large")]:
            write(WORK / (tr + "_" + stage + ".jsonl"), [c[key] for c in items], lines=True)
    lock()
    score()
    make_pairs()
    cjs = rows(source / "binding_challenge_judgments.jsonl")
    for stage, key in [("laya", "laya"), ("resolver", "large")]:
        write(WORK / ("challenge_" + stage + ".jsonl"), [c[key] for c in cjs], lines=True)
    score_pairs()
    from .export import export
    from .review import packet
    from .metrics import complete
    from .evaluate import references
    from .common import keyed

    export("laya_router", OUT / "predictions")
    packet()
    for f in sorted((source / "predictions").glob("*/*.jsonl")):
        if f.read_bytes() != (OUT / f.relative_to(source)).read_bytes():
            raise ValueError("Mismatch in prediction export")
    dev_gold = references(keyed(rows(WORK / "oracle_inputs.jsonl"), "window_id"), "dev")
    for r in rows(source / "full_schema_dev.jsonl"):
        g = dev_gold[r["window_id"]][0]
        if (
            complete(g, r["final_prediction"]) != r["exact"]
            or complete(g, r["final_prediction"], True) != r["relaxed"]
        ):
            raise ValueError("Development repair score mismatch")
    for name in [
        "locked_policy.json",
        "candidate_coverage.json",
        "outcomes.jsonl",
        "binding_challenge.csv",
        "subgroups.csv",
        "blind_review.jsonl",
    ]:
        if (OUT / name).read_bytes() != (source / name).read_bytes():
            raise ValueError(f"Replay differs: {name}")
    ignore = {"policy_ms", "total_ms", "incremental_ms", "window_median_ms", "window_p95_ms"}

    def scores(path):
        with path.open() as f:
            return [{k: v for k, v in r.items() if k not in ignore} for r in csv.DictReader(f)]

    if scores(OUT / "comparison.csv") != scores(source / "comparison.csv"):
        raise ValueError("Main comparison differs")
    print(
        "PASS — identical decisions, denominators, quality metrics, call counts, model times and paired challenge results."
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated":
        reconstruct(Path(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory(prefix="freci-replay-") as tmp:
            env = {
                **os.environ,
                "FRECI_WORK": str(Path(tmp) / "work"),
                "FRECI_RESULTS": str(Path(tmp) / "results"),
            }
            subprocess.run(
                [sys.executable, "-m", "freci.replay", "--isolated", str(OUT.resolve())],
                env=env,
                cwd=ROOT,
                check=True,
            )
