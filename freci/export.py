"""Export delivered claims in the Drive release's normalized claim and target tables."""

import argparse
from collections import defaultdict
from pathlib import Path
from .common import DATA, OUT, WORK, VERSIONS, rows, keyed, write, digest, verify_release


def export(arm, destination):
    verify_release()
    w = keyed(rows(WORK / "actual_inputs.jsonl"), "window_id")
    outputs = [x for x in rows(OUT / "outcomes.jsonl") if x["track"] == "actual" and x["arm"] == arm]
    if not outputs:
        raise ValueError("Unknown arm or empty output ledger")
    counts = {}
    for v in VERSIONS:
        doc = keyed(rows(DATA / v / "documents.jsonl"), "document_id")
        segments = defaultdict(list)
        for s in rows(DATA / v / "segments.jsonl"):
            segments[s["document_id"]].append(s)
        cc, tt, events = [], [], {}
        for o in outputs:
            a = w[o["window_id"]]
            p = o["final_prediction"]
            if a["release"] != v or not p:
                continue
            did = a["document_id"]
            text = doc[did]["text"]
            c_id = "pred_" + digest([arm, o["case_id"]])[:24]

            def mentions(name):
                if not name:
                    return []
                ans = []
                at = a["start"]
                while (start := text.find(name, at, a["end"])) != -1:
                    ans.append({"text": name, "start": start, "end": start + len(name)})
                    at = start + len(name)
                if not ans:
                    raise ValueError("Emitted actor cannot be grounded in the frozen passage")
                return ans

            def issuer(name):
                ms = mentions(name)
                # Attribution is to an entity identity. Choose the closest literal occurrence to either endpoint for a pointer.
                positions = [p[k]["start"] for k in ["cause", "effect"] if p[k]]
                return {
                    "name": name,
                    "mention": (
                        min(ms, key=lambda m: min(abs(m["start"] - i) for i in positions)) if ms else None
                    ),
                }

            rel = {}
            bindings = []
            for k in ("cause", "effect"):
                span = p[k]
                rel[k] = {"trigger": span}
                event_id = None
                if span:
                    event_id = "pred_event_" + digest([did, span])[:24]
                    segs = [
                        s["segment_id"]
                        for s in segments[did]
                        if span["start"] < s["end"] and span["end"] > s["start"]
                    ]
                    events[event_id] = {
                        "event_id": event_id,
                        "document_id": did,
                        "trigger": span,
                        "source_segment_ids": segs,
                    }
                if v == "R1":
                    rel[k]["source_event_id"] = event_id
                    if event_id:
                        bindings.append(
                            {
                                "endpoint": k,
                                "source_event_id": event_id,
                                "event_alignment_ids": [],
                                "english_anchor_ids": [],
                            }
                        )
            tids = []
            for i, t in enumerate(p["targets"]):
                tid = "pred_target_" + digest([c_id, i])[:24]
                tids.append(tid)
                tt.append(
                    {
                        "target_id": tid,
                        "claim_id": c_id,
                        "target_index": i,
                        "document_id": did,
                        "entity": {"name": t["entity"], "mentions": mentions(t["entity"])},
                        "source": t["source"],
                        "framing": t["framing"],
                        "actual_issuer": issuer(t["actual_issuer"]),
                    }
                )
            cc.append(
                {
                    "claim_id": c_id,
                    "document_id": did,
                    "relation": rel,
                    "issuer": issuer(p["issuer"]),
                    "certainty": p["certainty"],
                    "endpoint_bindings": bindings,
                    "target_ids": tids,
                }
            )
        for filename, items in [("causal_claims", cc), ("targets", tt), ("events", list(events.values()))]:
            write(destination / v / (filename + ".jsonl"), items, lines=True)
        counts[v] = {"claims": len(cc), "targets": len(tt), "events": len(events)}
    write(
        destination / "manifest.json",
        {"arm": arm, "track": "actual", "splits": ["dev", "test"], "counts": counts},
    )
    print(arm, counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="laya_router")
    ap.add_argument("--out", type=Path, default=OUT / "predictions")
    args = ap.parse_args()
    export(args.arm, args.out)
