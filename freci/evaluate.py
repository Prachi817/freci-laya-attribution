"""Lock development policies, then score the held-out pilot without discarding any window."""

import argparse
import csv
import io
import math
import random
import time
from collections import Counter, defaultdict

from .common import EXP, WORK, OUT, CERTAINTIES, read, rows, write, keyed, digest, verify_release
from .decisions import cases_for, phenomena
from .metrics import complete, relation, per_window, bucket, diagnostics, safe, f1, matching, error_tags
from .policy import fit, escalations, matched_random
from .extract import bind


def study(track):
    ws = keyed(rows(WORK / (track + "_inputs.jsonl")), "window_id")
    ex = keyed(rows(WORK / (track + "_extraction.jsonl")), "window_id")
    cs = cases_for(track)
    ls = keyed(rows(WORK / (track + "_laya.jsonl")), "case_id")
    lg = keyed(rows(WORK / (track + "_resolver.jsonl")), "case_id")
    ids = {c["case_id"] for c in cs}
    if ids != set(ls) or ids != set(lg) or set(ws) != set(ex):
        raise ValueError("Incomplete ledger")
    if any(
        ls[c["case_id"]]["menu_hash"] != digest(c["options"])
        or lg[c["case_id"]]["menu_hash"] != digest(c["options"])
        for c in cs
    ):
        raise ValueError("Judgment does not match the frozen correction menu")
    return ws, ex, cs, ls, lg


def references(ws, split):
    refs = defaultdict(list)
    for r in rows(WORK / "references.jsonl"):
        w = ws.get(r["window_id"])
        if w and w["split"] == split:
            refs[r["window_id"]].append(r["reference"] | {"cross_boundary": r["cross_boundary"]})
    return refs


def dev_identity(ws, cases, refs, laya, cfg):
    return digest(
        [
            cfg,
            sorted((i, w) for i, w in ws.items() if w["split"] == "dev"),
            cases,
            dict(refs),
            [(c["case_id"], laya[c["case_id"]]["signature"]) for c in cases],
        ]
    )


def lock():
    cfg = read(EXP / "pilot.json")
    data_hash = verify_release()
    output = {}
    for track in ("actual", "oracle"):
        ws, _, cs, ls, _ = study(track)
        dev = [c for c in cs if c["split"] == "dev"]
        ref = references(ws, "dev")
        identity = dev_identity(ws, dev, ref, ls, cfg)
        output[track] = fit(dev, ref, ls, cfg) | {"development_hash": identity}
    write(OUT / "locked_policy.json", {"release_hash": data_hash, "tracks": output})
    print("Locked development-only policies")


def arm_routes(cases, laya, policy, cfg):
    ids = {c["case_id"] for c in cases}
    yield ("extractor", None, set(), False, 0.0)
    yield ("all_large", None, ids, False, 0.0)
    yield ("laya_only", None, set(), True, 0.0)
    for b in cfg["sweep_budgets"]:
        for method in ["laya", "confidence", "classifier"]:
            t = time.perf_counter()
            routed = escalations(cases, method, b, laya, policy)
            ms = (time.perf_counter() - t) * 1000
            yield (method + "_router", b, routed, method == "laya", ms)
            if method == "laya" or b == cfg["target_escalation_budget"]:
                t = time.perf_counter()
                cmp = matched_random(cases, len(routed), policy["seed"], [method, b])
                yield ("random_match_" + method, b, cmp, False, (time.perf_counter() - t) * 1000)


def choose(c, name, route, laya, large):
    cid = c["case_id"]
    if cid in route:
        call = large[cid]
    elif name == "laya_only":
        call = laya[cid]
    else:
        return (
            ("keep", "retained", c["prediction"])
            if c["prediction"] is not None
            else ("invalid", "invalid", None)
        )
    action = call["choice"]
    opt = c["options"][action]
    status = "unresolved" if call.get("error") else opt["status"]
    return action, status, opt["prediction"]


def pctile(xs, p):
    if not xs:
        return None
    a = sorted(xs)
    i = (len(a) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return a[lo] + (a[hi] - a[lo]) * (i - lo)


def strat(w, p):
    tags = {
        ("release", w["release"]),
        ("text_language", w["language"]),
        ("source_language", w["source_language"]),
    }
    tags.update(("phenomenon", s) for s in phenomena(w["evidence"], {"targets": p.get("targets", [])}) if s)
    tags.update(("source", t["source"] or "(unspecified)") for t in p["targets"])
    tags.update(("framing", t["framing"]) for t in p["targets"])
    return tags


def subgroup(ws, cases, refs, decisions, ok, before, route):
    cg = defaultdict(Counter)
    correct = set(ok.values())
    former = set(before.values())
    for wid, gs in refs.items():
        for g in gs:
            gid = (wid, g["claim_id"])
            for idx in strat(ws[wid], g):
                z = cg[idx]
                z["gold"] += 1
                z["tp"] += gid in correct
                z["initially_correct"] += gid in former
                z["still_correct"] += gid in former and gid in correct
    for c in cases:
        cid = c["case_id"]
        wid = c["window_id"]
        p = decisions[cid][2]
        for idx in strat(ws[wid], c["raw_prediction"]):
            z = cg[idx]
            z["original_proposals"] += 1
            z["escalated"] += cid in route
        if p:
            for idx in strat(ws[wid], p):
                cg[idx]["outputs"] += 1
    return [
        {
            "dimension": a,
            "level": b,
            **z,
            "precision": safe(z["tp"], z["outputs"]),
            "recall": safe(z["tp"], z["gold"]),
            "f1": f1(z["tp"], z["outputs"] - z["tp"], z["gold"] - z["tp"]),
            "correct_retention": safe(z["still_correct"], z["initially_correct"]),
            "escalation_rate": safe(z["escalated"], z["original_proposals"]),
        }
        for (a, b), z in sorted(cg.items())
    ]


def tally(ws, ex, cases, refs, laya, large, arm, before, baseline_links):
    name, budget, route, uses_laya, overhead = arm
    dec = {c["case_id"]: choose(c, name, route, laya, large) for c in cases}
    final = defaultdict(list)
    status = Counter()
    for c in cases:
        cid = c["case_id"]
        action, s, p = dec[cid]
        status[s] += 1
        if p:
            final[c["window_id"]].append((cid, p))
    ok = per_window(final, refs, complete)
    relaxed = per_window(final, refs, lambda g, p: complete(g, p, True))
    links = per_window(final, refs, relation)
    tp = len(ok)
    n = len(cases)
    gold = sum(map(len, refs.values()))
    emit = sum(map(len, final.values()))
    former = set(before.values())
    kept = len(former & set(ok.values()))
    current = [c for c in cases if c["case_id"] not in route and dec[c["case_id"]][1] == "retained"]
    stage_l = [laya[c["case_id"]] for c in cases] if uses_laya else []
    stage_q = [large[i] for i in sorted(route)]
    lms = sum(j["elapsed_ms"] for j in stage_l)
    qms = sum(j["elapsed_ms"] for j in stage_q)
    ems = sum(e["elapsed_ms"] for e in ex.values())
    extra = lms + qms + overhead
    wall = {k: e["elapsed_ms"] for k, e in ex.items()}
    for c in cases:
        cid = c["case_id"]
        wall[c["window_id"]] += (
            (laya[cid]["elapsed_ms"] if uses_laya else 0)
            + (large[cid]["elapsed_ms"] if cid in route else 0)
            + overhead / max(n, 1)
        )
    topic_counts = {t: [0, 0, 0] for t in sorted({w["topic"] for w in ws.values()})}
    for w in ws.values():
        a = topic_counts[w["topic"]]
        a[1] += len(final[w["window_id"]])
        a[2] += len(refs[w["window_id"]])
    for wid, _ in ok.values():
        topic_counts[ws[wid]["topic"]][0] += 1
    record = {
        "arm": name,
        "dev_budget": budget,
        "windows": len(ws),
        "proposals": n,
        "gold": gold,
        "emitted": emit,
        "tp": tp,
        "fp": emit - tp,
        "fn": gold - tp,
        "precision": safe(tp, emit),
        "recall": safe(tp, gold),
        "f1": f1(tp, emit - tp, gold - tp),
        "relaxed_f1": f1(len(relaxed), emit - len(relaxed), gold - len(relaxed)),
        "directed_link_f1": f1(len(links), emit - len(links), gold - len(links)),
        "gold_links_missing_initially": gold - len(baseline_links),
        "initially_correct": len(former),
        "correct_kept": kept,
        "correct_retention": safe(kept, len(former)),
        "proposal_retention": safe(emit, n),
        "invalid": status["invalid"],
        "unresolved": status["unresolved"],
        "rejected": status["rejected"],
        "abstention_rate": safe(status["unresolved"] + status["invalid"], n),
        "rejection_rate": safe(status["rejected"], n),
        "parse_failed_windows": sum(bool(e["error"]) for e in ex.values()),
        "cross_boundary_references": sum(g["cross_boundary"] for gs in refs.values() for g in gs),
        "repairs": len(set(ok) - set(before)),
        "damaged": len(set(before) - set(ok)),
        "escalations": len(route),
        "escalation_rate": safe(len(route), n),
        "unchanged_unrouted": len(current),
        "unchanged_unrouted_risk": safe(sum(c["case_id"] not in before for c in current), len(current)),
        "extract_ms": ems,
        "laya_ms": lms,
        "large_ms": qms,
        "policy_ms": overhead,
        "incremental_ms": extra,
        "total_ms": ems + extra,
        "window_median_ms": pctile(wall.values(), 0.5),
        "window_p95_ms": pctile(wall.values(), 0.95),
        "extractor_calls": len(ws),
        "laya_calls": len(stage_l),
        "large_calls": len(stage_q),
        "input_tokens": sum(
            j["input_tokens"] for j in [*ex.values(), *stage_l, *stage_q] if j["input_tokens"] is not None
        ),
        "output_tokens": sum(
            j["output_tokens"] for j in [*ex.values(), *stage_l, *stage_q] if j["output_tokens"] is not None
        ),
        "cost_usd": None,
        **diagnostics(cases, refs, {cid: v[2] for cid, v in dec.items()}),
    }
    return record, dec, ok, topic_counts


def interval(tally, reference, seed, replicates):
    rng = random.Random(seed)
    topics = sorted(tally)
    ds = []
    for _ in range(replicates):
        sample = rng.choices(topics, k=len(topics))

        def score(counts):
            tp, emit, gold = (sum(counts[t][i] for t in sample) for i in range(3))
            return f1(tp, emit - tp, gold - tp)

        a, b = score(tally), score(reference)
        if a is not None and b is not None:
            ds.append(a - b)
    return [pctile(ds, 0.025), pctile(ds, 0.975)]


def csv_output(path, records):
    s = io.StringIO(newline="")
    writer = csv.DictWriter(
        s, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
    write(path, s.getvalue())


def score():
    cfg = read(EXP / "pilot.json")
    policies = read(OUT / "locked_policy.json")
    if policies["release_hash"] != verify_release():
        raise ValueError("Frozen release changed")
    summary = []
    sub = []
    audit = []
    sweeps = []
    stages = []
    calibration = []
    oracle_ceiling = []
    for track in ["actual", "oracle"]:
        ws, ex, cs, ls, lg = study(track)
        policy = policies["tracks"][track]
        d = [c for c in cs if c["split"] == "dev"]
        if policy["development_hash"] != dev_identity(ws, d, references(ws, "dev"), ls, cfg):
            raise ValueError("Development inputs changed; make a new policy lock")
        for part in ["dev", "test"]:
            w = {k: x for k, x in ws.items() if x["split"] == part}
            e = {k: ex[k] for k in w}
            cases = [c for c in cs if c["split"] == part]
            ref = references(ws, part)
            pred = bucket(cases, "prediction")
            before = per_window(pred, ref, complete)
            baselinks = per_window(pred, ref, relation)
            for label, calls in [
                ("extractor", list(e.values())),
                ("laya", [ls[c["case_id"]] for c in cases]),
                ("resolver", [lg[c["case_id"]] for c in cases]),
            ]:
                ms = [j["elapsed_ms"] for j in calls]
                stages.append(
                    {
                        "track": track,
                        "split": part,
                        "stage": label,
                        "n": len(ms),
                        "median_ms": pctile(ms, 0.5),
                        "p95_ms": pctile(ms, 0.95),
                        "errors": sum(bool(j.get("error")) for j in calls),
                    }
                )
            for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
                ids = [
                    c["case_id"]
                    for c in cases
                    if ls[c["case_id"]]["score"] is not None
                    and lo <= ls[c["case_id"]]["score"]
                    and (ls[c["case_id"]]["score"] < hi or hi == 1)
                ]
                calibration.append(
                    {
                        "track": track,
                        "split": part,
                        "supported_score_bin": [lo, hi],
                        "n": len(ids),
                        "mean_score": safe(sum(ls[i]["score"] for i in ids), len(ids)),
                        "observed_exact_rate": safe(sum(i in before for i in ids), len(ids)),
                    }
                )
            possible = 0
            flexible = {"canonical": 0, "mention_alias": 0}
            unfiltered_pairs = defaultdict(list)
            pools = defaultdict(list)
            for c in cases:
                try:
                    endpoints = bind(w[c["window_id"]], {**c["raw_prediction"], "issuer": "", "targets": []})
                except ValueError:
                    continue
                unfiltered_pairs[c["window_id"]].append((c["case_id"], endpoints))
                pools[c["window_id"]].append((endpoints, {None, *c["candidate_names"]}))
            raw_links = per_window(unfiltered_pairs, ref, relation)
            for wid, gs in ref.items():
                group = [c for c in cases if c["window_id"] == wid]
                possible += len(
                    matching(
                        gs,
                        group,
                        lambda g, c: any(complete(g, z["prediction"]) for z in c["options"].values()),
                    )
                )
                for style in flexible:

                    def reachable(g, candidate):
                        pair, names = candidate
                        actors = [g["issuer"]] + [
                            a for t in g["targets"] for a in (t["entity"], t["actual_issuer"])
                        ]
                        return (
                            relation(g, pair)
                            and g["certainty"] in CERTAINTIES
                            and all(
                                a["name"] in names
                                or (style == "mention_alias" and names.intersection(a["mentions"]))
                                for a in actors
                            )
                        )

                    flexible[style] += len(matching(gs, pools[wid], reachable))
            oracle_ceiling.append(
                {
                    "track": track,
                    "split": part,
                    "gold": sum(map(len, ref.values())),
                    "max_exact_with_frozen_options": possible,
                    "initial_exact": len(before),
                    "valid_proposal_matched_links": len(baselinks),
                    "unfiltered_proposal_matched_links": len(raw_links),
                    "max_if_fields_freely_recombined": flexible,
                    "gold_with_both_detectable_endpoints": (
                        sum(
                            all(
                                not g[k]
                                or (
                                    g[k]["text"] in w[wid].get("event_candidates", [])
                                    and w[wid]["start"] <= g[k]["start"]
                                    and g[k]["end"] <= w[wid]["end"]
                                )
                                for k in ("cause", "effect")
                            )
                            for wid, gs in ref.items()
                            for g in gs
                        )
                        if track == "actual"
                        else sum(map(len, ref.values()))
                    ),
                }
            )
            scores = []
            for arm in arm_routes(cases, ls, policy, cfg):
                name, b, route, uses_laya, _ = arm
                result, dec, ok, counts = tally(w, e, cases, ref, ls, lg, arm, before, baselinks)
                header = {"track": track, "split": part}
                is_main = b is None or b == cfg["target_escalation_budget"]
                if is_main:
                    for c in cases:
                        cid = c["case_id"]
                        option, status, final = dec[cid]
                        audit.append(
                            {
                                **header,
                                "arm": name,
                                "case_id": cid,
                                "window_id": c["window_id"],
                                "route": "large" if cid in route else ("laya" if uses_laya else "extractor"),
                                "action": option,
                                "status": status,
                                "final_prediction": final,
                                "unresolved_reason": (
                                    (c["grounding_error"] or c["options"].get(option, {}).get("description"))
                                    if status in ("invalid", "rejected", "unresolved")
                                    else None
                                ),
                                "initial_exact": cid in before,
                                "final_exact": cid in ok,
                                "initial_field_errors": error_tags(c["prediction"], ref[c["window_id"]]),
                                "final_field_errors": error_tags(final, ref[c["window_id"]]),
                                "release_claim_id": ok[cid][1] if cid in ok else None,
                                "outcome": (
                                    "repaired"
                                    if cid in ok and cid not in before
                                    else (
                                        "damaged"
                                        if cid in before and cid not in ok
                                        else (
                                            "correct_retained"
                                            if cid in ok
                                            else (
                                                "changed_still_incorrect"
                                                if final != c["prediction"]
                                                else "unchanged_incorrect"
                                            )
                                        )
                                    )
                                ),
                            }
                        )
                    sub.extend(
                        {**header, "arm": name, **z} for z in subgroup(w, cases, ref, dec, ok, before, route)
                    )
                scores.append((dict(header, **result), counts, is_main))
            baseline_counts = scores[0][1]
            for result, counts, is_main in scores:
                if is_main:
                    lo, hi = interval(counts, baseline_counts, cfg["seed"], cfg["bootstrap_samples"])
                    summary.append(dict(result, delta_f1_lo95=lo, delta_f1_hi95=hi))
                sweeps.append(result)
    csv_output(OUT / "comparison.csv", summary)
    csv_output(OUT / "routing_sweep.csv", sweeps)
    csv_output(OUT / "subgroups.csv", sub)
    csv_output(OUT / "stage_timings.csv", stages)
    write(OUT / "outcomes.jsonl", audit, lines=True)
    write(OUT / "calibration.json", calibration)
    write(OUT / "candidate_coverage.json", oracle_ceiling)
    # Share a compact case-index and measured model results, without reference labels in inference inputs.
    case_log = []
    windows_log = []
    for track in ["actual", "oracle"]:
        ws, ex, cs, ls, lg = study(track)
        for w in ws.values():
            windows_log.append(
                {k: v for k, v in ex[w["window_id"]].items()}
                | {"document_id": w["document_id"], "article_id": w["article_id"]}
            )
        for c in cs:
            case_log.append(
                {k: v for k, v in c.items() if k != "evidence"}
                | {
                    "data_version": policies["release_hash"],
                    "laya": ls[c["case_id"]],
                    "large": lg[c["case_id"]],
                }
            )
    write(OUT / "case_ledger.jsonl", case_log, lines=True)
    write(OUT / "extraction_ledger.jsonl", windows_log, lines=True)
    print(f"{len(summary)} main rows; {len(case_log)} cases; {len(audit)} case/arm outcomes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["lock", "score"])
    if ap.parse_args().action == "lock":
        lock()
    else:
        score()
