"""Paired scoreability check. Only proposed fields change; release references and text stay intact."""

import argparse
import copy
from collections import Counter, defaultdict
from .common import DATA, EXP, OUT, WORK, VERSIONS, read, rows, write, keyed, digest, packed, verify_release
from .prepare import reference
from .metrics import complete, safe
from .decisions import phenomena


def flat(ref):
    return {
        **{k: ref[k] for k in ["cause", "effect", "certainty"]},
        "issuer": ref["issuer"]["name"],
        "targets": [
            {
                "entity": t["entity"]["name"],
                "source": t["source"],
                "framing": t["framing"],
                "actual_issuer": t["actual_issuer"]["name"],
            }
            for t in ref["targets"]
        ],
    }


def display(p):
    return {**p, **{k: (p[k] or {}).get("text") for k in ["cause", "effect"]}}


def variants(clean):
    ts = clean["targets"]
    if not ts:
        return
    if len(ts) > 1:
        for j, t in enumerate(ts[1:], 1):
            if t["source"] != ts[0]["source"] and t["source"] and ts[0]["source"]:
                d = copy.deepcopy(clean)
                a, b = d["targets"][0], d["targets"][j]
                a["source"], b["source"] = b["source"], a["source"]
                yield "swap_two_target_sources", d
                break
    d = copy.deepcopy(clean)
    t = d["targets"][0]
    if t["source"]:
        t["source"] = {
            "Author": "Third_Party",
            "Third_Party": "Author",
            "Opponent": "Ally",
            "Ally": "Opponent",
            "Target": "Third_Party",
        }[t["source"]]
        yield "wrong_target_source", d
    if ts[0]["actual_issuer"] and ts[0]["actual_issuer"] != ts[0]["entity"]:
        d = copy.deepcopy(clean)
        d["targets"][0]["actual_issuer"] = ts[0]["entity"]
        yield "wrong_actual_issuer", d
    if len(ts) > 1:
        yield "omitted_target", {**clean, "targets": ts[:-1]}
    if clean["certainty"] in ("Full_Affirmative", "Partial_Affirmative"):
        yield "wrong_commitment", {
            **clean,
            "certainty": (
                "Partial_Affirmative" if clean["certainty"] == "Full_Affirmative" else "Full_Affirmative"
            ),
        }


def excerpt(d, c, ts):
    triggers = [z["trigger"] for z in c["relation"].values() if z["trigger"]]
    if len(triggers) != 2:
        return None
    focus = sum(m["start"] for m in triggers) / 2
    required = triggers[:]
    for ent in [c["issuer"]] + [t["actual_issuer"] for t in ts]:
        if ent["name"] and not ent["mention"]:
            return None
        if ent["mention"]:
            required.append(ent["mention"])
    for t in ts:
        if not t["entity"]["mentions"]:
            return None
        required.append(min(t["entity"]["mentions"], key=lambda m: abs(m["start"] - focus)))
    lo = min(m["start"] for m in required)
    hi = max(m["end"] for m in required)
    if hi - lo > 1100:
        return None
    a, b = max(0, lo - 160), min(len(d["text"]), hi + 160)
    return a, b


def prepare():
    verify_release()
    cfg = read(EXP / "pilot.json")
    groups = read(OUT / "split_manifest.json")["pilot_groups"]
    inputs = []
    labels = []
    types = [
        "swap_two_target_sources",
        "wrong_actual_issuer",
        "omitted_target",
        "wrong_target_source",
        "wrong_commitment",
    ]
    used_types = Counter()
    for v in VERSIONS:
        ds = keyed(rows(DATA / v / "documents.jsonl"), "document_id")
        lookup = keyed(rows(DATA / v / "targets.jsonl"), "target_id")
        source = rows(DATA / v / "causal_claims.jsonl")
        all_refs = defaultdict(list)
        pool = defaultdict(list)
        for c in source:
            d = ds[c["document_id"]]
            if d["topic_id"] not in groups or v not in cfg.get("releases", VERSIONS) or (v == "R3" and d["text_language"] == "en"):
                continue
            ts = [lookup[i] for i in c["target_ids"]]
            ref = reference(c, ts)
            all_refs[d["document_id"]].append(ref)
            bounds = excerpt(d, c, ts)
            if bounds:
                pool[d["topic_id"]].append((d, c, ref, bounds))
        for t, items in sorted(pool.items()):
            used = set()
            ordered = sorted(
                items, key=lambda item: digest([cfg["seed"], v, item[1]["claim_id"], "challenge"])
            )
            for _ in range(2):
                picked = None
                for kind in sorted(types, key=lambda k: (used_types[groups[t], k], types.index(k))):
                    for d, c, ref, (a, b) in ordered:
                        if c["claim_id"] in used:
                            continue
                        good = flat(ref)
                        for typ, wrong in variants(good):
                            if typ == kind and not any(
                                complete(g, wrong) for g in all_refs[d["document_id"]]
                            ):
                                picked = (d, c, good, wrong, a, b, kind)
                                break
                        if picked:
                            break
                    if picked:
                        break
                if not picked:
                    continue
                d, c, good, wrong, a, b, kind = picked
                used.add(c["claim_id"])
                used_types[groups[t], kind] += 1
                pair = digest([v, c["claim_id"], kind])[:18]
                evidence = d["text"][a:b]
                for is_good, orig, alt in [(True, good, wrong), (False, wrong, good)]:
                    cid = "binding." + digest([cfg["seed"], pair, packed(orig)])[:20]
                    options = {
                        "keep": {
                            "description": "Choose the proposed complete assignment.",
                            "prediction": orig,
                            "status": "retained",
                        },
                        "alternative": {
                            "description": "Choose the other complete assignment displayed in the input.",
                            "prediction": alt,
                            "status": "corrected",
                        },
                        "unresolved": {
                            "description": "Evidence is insufficient to choose either assignment.",
                            "prediction": None,
                            "status": "unresolved",
                        },
                        "reject": {
                            "description": "Evidence explicitly contradicts both assignments.",
                            "prediction": None,
                            "status": "rejected",
                        },
                    }
                    actor_names = set()
                    for p in (good, wrong):
                        actor_names.add(p["issuer"])
                        for target in p["targets"]:
                            actor_names.update([target["entity"], target["actual_issuer"]])
                    inputs.append(
                        {
                            "case_id": cid,
                            "window_id": pair,
                            "topic": t,
                            "split": groups[t],
                            "track": "challenge",
                            "release": v,
                            "document_id": d["document_id"],
                            "article_id": d["article_id"],
                            "start": a,
                            "end": b,
                            "language": d["text_language"],
                            "source_language": d["source_language"],
                            "evidence": evidence,
                            "prediction": orig,
                            "raw_prediction": display(orig),
                            "alternative_raw": display(alt),
                            "grounding_error": None,
                            "candidate_names": sorted(n for n in actor_names if n),
                            "options": options,
                            "phenomena": phenomena(evidence, orig),
                        }
                    )
                    labels.append(
                        {
                            "case_id": cid,
                            "pair": pair,
                            "claim_id": c["claim_id"],
                            "original_is_release": is_good,
                            "mutation": kind,
                        }
                    )
    write(WORK / "challenge_inputs.jsonl", sorted(inputs, key=lambda c: c["case_id"]), lines=True)
    write(WORK / "challenge_key.jsonl", labels, lines=True)
    print(len(labels) // 2, "distinct release claims;", len(labels), "blind presentations")


def score():
    from .evaluate import csv_output
    from .policy import forced, rank

    cs = rows(WORK / "challenge_inputs.jsonl")
    key = keyed(rows(WORK / "challenge_key.jsonl"), "case_id")
    l = keyed(rows(WORK / "challenge_laya.jsonl"), "case_id")
    q = keyed(rows(WORK / "challenge_resolver.jsonl"), "case_id")
    if set(key) != set(l) or set(key) != set(q):
        raise ValueError("Incomplete paired judgments")
    for c in cs:
        cid = c["case_id"]
        if l[cid]["menu_hash"] != digest(c["options"]) or q[cid]["menu_hash"] != digest(c["options"]):
            raise ValueError("Challenge menu changed")
    write(
        OUT / "binding_challenge_judgments.jsonl",
        [{"case_id": i, "laya": l[i], "large": q[i]} for i in sorted(key)],
        lines=True,
    )
    cfg = read(EXP / "pilot.json")
    pol = read(OUT / "locked_policy.json")["tracks"]["actual"]
    edge = pol["cutoffs"]["laya"][str(cfg["target_escalation_budget"])]
    logs = []
    summary = []
    for split in ("dev", "test"):
        cases = [c for c in cs if c["split"] == split]
        routes = {
            c["case_id"]
            for c in cases
            if forced(c, l) or (edge and rank(c, "laya", l, pol["nb"], pol["seed"]) >= edge)
        }
        random_routes = set(
            sorted([c["case_id"] for c in cases], key=lambda i: digest([cfg["seed"], "challenge-random", i]))[
                : len(routes)
            ]
        )
        for arm in ("keep", "all_large", "laya_only", "laya_router", "random_matched"):
            right = preserved = repaired = abstained = large_n = 0
            pairs = defaultdict(list)
            for c in cases:
                i = c["case_id"]
                k = key[i]
                truth = k["original_is_release"]
                routed = (
                    arm == "all_large"
                    or (arm == "laya_router" and i in routes)
                    or (arm == "random_matched" and i in random_routes)
                )
                choice = q[i]["choice"] if routed else l[i]["choice"] if arm == "laya_only" else "keep"
                answer = choice == ("keep" if truth else "alternative")
                right += answer
                preserved += truth and answer
                repaired += not truth and answer
                abstained += choice in ("unresolved", "reject")
                large_n += routed
                pairs[k["pair"]].append(answer)
                logs.append(
                    {
                        "split": split,
                        "arm": arm,
                        **k,
                        "topic": c["topic"],
                        "release": c["release"],
                        "language": c["language"],
                        "choice": choice,
                        "correct": answer,
                        "routed": routed,
                        "support_score": l[i]["score"],
                        "laya_triage": l[i]["triage"],
                        "grounded_release_claim_id": k["claim_id"],
                    }
                )
            n = len(pairs)
            if not all(len(x) == 2 for x in pairs.values()):
                raise ValueError("Unpaired challenge")
            summary.append(
                {
                    "split": split,
                    "arm": arm,
                    "original_claims": n,
                    "presentations": len(cases),
                    "correct_choices": right,
                    "overall_accuracy": safe(right, len(cases)),
                    "clean_preserved": preserved,
                    "correct_retention": safe(preserved, n),
                    "corrupt_repaired": repaired,
                    "repair_rate": safe(repaired, n),
                    "abstained_or_rejected": abstained,
                    "large_calls": large_n,
                    "both_presentations_correct": sum(all(x) for x in pairs.values()),
                }
            )
    csv_output(OUT / "binding_challenge.csv", summary)
    write(OUT / "binding_challenge_outcomes.jsonl", logs, lines=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "score"])
    if ap.parse_args().action == "prepare":
        prepare()
    else:
        score()
