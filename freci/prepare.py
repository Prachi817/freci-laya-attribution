"""Freeze raw-text passages before reading claim labels. Oracle inputs are written separately."""

import re
import unicodedata
from collections import Counter, defaultdict

from .common import DATA, EXP, WORK, OUT, VERSIONS, read, rows, keyed, write, digest, verify_release
from .candidates import train_lexicons, detect


def topic(s):
    return unicodedata.normalize("NFC", s)


def check_groups(data, split):
    """Verify every shared article, document pair, and segment group against the published split."""
    docs, lookup, groups = {}, {}, {}
    for v in VERSIONS:

        def load(name):
            return rows(data / v / (name + ".jsonl"))

        docs[v] = keyed(load("documents"), "document_id")
        art = keyed(load("articles"), "article_id")
        ts = keyed(load("topics"), "topic_id")
        for d in docs[v].values():
            a = art[d["article_id"]]
            t = topic(d["topic_id"])
            if (
                t not in split
                or topic(a["topic_id"]) != t
                or d["document_id"] not in a["document_ids"]
                or d["article_id"] not in ts[d["topic_id"]]["article_ids"]
            ):
                raise ValueError("Article/topic conflict")
            if groups.setdefault(d["article_id"], t) != t:
                raise ValueError("Shared article crosses topic groups")
        lookup[v] = {s["segment_id"]: s["document_id"] for s in load("segments")}
    checks = Counter()
    for v in VERSIONS:
        for kind in ["article_pairs", "document_pairs", "segment_groups"]:
            for p in rows(data / v / ("r1_r3_" + kind + ".jsonl")):
                art = p["article_id"]
                for rv in VERSIONS:
                    k = rv.lower()
                    if kind == "article_pairs":
                        ids = p[k + "_document_ids"]
                    elif kind == "document_pairs":
                        ids = [p[k + "_document_id"]]
                    else:
                        ids = [lookup[rv][s] for s in p[k + "_segment_ids"]]
                    if any(docs[rv][d]["article_id"] != art for d in ids):
                        raise ValueError(f"{v} {kind} links inconsistent article membership")
                checks[kind] += 1
    return docs, dict(checks)


def windows(text, cap):
    """Disjoint passage ownership in original Unicode code-point coordinates."""
    start = 0
    while start < len(text):
        end = min(start + cap, len(text))
        if end < len(text):
            breaks = list(re.finditer(r"[。！？.!?](?:\s+|(?=[^\x00-\x7f]))|\n+", text[start:end]))
            if breaks and breaks[-1].end() >= cap // 3:
                end = start + breaks[-1].end()
            elif (space := text.rfind(" ", start + cap // 2, end)) > start:
                end = space + 1
        yield start, end
        start = end


def raw_passages(v, ds, topics, cfg):
    result = []
    for t, split in topics.items():
        local = [
            d for d in ds.values() if topic(d["topic_id"]) == t and (v == "R1" or d["text_language"] != "en")
        ]
        pool = defaultdict(list)
        for d in local:
            for a, b in windows(d["text"], cfg["window_characters"][d["text_language"]]):
                if b - a < 80:
                    continue
                wid = f'{v}.{d["document_id"]}.{a}.{b}'
                pool[d["source_language"]].append(
                    {
                        "window_id": wid,
                        "release": v,
                        "document_id": d["document_id"],
                        "article_id": d["article_id"],
                        "topic": t,
                        "split": split,
                        "language": d["text_language"],
                        "source_language": d["source_language"],
                        "start": a,
                        "end": b,
                        "evidence": d["text"][a:b],
                        "track": "actual",
                    }
                )
        for candidates in pool.values():
            candidates.sort(key=lambda x: digest([cfg["seed"], x["window_id"]]))
        langs = sorted(pool, key=lambda lang: digest([t, v, lang, cfg["seed"]]))
        n = 0
        while n < cfg["windows_per_release_topic"] and langs:
            for lang in langs[:]:
                if n >= cfg["windows_per_release_topic"]:
                    break
                if not pool[lang]:
                    langs.remove(lang)
                    continue
                result.append(pool[lang].pop(0))
                n += 1
    return result


def reference(c, targets):
    def actor(obj):
        return {"name": obj["name"], "mentions": [m["text"] for m in [obj.get("mention")] if m]}

    return {
        "claim_id": c["claim_id"],
        "cause": c["relation"]["cause"]["trigger"],
        "effect": c["relation"]["effect"]["trigger"],
        "issuer": actor(c["issuer"]),
        "certainty": c["certainty"],
        "targets": [
            {
                "entity": {
                    "name": t["entity"]["name"],
                    "mentions": [m["text"] for m in t["entity"]["mentions"]],
                },
                "source": t["source"],
                "framing": t["framing"],
                "actual_issuer": actor(t["actual_issuer"]),
            }
            for t in targets
        ],
    }


def prepare(data=DATA):
    cfg = read(EXP / "pilot.json")
    release = verify_release(data)
    published = read(EXP / "published_topic_splits.json")
    split = {topic(t): part for part, ts in published.items() for t in ts}
    if len(split) != sum(map(len, published.values())):
        raise ValueError("Topic belongs to two splits")
    test = sorted(published["test"], key=lambda t: digest([cfg["seed"], t]))[: cfg["test_topics"]]
    active = {t: split[t] for t in published["dev"] + test}
    docs, checks = check_groups(data, split)
    actual = [w for v in cfg.get("releases", VERSIONS) for w in raw_passages(v, docs[v], active, cfg)]
    lexicons = train_lexicons(data, docs, split)
    for w in actual:
        w["event_candidates"] = detect(w["evidence"], w["language"], lexicons)
    write(WORK / "actual_inputs.jsonl", actual, lines=True)
    audit = [dict((k, x[k]) for k in x if k != "evidence") for x in actual]
    write(OUT / "passages.jsonl", audit, lines=True)
    write(
        OUT / "split_manifest.json",
        {
            "release_hash": release,
            "published_groups": published,
            "pilot_groups": active,
            "alignment_rows_checked_across_both_copies": checks,
            "actual_inputs_sha256": digest(actual),
            "unopened_test_groups": sorted(set(published["test"]) - set(test)),
        },
    )
    # From this point onwards the annotation store is available only to evaluation and oracle preparation.
    by_doc = defaultdict(list)
    for w in actual:
        by_doc[w["release"], w["document_id"]].append(w)
    gold, oracle, inspections = [], [], []
    for v in VERSIONS:
        targets = keyed(rows(data / v / "targets.jsonl"), "target_id")
        corpus = rows(data / v / "causal_claims.jsonl")
        eligible = defaultdict(list)
        for c in corpus:
            did = c["document_id"]
            d = docs[v][did]
            ts = [targets[i] for i in c["target_ids"]]
            if any(t["document_id"] != did or t["claim_id"] != c["claim_id"] for t in ts):
                raise ValueError("Wrong claim-target join")
            ref = reference(c, ts)
            triggers = [ref[k] for k in ["cause", "effect"] if ref[k] is not None]
            if not triggers:
                raise ValueError("No endpoint can locate claim")
            for m in triggers:
                if d["text"][m["start"] : m["end"]] != m["text"]:
                    raise ValueError("Trigger offset mismatch")
            anchor = min(m["start"] for m in triggers)
            for w in by_doc[v, did]:
                if w["start"] <= anchor < w["end"]:
                    gold.append(
                        {
                            "window_id": w["window_id"],
                            "release": v,
                            "reference": ref,
                            "cross_boundary": any(m["end"] > w["end"] for m in triggers),
                        }
                    )
            t = topic(d["topic_id"])
            if split[t] == "train":
                inspections.append((digest([cfg["seed"], v, c["claim_id"]]), v, d, c, ts))
            if t in active and v in cfg.get("releases", VERSIONS) and (v == "R1" or d["text_language"] != "en"):
                eligible[t].append((c, ts, ref, d, triggers))
        for t, candidates in eligible.items():
            candidates.sort(key=lambda x: digest([cfg["seed"], v, x[0]["claim_id"]]))
            for c, ts, ref, d, triggers in candidates[: cfg["oracle_per_release_topic"]]:
                spans = [m for m in triggers]
                lo, hi = min(m["start"] for m in spans), max(m["end"] for m in spans)
                cap = cfg["window_characters"][d["text_language"]]
                # Two excerpts preserve remote endpoints without granting a larger document to any model.
                if hi - lo <= cap:
                    a = max(0, lo - (cap - (hi - lo)) // 2)
                    bounds = [(a, min(len(d["text"]), a + cap))]
                else:
                    bounds = [
                        (max(0, m["start"] - cap // 4), min(len(d["text"]), m["end"] + cap // 4))
                        for m in sorted(spans, key=lambda s: s["start"])
                    ]
                evidence = " […] ".join(d["text"][a:b] for a, b in bounds)
                # Unordered, unlabeled in-evidence mention pool; genuine names from both roles plus surface distractors.
                names = {m["text"] for target in ts for m in target["entity"]["mentions"]}
                names.update(
                    x["text"]
                    for x in [c["issuer"].get("mention")] + [x["actual_issuer"].get("mention") for x in ts]
                    if x
                )
                names.update(re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}\b", evidence)[:3])
                wid = f'oracle.{v}.{c["claim_id"]}'
                oracle.append(
                    {
                        "window_id": wid,
                        "release": v,
                        "document_id": d["document_id"],
                        "article_id": d["article_id"],
                        "topic": t,
                        "split": active[t],
                        "track": "oracle",
                        "language": d["text_language"],
                        "source_language": d["source_language"],
                        "evidence": evidence,
                        "bounds": bounds,
                        "given_pair": {k: ref[k] for k in ["cause", "effect"]},
                        "candidate_names": sorted(n for n in names if n and n in evidence),
                    }
                )
                gold.append({"window_id": wid, "release": v, "reference": ref, "cross_boundary": False})
    write(WORK / "oracle_inputs.jsonl", oracle, lines=True)
    write(WORK / "references.jsonl", gold, lines=True)
    sample = sorted(inspections, key=lambda x: x[0])
    sample = [x for v in VERSIONS for x in [item for item in sample if item[1] == v][:5]]
    write(
        OUT / "schema_examples.jsonl",
        [
            {
                "release": v,
                "document_id": d["document_id"],
                "language": d["text_language"],
                "claim": c,
                "targets": ts,
            }
            for _, v, d, c, ts in sample
        ],
        lines=True,
    )
    print(f"{len(actual)} raw passages, {len(oracle)} oracle cases; {len(active)} pilot groups", flush=True)


if __name__ == "__main__":
    prepare()
