"""Fit only on development topics. Hash tie breaks are independent of model outcomes."""

import math

from .common import digest
from .metrics import bucket, per_window, complete


def features(c):
    r = c["raw_prediction"]
    return [
        bool(c["grounding_error"]),
        bool(r["issuer"]),
        len(r["targets"]) > 1,
        not r["targets"],
        r["certainty"] != "Full_Affirmative",
        r["confidence"] == "low",
        r["confidence"] == "medium",
        c["language"] == "zh",
        c["language"] == "ar",
        "reported speech" in c["phenomena"],
        "denial cue" in c["phenomena"],
        len(c["candidate_names"]) > 3,
    ]


def fit_nb(cases, bad):
    """Laplace-smoothed Bernoulli naive Bayes; one-class development sets give a constant."""
    labels = [int(c["case_id"] in bad) for c in cases]
    counts = [labels.count(i) for i in (0, 1)]
    prior = (counts[1] + 1) / (len(cases) + 2)
    probs = []
    for label in (0, 1):
        data = [features(c) for c, l in zip(cases, labels) if l == label]
        probs.append(
            [(sum(row[i] for row in data) + 1) / (len(data) + 2) for i in range(len(features(cases[0])))]
        )
    return {
        "prior_error": prior,
        "counts_correct_error": counts,
        "conditional": probs,
        "constant": min(counts) == 0,
    }


def nb_score(c, nb):
    p = nb["prior_error"]
    if nb["constant"]:
        return p
    logit = math.log(p / (1 - p))
    for bit, p0, p1 in zip(features(c), *nb["conditional"]):
        logit += math.log((p1 if bit else 1 - p1) / (p0 if bit else 1 - p0))
    return 1 / (1 + math.exp(-logit))


def risk(c, method, laya, nb):
    if method == "confidence":
        return {"low": 2, "medium": 1, "high": 0}[c["confidence"]]
    if method == "classifier":
        return nb_score(c, nb)
    l = laya[c["case_id"]]
    return 1 - l["score"] if l["score"] is not None else 1.0


def rank(c, method, laya, nb, seed):
    return [risk(c, method, laya, nb), digest([seed, method, c["case_id"]])]


def forced(c, laya):
    l = laya[c["case_id"]]
    return bool(c["grounding_error"] or l["error"] or l["triage"] != "supported")


def fit(cases, refs, laya, cfg):
    if not cases or {c["split"] for c in cases} != {"dev"}:
        raise ValueError("Router fit requires nonempty development cases only")
    ok = per_window(bucket(cases, "prediction"), refs, complete)
    bad = {c["case_id"] for c in cases} - set(ok)
    nb = fit_nb(cases, bad)
    cuts = {}
    for method in ["laya", "confidence", "classifier"]:
        optional = [c for c in cases if method != "laya" or not forced(c, laya)]
        ranks = sorted((rank(c, method, laya, nb, cfg["seed"]) for c in optional), reverse=True)
        mandatory = len(cases) - len(optional)
        cuts[method] = {}
        for budget in cfg["sweep_budgets"]:
            n = max(0, min(len(ranks), int(budget * len(cases) + 0.5) - mandatory))
            cuts[method][str(budget)] = ranks[n - 1] if n else None
    return {
        "dev_topics": sorted({c["topic"] for c in cases}),
        "dev_cases": len(cases),
        "nb": nb,
        "cutoffs": cuts,
        "seed": cfg["seed"],
        "fit_ids_hash": digest(sorted(c["case_id"] for c in cases)),
    }


def escalations(cases, method, budget, laya, policy):
    edge = policy["cutoffs"][method][str(budget)]
    return {
        c["case_id"]
        for c in cases
        if (method == "laya" and forced(c, laya))
        or (edge is not None and rank(c, method, laya, policy["nb"], policy["seed"]) >= edge)
    }


def matched_random(cases, n, seed, match):
    return {
        c["case_id"] for c in sorted(cases, key=lambda c: digest([seed, "random", match, c["case_id"]]))[:n]
    }
