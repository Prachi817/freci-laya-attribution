"""One-to-one complete-claim scoring in a fixed passage universe."""

from collections import defaultdict
import unicodedata


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).casefold().split()) if s is not None else None


def actor(g, p, relaxed=False):
    values = [g["name"]] + (g["mentions"] if relaxed else [])
    return norm(p) in {norm(v) for v in values}


def span(g, p, relaxed=False):
    if g is None or p is None:
        return g is None and p is None
    ga, gb = g["start"], g["end"]
    pa, pb = p["start"], p["end"]
    if (ga, gb) == (pa, pb):
        return True
    overlap = max(0, min(gb, pb) - max(ga, pa))
    return relaxed and 2 * overlap >= max(gb, pb) - min(ga, pa)


def relation(g, p, relaxed=False):
    return p is not None and all(span(g[k], p[k], relaxed) for k in ("cause", "effect"))


def matching(left, right, compatible):
    """Maximum-cardinality bipartite matching. Order gives deterministic duplicate assignments."""
    edges = [[j for j, r in enumerate(right) if compatible(l, r)] for l in left]
    owner = {}

    def assign(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(left)):
        assign(i, set())
    return {i: j for j, i in owner.items()}


def target_matches(g, p, relaxed, roles=True, frame=True):
    return (
        actor(g["entity"], p["entity"], relaxed)
        and (
            not roles
            or (g["source"] == p["source"] and actor(g["actual_issuer"], p["actual_issuer"], relaxed))
        )
        and (not frame or g["framing"] == p["framing"])
    )


def complete(g, p, relaxed=False):
    if (
        not relation(g, p, relaxed)
        or not actor(g["issuer"], p["issuer"], relaxed)
        or g["certainty"] != p["certainty"]
    ):
        return False
    if len(g["targets"]) != len(p["targets"]):
        return False
    return len(matching(g["targets"], p["targets"], lambda a, b: target_matches(a, b, relaxed))) == len(
        g["targets"]
    )


def safe(n, d):
    return n / d if d else None


def f1(tp, fp, fn):
    return safe(2 * tp, 2 * tp + fp + fn)


def per_window(pairs, refs, metric):
    """Return unique proposal-to-release-claim matches; never deduplicate proposals."""
    scored = {}
    for wid, items in pairs.items():
        gs = refs[wid]
        idx = matching([p for _, p in items], gs, lambda p, g: metric(g, p))
        scored.update((items[i][0], (wid, gs[j]["claim_id"])) for i, j in idx.items())
    return scored


def bucket(records, field):
    result = defaultdict(list)
    for r in records:
        result[r["window_id"]].append((r["case_id"], r[field]))
    return result


def error_tags(p, references):
    if p is None:
        return ["no structured claim"]
    comparable = [g for g in references if relation(g, p)]
    if not comparable:
        return ["directed pair absent from release window"]
    if len(comparable) > 1:
        return [] if any(complete(g, p) for g in comparable) else ["multiple reference perspectives on pair"]
    g = comparable[0]
    gt, pt = g["targets"], p["targets"]
    tags = []
    if not actor(g["issuer"], p["issuer"]):
        tags.append("claim issuer")
    if g["certainty"] != p["certainty"]:
        tags.append("certainty")
    identity = matching(gt, pt, lambda a, b: actor(a["entity"], b["entity"], True))
    if len(identity) < len(gt):
        tags.append("missing target identities")
    if len(identity) < len(pt):
        tags.append("extra target identities")
    for i, j in identity.items():
        a, b = gt[i], pt[j]
        if not actor(a["entity"], b["entity"]):
            tags.append("target alias only")
        if a["source"] != b["source"]:
            tags.append("target-relative source")
        if a["framing"] != b["framing"]:
            tags.append("target framing")
        if not actor(a["actual_issuer"], b["actual_issuer"]):
            tags.append("target actual issuer")
    return sorted(set(tags))


def diagnostics(cases, refs, final):
    """Use a fixed set: unique gold and unique original prediction with the same directed spans."""
    comparable = answered = issuers = sources = targets = target_tp = target_fp = target_fn = bound_roles = 0
    original = bucket(cases, "prediction")
    for w, ps in original.items():
        gs = refs[w]
        for cid, p in ps:
            if p is None:
                continue
            eligible = [g for g in gs if relation(g, p)]
            if len(eligible) != 1 or sum(relation(eligible[0], pp) for _, pp in ps) != 1:
                continue
            comparable += 1
            g = eligible[0]
            out = final[cid]
            if out is None:
                target_fn += len(g["targets"])
                continue
            answered += 1
            gt, pt = g["targets"], out["targets"]
            im = matching(gt, pt, lambda a, b: actor(a["entity"], b["entity"], True))
            role = matching(gt, pt, lambda a, b: target_matches(a, b, True, roles=True, frame=False))
            bound_roles += len(role)
            issuer = actor(g["issuer"], out["issuer"], True)
            issuers += issuer
            targets += len(im) == len(gt) == len(pt)
            sources += issuer and len(role) == len(gt) == len(pt)
            target_tp += len(im)
            target_fp += len(pt) - len(im)
            target_fn += len(gt) - len(im)
    return {
        "comparable": comparable,
        "answered_comparable": answered,
        "binding_coverage": safe(answered, comparable),
        "issuer_accuracy": safe(issuers, answered),
        "target_set_accuracy": safe(targets, answered),
        "source_assignment_accuracy": safe(sources, answered),
        "target_set_micro_f1": f1(target_tp, target_fp, target_fn),
        "matched_target_identities": target_tp,
        "target_role_and_issuer_accuracy": safe(bound_roles, target_tp),
    }
