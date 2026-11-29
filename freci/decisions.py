"""Build the same evidence and finite, target-specific correction set for both verifiers."""

import copy
import re

from .common import WORK, rows, keyed, packed, digest
from .extract import bind

NEGATION = r"\b(?:deny|denied|denies|not responsible|did not cause|no evidence|rejected the claim)\b|否认|否認|并非|並非|لم يكن|نفى|نفت"
HEDGE = r"\b(?:may|might|could|reportedly|possibly|according to|claimed)\b|可能|據稱|据称|ربما|قد"
SPEECH = r"\b(?:said|claimed|according to|argued|reported|alleged)\b|表示|声称|聲稱|認為|认为|قال|ذكر|بحسب"


def phenomena(evidence, raw):
    tags = [
        tag
        for tag, pat in [("denial cue", NEGATION), ("hedge cue", HEDGE), ("reported speech", SPEECH)]
        if re.search(pat, evidence, re.I)
    ]
    if len(raw["targets"]) > 1:
        tags.append("multiple proposed targets")
    if len(re.findall(SPEECH, evidence, re.I)) >= 2:
        tags.append("multiple speech cues")
    if re.search(r"\b(?:he|she|they|it)\b|他们|他們|他|她|هم|هو", evidence, re.I):
        tags.append("pronoun cue")
    return tags


def options_for(p, w):
    original = p["prediction"]
    actions = {}
    seen = set()

    def add(label, description, pred):
        key = digest(pred)
        if key not in seen:
            actions[label] = {
                "description": description,
                "prediction": pred,
                "status": "retained" if label == "keep" else "corrected",
            }
            seen.add(key)

    if original is not None:
        add("keep", "Keep the proposed claim exactly as shown.", original)
    else:
        raw = copy.deepcopy(p["raw_prediction"])
        raw["issuer"] = raw["issuer"] if raw["issuer"] in p["candidate_names"] else ""
        raw["targets"] = [t for t in raw["targets"] if t["entity"] in p["candidate_names"]]
        for t in raw["targets"]:
            if t["actual_issuer"] not in p["candidate_names"]:
                t["actual_issuer"] = ""
        try:
            original = bind(w, raw)
        except ValueError:
            pass
        else:
            add(
                "grounded",
                "Keep the directed pair and only the grounded participants shown in this alternative.",
                original,
            )
    if original is not None:
        actor = original["issuer"]
        ts = original["targets"]

        def sourced(issuer):
            d = copy.deepcopy(original)
            d["issuer"] = issuer
            for t in d["targets"]:
                t["actual_issuer"] = issuer
                t["source"] = (
                    "Author" if issuer is None else ("Target" if issuer == t["entity"] else "Third_Party")
                )
            return d

        add(
            "narrator",
            "The narrator makes this claim; set named issuers to null and each target source to Author.",
            sourced(None),
        )
        names = sorted(set(p["candidate_names"]), key=lambda s: (w["evidence"].find(s), s))
        speakers = list(dict.fromkeys(([actor] if actor else []) + names))[:2]
        for i, s in enumerate(speakers):
            add(
                "speaker" + str(i + 1),
                f"{s} advances the claim; source is Target for itself and Third_Party for other targets.",
                sourced(s),
            )
        if actor:
            for i, t in enumerate(ts[:2]):
                source = "Target" if actor == t["entity"] else "Opponent"
                d = copy.deepcopy(original)
                d["targets"][i].update(source=source, actual_issuer=actor)
                add(
                    "role" + str(i + 1),
                    f"Change only target {i+1}'s source to {source} with issuer {actor}.",
                    d,
                )
        certainty = (
            "Partial_Affirmative" if original["certainty"] == "Full_Affirmative" else "Full_Affirmative"
        )
        d = {**original, "certainty": certainty}
        add("commitment", f"Change only the certainty to {certainty}.", d)
        if re.search(NEGATION, w["evidence"], re.I):
            add(
                "negative",
                "The account denies the causal connection; set certainty to Full_Negative.",
                {**original, "certainty": "Full_Negative"},
            )
        if ts:
            framing = "Framing_Neutral" if ts[0]["framing"] != "Framing_Neutral" else "Blame"
            d = copy.deepcopy(original)
            d["targets"][0]["framing"] = framing
            add("frame", f"Change only the first target's framing to {framing}.", d)
            add(
                "drop_target",
                "Remove only the final proposed responsibility target.",
                {**original, "targets": ts[:-1]},
            )
        new = next((s for s in names if s not in [t["entity"] for t in ts]), None)
        if new:
            extra = {
                "entity": new,
                "actual_issuer": actor,
                "source": ("Target" if new == actor else "Third_Party") if actor else "Author",
                "framing": "Framing_Neutral",
            }
            add(
                "add_target",
                f"Also assign neutral responsibility to {new} with source {extra['source']} and the same issuer.",
                {**original, "targets": [*ts, extra]},
            )
    actions["unresolved"] = {
        "description": "Evidence is insufficient or none of the complete assignments fits.",
        "prediction": None,
        "status": "unresolved",
    }
    actions["reject"] = {
        "description": "Evidence explicitly contradicts the proposed causal assignment. A supported denial is itself a claim.",
        "prediction": None,
        "status": "rejected",
    }
    return actions


def cases_for(track):
    if track == "challenge":
        return rows(WORK / "challenge_inputs.jsonl")
    windows = keyed(rows(WORK / (track + "_inputs.jsonl")), "window_id")
    result = []
    for p in rows(WORK / (track + "_proposals.jsonl")):
        w = windows[p["window_id"]]
        case = {
            **{
                k: w[k]
                for k in [
                    "window_id",
                    "release",
                    "document_id",
                    "article_id",
                    "split",
                    "topic",
                    "track",
                    "language",
                    "source_language",
                    "evidence",
                ]
            },
            **p,
        }
        case["options"] = options_for(p, w)
        case["phenomena"] = phenomena(w["evidence"], p["raw_prediction"])
        result.append(case)
    return result


def model_state(case):
    raw = {k: v for k, v in case["raw_prediction"].items() if k != "confidence"}
    parts = [
        "Passage: " + case["evidence"],
        "Proposed claim: " + packed(raw),
        "Available actor mentions: " + packed(case["candidate_names"]),
    ]
    if case["grounding_error"]:
        parts.append("Validation: " + case["grounding_error"])
    if "alternative_raw" in case:
        parts.append("Other complete assignment: " + packed(case["alternative_raw"]))
    if "grounded" in case["options"]:
        parts.append("Grounded alternative: " + packed(case["options"]["grounded"]["prediction"]))
    return "\n".join(parts)


def choices(case):
    return {k: v["description"] for k, v in case["options"].items()}


VERIFIER_TASK = """Judge textual attribution. Retain a claim only when the directed relation, speaker, certainty and every target's identity, framing, source relationship and actual issuer are supported. A narrator and a quoted speaker can disagree. Select the complete assignment most directly supported by the passage. Each edit changes only the fields it specifies. Use unresolved for missing evidence and reject only for explicit contradiction of the proposition as attributed."""
TRIAGE = {
    "supported": "The complete original assignment follows from the passage.",
    "contradicted": "The text explicitly conflicts with at least one original field.",
    "insufficient": "The text does not establish the entire original assignment.",
}
