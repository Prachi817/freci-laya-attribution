"""Exploratory development repair: recombine any allowed actor and label for a fixed oracle pair."""

import argparse
from .common import CERTAINTIES, FRAMES, SOURCES, OUT, WORK, rows, write
from .decisions import cases_for
from .metrics import complete
from .inference import LocalModel, arr, enum, obj
from .evaluate import references
from .common import packed, keyed

PROMPT = """Reconstruct the best complete FrECI attribution for the given directed causal proposition. The passage and candidate actors are fixed. Use keep if the proposed claim is correct. Use revise to reconstruct everything necessary, including any number of relevant targets, each target's own source category, evaluative framing and actual issuer. The speaker field names the person advancing this explanation; use null for unnamed narrator. Author means the narrator, Target means the target itself, Ally and Opponent express the speaker's relationship to that particular target and Third_Party is an outside speaker. Use unresolved if the evidence cannot resolve the assignment. Reject only for explicit contradiction. Respond using only the supplied actors and labels."""


def run(port):
    ws = keyed(rows(WORK / "oracle_inputs.jsonl"), "window_id")
    model = LocalModel("resolver", port)
    decisions = []
    for c in cases_for("oracle"):
        if c["split"] != "dev":
            continue
        names = c["candidate_names"]
        person = enum([None, *names])
        target = obj(
            {
                "entity": enum(names or [""]),
                "framing": enum(FRAMES),
                "source": enum([*SOURCES, None]),
                "actual_issuer": person,
            }
        )
        ts = arr(target)
        if not names:
            ts["maxItems"] = 0
        edit = obj(
            {"action": enum(["revise"]), "issuer": person, "certainty": enum(CERTAINTIES), "targets": ts}
        )
        schema = {"anyOf": [obj({"action": enum(["keep", "unresolved", "reject"])}), edit]}
        msg = (
            "Passage: "
            + c["evidence"]
            + "\nAllowed actors: "
            + packed(names)
            + "\nProposal: "
            + packed(c["raw_prediction"])
        )
        call = model.call("fullschema." + c["case_id"], PROMPT, msg, schema, 750)
        val = call["value"] or {"action": "unresolved"}
        action = val["action"]
        final = c["prediction"] if action == "keep" else None
        if action == "revise":
            final = {k: v for k, v in val.items() if k != "action"} | {
                k: c["prediction"][k] for k in ["cause", "effect"]
            }
        decisions.append(
            {
                "case_id": c["case_id"],
                "window_id": c["window_id"],
                "action": action,
                "final_prediction": final,
                **{
                    k: call[k]
                    for k in [
                        "signature",
                        "model_revision",
                        "prompt_revision",
                        "error",
                        "elapsed_ms",
                        "input_tokens",
                        "output_tokens",
                    ]
                },
            }
        )
    # Scoring takes place after every decision is fixed, against development references only.
    ref = references(ws, "dev")
    for d in decisions:
        gold = ref[d["window_id"]][0]
        d.update(
            exact=complete(gold, d["final_prediction"]), relaxed=complete(gold, d["final_prediction"], True)
        )
    write(OUT / "full_schema_dev.jsonl", decisions, lines=True)
    print(
        len(decisions),
        "development cases;",
        sum(d["exact"] for d in decisions),
        "exact;",
        sum(d["relaxed"] for d in decisions),
        "relaxed",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18947)
    run(ap.parse_args().port)
