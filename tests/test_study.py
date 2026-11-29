"""Regression checks for leakage, role binding, duplicates and denominator handling."""

import copy
import unittest
from collections import defaultdict

from freci.candidates import detect
from freci.common import OUT, WORK, read, rows
from freci.extract import bind
from freci.metrics import complete, diagnostics, matching, per_window
from freci.policy import fit


def ref(name, aliases=()):
    return {"name": name, "mentions": list(aliases)}


def event(word, start):
    return {"text": word, "start": start, "end": start + len(word)}


def example():
    g = {
        "claim_id": "g",
        "cause": event("blocked", 4),
        "effect": event("stopped", 14),
        "issuer": ref("A"),
        "certainty": "Partial_Affirmative",
        "targets": [
            {"entity": ref("A"), "source": "Target", "framing": "Credit", "actual_issuer": ref("A")},
            {
                "entity": ref("B", ["the board"]),
                "source": "Opponent",
                "framing": "Blame",
                "actual_issuer": ref("A"),
            },
        ],
    }
    p = {
        **g,
        "issuer": "A",
        "targets": [
            {**t, "entity": t["entity"]["name"], "actual_issuer": "A"} for t in reversed(g["targets"])
        ],
    }
    return g, p


class MatchingTests(unittest.TestCase):
    def test_direction_source_scope_and_certainty(self):
        g, p = example()
        self.assertTrue(complete(g, p))
        for bad in [
            {**p, "cause": p["effect"], "effect": p["cause"]},
            {**p, "certainty": "Full_Affirmative"},
            {**p, "issuer": None},
        ]:
            self.assertFalse(complete(g, bad))
        for field, value in [("source", "Target"), ("actual_issuer", "B"), ("framing", "Credit")]:
            bad = copy.deepcopy(p)
            bad["targets"][0][field] = value
            self.assertFalse(complete(g, bad))

    def test_alias_and_overlap_are_separate(self):
        g, p = example()
        p["targets"][0]["entity"] = "the board"
        self.assertFalse(complete(g, p))
        self.assertTrue(complete(g, p, True))
        p["effect"] = event("stopp", 14)
        self.assertFalse(complete(g, p))
        self.assertTrue(complete(g, p, True))

    def test_duplicate_predictions_and_missing_gold(self):
        g, p = example()
        refs = {"w": [g], "z": [{**g, "claim_id": "missed"}]}
        ids = per_window({"w": [("a", p), ("b", p)]}, refs, complete)
        self.assertEqual(len(ids), 1)
        self.assertEqual(sum(map(len, refs.values())) - len(ids), 1)
        self.assertEqual(per_window({"w": [("a", None)]}, refs, complete), {})

    def test_maximum_matching_recovers_ambiguous_pair(self):
        self.assertEqual(len(matching(["ab", "a"], ["a", "b"], lambda a, b: b in a)), 2)

    def test_conditional_coverage_counts_abstention(self):
        g, p = example()
        c = {"prediction": p, "case_id": "p", "window_id": "w"}
        m = diagnostics([c], {"w": [g]}, {"p": None})
        self.assertEqual(m["comparable"], 1)
        self.assertEqual(m["binding_coverage"], 0)
        self.assertIsNone(m["issuer_accuracy"])
        self.assertEqual(m["target_set_micro_f1"], 0)

    def test_null_source_is_distinct(self):
        g, p = example()
        g["targets"][1]["source"] = None
        self.assertFalse(complete(g, p))
        p["targets"][0]["source"] = None
        self.assertTrue(complete(g, p))

    def test_empty_and_implicit(self):
        g, p = example()
        g.update(targets=[], cause=None)
        p.update(targets=[], cause=None)
        self.assertTrue(complete(g, p))
        p["cause"] = event("blocked", 4)
        self.assertFalse(complete(g, p))


class InputTests(unittest.TestCase):
    def test_unicode_offsets_and_unavailable_candidates(self):
        w = {"track": "actual", "evidence": "甲攻击导致停火。", "start": 3}
        raw = {
            "cause": "攻击",
            "effect": "停火",
            "targets": [],
            "issuer": "",
            "certainty": "Full_Affirmative",
        }
        p = bind(w, raw)
        self.assertEqual(p["cause"], event("攻击", 4))
        with self.assertRaises(ValueError):
            bind(w, {**raw, "issuer": "某人"})
        self.assertEqual(
            detect(w["evidence"], "zh", {"zh": {"攻击": 2, "停火": 1, "逃跑": 100}}), ["攻击", "停火"]
        )

    def test_router_refuses_test_labels(self):
        with self.assertRaises(ValueError):
            fit([{"split": "test"}], {}, {}, {})

    @unittest.skipUnless((WORK / "actual_inputs.jsonl").is_file(), "run prepare first")
    def test_raw_inputs_are_gold_free_and_disjoint(self):
        actual = rows(WORK / "actual_inputs.jsonl")
        oracle = rows(WORK / "oracle_inputs.jsonl")
        self.assertFalse(
            any(
                {
                    "claim_id",
                    "given_pair",
                    "target_ids",
                    "reference",
                    "issuer",
                    "certainty",
                    "candidate_names",
                }
                & w.keys()
                for w in actual
            )
        )
        self.assertTrue(all("given_pair" in w for w in oracle))
        split = read(OUT / "split_manifest.json")["pilot_groups"]
        groups = {}
        for w in [*actual, *oracle]:
            self.assertEqual(w["split"], split[w["topic"]])
            self.assertEqual(groups.setdefault(w["article_id"], w["split"]), w["split"])
        grouped = defaultdict(list)
        for w in actual:
            grouped[w["release"], w["document_id"]].append((w["start"], w["end"]))
        for spans in grouped.values():
            order = sorted(spans)
            self.assertTrue(all(a[1] <= b[0] for a, b in zip(order, order[1:])))


class ReleaseOutputTests(unittest.TestCase):
    @unittest.skipUnless((OUT / "predictions/manifest.json").is_file(), "run export first")
    def test_normalized_prediction_tables(self):
        from freci.common import DATA, VERSIONS, keyed

        for v in VERSIONS:
            source = DATA / v
            exported = OUT / "predictions" / v
            docs = keyed(rows(source / "documents.jsonl"), "document_id")
            claims = keyed(rows(exported / "causal_claims.jsonl"), "claim_id")
            targets = keyed(rows(exported / "targets.jsonl"), "target_id")
            events = keyed(rows(exported / "events.jsonl"), "event_id")
            self.assertEqual(set(targets), {i for c in claims.values() for i in c["target_ids"]})
            expected_keys = set(rows(source / "causal_claims.jsonl")[0])
            for cid, c in claims.items():
                self.assertEqual(set(c), expected_keys)
                for i in c["target_ids"]:
                    t = targets[i]
                    self.assertEqual(t["claim_id"], cid)
                    self.assertEqual(t["document_id"], c["document_id"])
                    for m in t["entity"]["mentions"]:
                        self.assertEqual(docs[t["document_id"]]["text"][m["start"] : m["end"]], m["text"])
                for e in c["relation"].values():
                    if v == "R1" and e["trigger"]:
                        self.assertEqual(events[e["source_event_id"]]["trigger"], e["trigger"])
                    if v == "R3":
                        self.assertEqual(set(e), {"trigger"})

    @unittest.skipUnless((WORK / "challenge_key.jsonl").is_file(), "prepare the challenge first")
    def test_challenge_pairs_are_blind_and_share_evidence(self):
        from freci.common import keyed

        inputs = keyed(rows(WORK / "challenge_inputs.jsonl"), "case_id")
        pairs = defaultdict(list)
        for k in rows(WORK / "challenge_key.jsonl"):
            c = inputs[k["case_id"]]
            self.assertFalse({"mutation", "original_is_release", "claim_id"} & c.keys())
            pairs[k["pair"]].append((k["original_is_release"], c))
        for values in pairs.values():
            (a, x), (b, y) = values
            self.assertNotEqual(a, b)
            self.assertEqual(x["topic"], y["topic"])
            self.assertEqual(x["split"], y["split"])
            self.assertEqual(x["evidence"], y["evidence"])
            self.assertEqual(x["raw_prediction"], y["alternative_raw"])


if __name__ == "__main__":
    unittest.main()
