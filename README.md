# FrECI Adaptive Attribution

**Can a lightweight verifier decide which proposed causal claims need a larger model, while preserving correct attributions and reducing total cost?**

A causal extraction system must preserve more than the relationship between two events. It must also identify who advances the explanation, who is credited or blamed, and how strongly the source commits to it. This project studies selective verification of those structured claims.

## A concrete example

This example is invented for explanation; it is not a dataset item or model result.

> “The workers said the operator's mistake caused the explosion. The inspector rejected that explanation.”

A proposed record might correctly identify **mistake → explosion** but incorrectly name **the inspector** as the speaker advancing that explanation. A verifier should preserve the workers' allegation and the inspector's rejection as distinct perspectives. It should not silently turn a reported allegation into an endorsed fact.

The lightweight verifier examines a proposed claim and its evidence. It can retain a supported assignment or send the case to a larger model. The larger model can confirm, correct, explicitly reject, or leave the claim unresolved. Every original proposal remains in the evaluation record.

## The research questions

1. Can a lightweight verifier detect incorrect speaker, target, certainty, and source-role assignments?
2. Can it identify cases where a larger model actually helps?
3. Does selective escalation reduce total cost at comparable complete-claim quality?
4. Does verification preserve correct claims and perspectives, rather than improving apparent accuracy by dropping difficult cases?

Hold the initial proposals, candidate coverage, available evidence, and correction options fixed across the main comparisons. This isolates the routing decision from changes in extraction or context.

## How to test the idea

Compare the frozen extractor alone, a large model on every proposal, a lightweight verifier alone, and selective routing. Include confidence-based routing, a conventional classifier, and random routing at matched escalation rates. Laya is one candidate verifier; its advantage must be demonstrated rather than assumed.

Evaluate complete-claim precision, recall, and F1; speaker and target binding; correct-claim retention; abstention; escalation; and total runtime or compute cost, including the router. Separate actual extractor outputs from an oracle-candidate diagnostic. A router cannot repair an event or actor that is absent from the allowed candidate set.

## Current starting point

The starter implementation includes raw-text preparation, candidate detection, extraction, constrained corrections, routing policies, evaluation, and blind-review support. An earlier feasibility pilot found severe candidate-coverage and verification problems: every routing arm had zero complete-claim F1 on its small held-out sample, and the tested Laya routing configuration took more serial inference time than the all-large comparator.

A separate controlled challenge showed that repairing altered claims could come at the expense of damaging correct originals. Independent human review of the pilot remains pending. These findings make candidate coverage, preservation of correct claims, and discriminating support from contradiction the first research priorities; they do not establish a cost or quality advantage.

This repository is an introduction and implementation starting point. The corpus, topic selections, frozen model calls, predictions, and run artifacts are not included, so a fresh checkout does not replay the original pilot.

## A useful first contribution

1. Inspect a small sample and distinguish the speaker, responsibility target, and target-relative source role.
2. Build a balanced, independently checked set of correct and incorrect bindings.
3. Diagnose missing candidates separately from incorrect attribution decisions.
4. Compare simple routing baselines and track both repairs and damage before increasing the model or dataset size.

This direction suits an interest in information extraction, structured prediction, model evaluation, and efficient inference.

## Explore the repository

| File or folder | Purpose |
| --- | --- |
| [Research plan](notes/research_plan.md) | Study design, baselines, metrics, and limitations |
| [Implementation guide](notes/implementation.md) | Code map and requirements for a future local study |
| [Extractor](freci/extract.py) | Structured predictions grounded in the visible passage |
| [Correction options](freci/decisions.py) | Legal edits and explicit unresolved or rejection outcomes |
| [Verification](freci/verify.py) | Matched evidence and decision prompts |
| [Routing policies](freci/policy.py) | Development-fitted escalation and comparison policies |
| [Metrics](freci/metrics.py) | Complete-claim matching and attribution diagnostics |
| [Review support](freci/review.py) | Blind evidence-based judgments and disagreement handling |

Python 3.12 or later runs the synthetic regression checks without downloading a model or corpus:

```bash
python3 -m unittest discover -s tests -v
```

Checks requiring local corpus or experiment artifacts are skipped when those inputs are absent. See the implementation guide before running inference.

## How this differs from Adaptive Evidence Sufficiency

[Adaptive Evidence Sufficiency](https://github.com/trace-ai-lab/adaptive-evidence-sufficiency) asks **what additional text is needed to answer a question**. This project asks **which model should reconsider an existing structured claim**, using the same available evidence. Study the two interventions separately before combining them.
