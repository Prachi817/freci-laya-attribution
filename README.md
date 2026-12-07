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

## Results

Fine-tuned on the train topics, the lightweight verifier (Laya) beats the 7B model on target decisions at about 1/18 of its time. Off the shelf, it was the weakest system.

Target F1 on 120 locked test claims (actor, framing, source and speaker all right; cause-effect pair given):

| Setup | Target F1 | Time |
| --- | --- | --- |
| Base Laya only | 0.055 | |
| Extractor (Qwen2.5 1.5B) | 0.109 | |
| 7B only (Qwen2.5 7B) | 0.121 | 5815 s |
| 7B yes or base Laya >= 0.35, 7B framing | 0.176 | |
| Fine-tuned Laya only, seed 0 | 0.328 | 315 s |
| Fine-tuned Laya only, seed 1 | 0.346 | |

- Fine-tuned Laya - 7B, paired bootstrap: +0.206 [+0.133, +0.280] (seed 0), +0.225 [+0.153, +0.295] (seed 1). The two seeds do not differ significantly.
- Why it works: base Laya called 93% of gold targets Neutral. After fine-tuning it calls 40% Neutral (gold: 35%) and gets framing right for 51%, against 45% for the 7B.
- Routing low-confidence actors to the 7B did not hold up on new claims (-0.048 [-0.099, -0.004]). Adding the 7B on top of fine-tuned Laya lowers the score (0.270).

Figure: [experiments/figures/target_f1_finetuned.png](experiments/figures/target_f1_finetuned.png). Full results, error analysis and the comparison with the research questions: [experiments/RESULTS.md](experiments/RESULTS.md).

Limits:

- The gain is on the oracle track, where the gold cause-effect pair is given. On raw text, complete-claim F1 stays near 0 because the 1.5B extractor rarely finds the gold pair.
- The 120 test claims were also used for the earlier results. The fine-tuned setting was locked on 25 dev claims first, and training used train topics only, which share no topics with dev or test.
- Negated framings (Undermine_Credit, Exonerate_Blame) remain hard for every model.
- English only (R1). The 7B was not fine-tuned, so the comparison is a tuned small model against an untuned large one.

## What was done

1. Few-shot extraction with examples from train topics, and a narrator rule for source and speaker.
2. Per-actor target decisions: is this actor a target, and how is it framed ([freci/targets.py](freci/targets.py)).
3. Confidence routing from Laya to the 7B, which led on 30 test claims and then reversed on 80 new ones.
4. Diagnosis: candidates were found (55 of 57 dev gold actors), but framing was wrong.
5. Wider selection with 7B framing and a good-or-bad hint: 0.176.
6. Fine-tuning Laya on 6950 per-actor answers from the train topics ([freci/finetune.py](freci/finetune.py)): 0.328 and 0.346 over two seeds.

## Next steps

1. Fine-tune the 7B too, for a fair large-model comparison.
2. Improve raw-text extraction of the cause-effect pair, so complete-claim F1 can be measured.
3. Score a fresh batch of test claims that no earlier run has used.
4. Target the negated framings with more training examples.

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
| [Target decisions](freci/targets.py) | Per-actor target and framing decisions, routing and union arms |
| [Fine-tuning data](freci/finetune.py) | Laya training rows from train topics only |
| [Results](experiments/RESULTS.md) | All runs, bootstrap intervals and error analysis |

Python 3.12 or later runs the synthetic regression checks without downloading a model or corpus:

```bash
python3 -m unittest discover -s tests -v
```

Checks requiring local corpus or experiment artifacts are skipped when those inputs are absent. See the implementation guide before running inference.

## Reproduce the fine-tuned result

These steps need the local corpus, the prepared oracle inputs and the Laya 0.4.17 checkpoint (see the implementation guide).

```bash
# Training rows from train topics (4 train topics held out for the trainer's own check)
FRECI_WORK=$PWD/runs/laya_ft/work python -m freci.finetune

# Fine-tune (about 3.3 h on an Apple M3 GPU); stop any llama server first
laya-train --data runs/laya_ft/work/laya_train.jsonl --eval runs/laya_ft/work/laya_heldout.jsonl \
  --base <laya multilingual dir> --out runs/laya_ft/ckpt --device mps --max-len 320 --head-max-len 384 \
  --micro-batch 2 --grad-accum 32 --loss soft-ce --shuffle-options --seed 0

# Evaluate (the 7B server must be running for the 7B arms)
python -m freci.models serve resolver
FRECI_LAYA=$PWD/runs/laya_ft/ckpt FRECI_WORK=$PWD/runs/oracle20/work FRECI_RESULTS=$PWD/runs/laya_ft/results_test \
  python -m freci.targets --split test --examples large --thresholds 0.6 --union 0.35 --hint
```

## How this differs from Adaptive Evidence Sufficiency

[Adaptive Evidence Sufficiency](https://github.com/trace-ai-lab/adaptive-evidence-sufficiency) asks **what additional text is needed to answer a question**. This project asks **which model should reconsider an existing structured claim**, using the same available evidence. Study the two interventions separately before combining them.
