# Results so far (2026-11-29)

English R1 only. Split 36 train / 5 dev / 10 test topics. Extractor Qwen2.5 1.5B, large model Qwen2.5 7B, verifier Laya 0.4.17.
Raw outputs live in runs/ (not tracked); a copy is in ~/Downloads/freci_results_2026-11-29.tar.gz.

## 1. Full pipeline, test split

Complete-claim F1 is 0.00 for every arm in every run below. Target F1 here is target identity only (comparison.csv, target_set_micro_f1).

| Run | Track | Extractor | All large | Laya only | Laya router |
|---|---|---|---|---|---|
| baseline_w4 (4 windows) | oracle | 0.23 | 0.17 | 0.19 | 0.24 |
| results (8 windows) | oracle | 0.23 | 0.17 | 0.19 | 0.24 |
| x7b_w8 (7B extractor) | oracle | 0.71 | 0.63 | 0.60 | 0.67 |
| fs15_w8 (1.5B + examples) | oracle | 0.57 | 0.43 | 0.52 | 0.57 |
| fsrule15_w8 (+ narrator rule in code) | oracle | 0.57 | 0.49 | 0.53 | 0.57 |
| fsprompt15_w8 (narrator rule in prompt) | oracle | 0.61 | 0.53 | 0.52 | 0.61 |

Notes:
- Raw-text track: directed cause-effect pair F1 stays at 0.02-0.08 in every run, so complete claims cannot be scored.
- 7B extractor: best target identity, but issuer accuracy 0.10 on oracle and about 2 h 20 min to extract.
- Narrator rule in code: per-target source and speaker correct goes from 0 to 23 of 44 actors. The same rule written in the prompt is ignored by the 1.5B.
- The fixed correction options have a best possible exact score of 0, so routing cannot help complete-claim F1.

## 2. Per-actor target decisions (freci/targets.py)

Oracle pair fixed. Each candidate actor gets two questions: target or not, then framing. Target F1 here requires actor, framing, source and speaker.

oracle6 (6 oracle claims per topic), test, 30 claims, 154 actors, threshold 0.6 locked on dev:

| Arm | Target F1 | Complete | To 7B | Seconds |
|---|---|---|---|---|
| Extractor | 0.099 | 0/30 | 0 | 0 |
| Laya only | 0.097 | 0/30 | 0 | 190 |
| 7B only | 0.121 | 0/30 | 154 | 787 |
| Laya router @0.6 | 0.168 | 1/30 | 63 | 535 |

Bootstrap over claims: router minus 7B CI [0.007, 0.105]; router minus extractor CI includes 0. Small counts (gold targets 71; 7B finds 21, Laya 14).

Worked actor examples, dev, 25 claims, 124 actors:

| Setup | Laya only | 7B only | Router @0.6 |
|---|---|---|---|
| No examples | 0.056 | 0.078 | 0.119 |
| Examples for both | 0.000 | 0.125 | 0.000 |
| Examples for 7B only (locked config) | 0.056 | 0.125 | 0.133 (39 of 124 to 7B) |

Examples help the 7B (framing 8 vs 4 correct) but make Laya pick no targets and run 4x slower.

## 3. Locked test, larger set (2026-12-06)

oracle15 (15 oracle claims per topic), fixed subset of 80 test claims, 395 actors, 178 gold targets. Config locked on dev: Laya without examples, 7B with examples, threshold 0.6.
Command: `FRECI_WORK=runs/oracle15/work FRECI_RESULTS=runs/oracle15/results python -m freci.targets --split test --examples large --thresholds 0.6 --limit 80`

| Arm | Target F1 | Correct / predicted | Complete | To 7B | Seconds |
|---|---|---|---|---|---|
| Extractor | 0.087 | 15 / 168 | 1/80 | 0 | 0 |
| Laya only | 0.057 | 7 / 66 | 2/80 | 0 | 331 |
| 7B only | 0.128 | 17 / 87 | 7/80 | 395 | 3587 |
| Laya router @0.6 | 0.081 | 9 / 45 | 5/80 | 144 | 1657 |

Bootstrap over claims, 2000 resamples, 95% CI:
- router - 7B: -0.048 [-0.099, -0.004]
- router - extractor: -0.006 [-0.070, +0.055]
- 7B - extractor: +0.042 [-0.035, +0.119]
- router - Laya: +0.023 [-0.027, +0.075]

The router gain from section 2 does not hold: on this larger test the router is worse than the 7B alone, and no arm is clearly better than the extractor.
Every arm selects too few targets (at most 87 predicted for 178 gold). The 10-claim fsrule15_w8 test (Laya 0.129, 7B 0.061) also did not confirm its dev gain.

## 4. Framing, not selection, is the main loss (2026-12-06)

Dev check on cached answers (oracle6 dev, 25 claims, 57 gold targets): even if every candidate is a target, only 10 gold targets are fully right. 55 of 57 gold actors are in the candidate list and 40 also get source and speaker right, but framing is right for only 15-19. Laya says Framing_Neutral for almost every actor.

New options in freci.targets: `--union t` selects actors with Laya target probability >= t (or a 7B yes) and asks the 7B the framing question for each; `--hint` adds a good-or-bad effect hint to that question; `--skip n` skips the first n claims of the fixed order.

Dev (25 claims), target F1:

| Setup | No hint | Hint |
|---|---|---|
| Laya >= 0.4, 7B framing | 0.139 | 0.158 |
| Laya >= 0.35, 7B framing | 0.153 | 0.169 |
| 7B yes or Laya >= 0.4, 7B framing | 0.148 | 0.167 |
| 7B yes or Laya >= 0.35, 7B framing | 0.164 | 0.180 |

Locked on dev: cutoff 0.35 with hint. Main arm Laya >= 0.35 + 7B framing; second arm 7B yes or Laya >= 0.35.

Locked test on the 70 oracle15 test claims not used in section 3 (`--skip 80`), 351 actors, 158 gold targets:

| Arm | Target F1 | Correct / predicted | 7B calls | Seconds |
|---|---|---|---|---|
| Extractor | 0.121 | 18 / 139 | 0 | 0 |
| Laya only | 0.056 | 6 / 58 | 0 | 405 |
| 7B only | 0.124 | 14 / 68 | 351 | 3735 |
| Laya router @0.6 | 0.100 | 10 / 43 | 133 | 1819 |
| Laya >= 0.35 + 7B framing | 0.142 | 26 / 207 | 207 | 2604 |
| 7B yes or Laya >= 0.35 | 0.165 | 32 / 229 | 229 + 351 | 6569 |

Bootstrap over claims, 2000 resamples, 95% CI:
- Laya + framing - 7B: +0.019 [-0.043, +0.076]
- Laya + framing - extractor: +0.021 [-0.047, +0.093]
- 7B or Laya - 7B: +0.041 [-0.010, +0.095]
- 7B or Laya - extractor: +0.044 [-0.027, +0.114]

Both new arms rank above every earlier arm on test, as on dev, and find about twice as many correct targets as the 7B alone. No difference is significant. Laya + framing costs 70% of the 7B-only time.

## 5. Fresh test claims (2026-12-06)

runs/oracle20: prepare with 20 oracle claims per topic (pilot.json set to 20 only for this step). The 202 oracle15 claims are unchanged and 65 are added, 50 of them test. Same locked config as section 4, nothing re-tuned.

50 new test claims, 251 actors, 118 gold targets:

| Arm | Target F1 | Correct / predicted |
|---|---|---|
| Extractor | 0.091 | 10 / 101 |
| Laya only | 0.054 | 4 / 29 |
| 7B only | 0.118 | 9 / 35 |
| Laya router @0.6 | 0.059 | 4 / 18 |
| Laya >= 0.35 + 7B framing | 0.126 | 15 / 120 |
| 7B yes or Laya >= 0.35 | 0.193 | 25 / 141 |

Bootstrap, 2000 resamples, 95% CI:
- 7B or Laya - 7B: +0.075 [+0.009, +0.145]
- 7B or Laya - extractor: +0.102 [+0.012, +0.199]
- Laya + framing - 7B: +0.008 [-0.074, +0.097]

All 120 claims tested with the locked config (section 4's 70 + these 50), 602 actors, 276 gold targets:

| Arm | Target F1 | Correct / predicted |
|---|---|---|
| Extractor | 0.109 | 28 / 240 |
| 7B only | 0.121 | 23 / 103 |
| Laya >= 0.35 + 7B framing | 0.136 | 41 / 327 |
| 7B yes or Laya >= 0.35 | 0.176 | 57 / 370 |

- 7B or Laya - 7B: +0.055 [+0.013, +0.099]
- 7B or Laya - extractor: +0.068 [+0.011, +0.124]
- Laya + framing - 7B: +0.015 [-0.035, +0.065]
- Laya + framing - extractor: +0.027 [-0.027, +0.082]

Selecting with 7B yes or Laya >= 0.35 and asking the 7B for framing is the first setup that is clearly better than both the 7B alone and the extractor. It costs more than the 7B alone (it adds the framing calls). The cheaper Laya + framing arm is not clearly better. Complete-claim F1 is still near 0 (3 of 200).

## 6. Error analysis (120 locked test claims)

Figure: experiments/figures/target_f1.png (target F1 per arm with 95% bootstrap intervals).

270 gold targets are among the candidate actors. Laya labels 251 of them Framing_Neutral (93%), although only 95 are Neutral in gold; its framing is right for 94 (35%). The 7B with the hint is right for 84 of the 179 actors it was asked about (47%).

| Passage (test topics) | Cause -> effect | Actor | Gold | Laya | 7B |
|---|---|---|---|---|---|
| "Representatives of the Angolan, Cuban, and South African governments signed the New York Accords, granting Namibia independence and ending the direct participation of foreign troops in the civil war." | signed -> ending | Cuban | Credit | Neutral | Credit |
| "Part of the Russian garrison was able to retreat ... under the cover of Prussian cavalry" | cover -> retreat | Prussian cavalry | Credit | Neutral | Credit |
| "Japan's air defenses were powerless to stop the Allied raids." | -> raids | Japan's air defenses | Undermine_Credit | Exonerate_Blame | Neutral, not a target |
| "The coup ... was postponed one day after the government discovered where the conspirators were planning to assemble." | discovered -> postponed | the conspirators | Exonerate_Blame | Neutral | Blame |

The first two rows are the common fix: a positive outcome that Laya calls Neutral and the 7B, told to judge the effect first, labels Credit. The last two show what remains hard: labels that deny a contribution. The 7B's most common errors are Neutral labelled Blame (15), Credit labelled Blame (12) and Undermine_Credit labelled Blame (12).

## 7. Proposal vs findings

The project set out to show that a lightweight verifier can decide which claims need a larger model, keeping quality while cutting cost. It found a real accuracy gain on target decisions, but not the cost saving.

| Original research question | Finding |
|---|---|
| 1. Can a lightweight verifier detect wrong speaker, target, certainty and source-role assignments? | Only partly. Laya alone is the weakest arm (0.055) and labels 93% of gold targets Neutral. Speaker and source errors were fixed by a deterministic narrator rule, not by the verifier. |
| 2. Can it identify cases where a larger model helps? | Not as a confidence gate: routing led on 30 test claims (0.168 vs 0.121) but lost on 80 new ones (-0.048 [-0.099, -0.004]). Laya's target probability helps as a way to widen the 7B's selection (7B yes or Laya >= 0.35). |
| 3. Does selective escalation reduce cost at comparable complete-claim quality? | Not shown. Complete-claim F1 is about 0 for every arm. The best target-F1 arm costs more 7B time than the 7B alone; the cheaper arm (70% of the 7B time) is not clearly better. |
| 4. Does verification preserve correct claims rather than dropping hard ones? | The best arm finds more correct targets (57 vs 23 of 276) by predicting more (370 vs 103), so precision falls (15% vs 22%) while recall rises. Repair versus damage on full claims was not measured. |

Separating missing candidates from wrong decisions, the proposal's suggested first step, held up: 55 of 57 dev gold actors were in the candidate list, so the loss came from decisions, mostly framing.

## 8. Fine-tuned Laya

Section 6 showed Laya's loss is framing. We fine-tuned it on per-actor target and framing answers from the 36 train topics only (6950 actors, 2988 targets), in the same prompt format it sees at test time. Four train topics were held out for the trainer's own check (610 actors). Training: laya 0.4.17 `laya-train`, 4 epochs, soft-ce loss, shuffled options, max length 320, batch 2 x 32 accumulation, about 3.3 h on an M-series GPU (MPS).

Build and train:

    FRECI_WORK=$PWD/runs/laya_ft/work python -m freci.finetune
    laya-train --data runs/laya_ft/work/laya_train.jsonl --eval runs/laya_ft/work/laya_heldout.jsonl --base <laya multilingual dir> --out runs/laya_ft/ckpt --device mps --max-len 320 --head-max-len 384 --micro-batch 2 --grad-accum 32 --loss soft-ce --shuffle-options

Evaluate with `FRECI_LAYA=runs/laya_ft/ckpt`; the tuned model gets its own cache entries.

Held-out train topics (880 answers): accuracy 0.456 -> 0.813, calibration error 0.117 -> 0.030.

Dev (25 claims), used to lock the setting before any test run: tuned Laya alone 0.336, 7B alone 0.125, 7B yes or tuned Laya >= 0.35 with 7B framing 0.256. Adding the 7B now hurts, so the locked setting is tuned Laya alone.

Test, the same 120 locked claims as sections 5 and 6:

| Arm | Target F1 | Correct / predicted |
|---|---|---|
| Extractor | 0.109 | 28 / 240 |
| 7B only | 0.121 | 23 / 103 |
| Base Laya | 0.055 | 10 / 87 |
| 7B yes or base Laya >= 0.35 (section 5 best) | 0.176 | 57 / 370 |
| 7B yes or tuned Laya >= 0.35 | 0.270 | 78 / 302 |
| Tuned Laya alone | 0.328 | 89 / 267 |

Paired bootstrap, 2000 resamples:

- Tuned Laya - 7B: +0.206 [+0.133, +0.280]
- Tuned Laya - base Laya: +0.273 [+0.199, +0.350]
- Tuned Laya - section 5 best: +0.151 [+0.092, +0.214]
- Tuned Laya - extractor: +0.219 [+0.140, +0.300]

Cost: tuned Laya took 315 s on CPU for the 602 actors, against 5815 s for the 7B, about 18 times less. Complete claims (all 200 test claims, gold cause-effect pair given): tuned Laya 29, 7B 10.

On selected actors the tuned model no longer collapses to Neutral: Neutral 104, Credit 70, Blame 59, Exonerate_Blame 22, Undermine_Credit 12.

Second seed: the same training with `--seed 1` gives held-out accuracy 0.818 (seed 0: 0.813), dev 0.294 (seed 0: 0.336) and test 0.346 (95 / 273 correct). Seed 1 - 7B: +0.225 [+0.153, +0.295]; seed 1 - seed 0: +0.018 [-0.023, +0.061], so the two runs agree.

Caveats: these 120 test claims were already scored in sections 5 and 6, so they are not new. The setting was locked on dev before the test run (runs/laya_ft/LOCKED.md), and the training data comes only from train topics, which do not overlap dev or test topics. Two seeds is still a small sample of training runs. It is still the oracle track: complete-claim F1 on raw text is unchanged, because the 1.5B extractor still rarely finds the gold pair.

This changes the answers to research questions 1 to 3 in section 7. A fine-tuned verifier on its own beats the 7B on target decisions, at a fraction of its time.
