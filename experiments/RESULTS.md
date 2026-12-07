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
