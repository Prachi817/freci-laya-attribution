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

## 3. Not finished

- Locked test of the config above on oracle15 (15 oracle claims per topic, first 80 test claims). Extraction finished (202 oracle claims, 120 raw passages); the target-decision step never started and was stopped.
  To run it: `FRECI_WORK=runs/oracle15/work FRECI_RESULTS=runs/oracle15/results python -m freci.targets --split test --examples large --thresholds 0.6 --limit 80`
- fsrule15_w8 earlier 10-claim test (Laya 0.129, 7B 0.061) did not confirm its dev gain; treat section 2 as preliminary.
