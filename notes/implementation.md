# Implementation guide

The code is a starting point from an exploratory study. The corpus, corpus-specific manifests, topic selections, frozen model calls, and results are kept outside this repository. The synthetic unit tests can run without those artifacts.

## Code map

- `freci/prepare.py` separates actual raw-text inputs from oracle diagnostic inputs and checks related-document splits.
- `freci/candidates.py` proposes trigger candidates from training data.
- `freci/extract.py` generates and grounds structured claims.
- `freci/decisions.py` defines comparable correction options.
- `freci/verify.py` applies a larger-model or Laya verifier.
- `freci/policy.py` fits development-only routing thresholds and baseline policies.
- `freci/metrics.py` and `freci/evaluate.py` score complete claims, attribution, coverage, retention, and cost.
- `freci/challenge.py` separates controlled binding tests from natural extraction.
- `freci/review.py` prepares blind judgments and compares independent returns.
- `freci/replay.py` is an original-study replay tool requiring the omitted frozen outputs; it is not a fresh-checkout demo.

## Local study requirements

Before preparation, obtain an authorized R1/R3 release and create these local files in `experiments/`:

| Local file | Expected role |
| --- | --- |
| `drive_release.json` | A `files` mapping from corpus-relative filenames to verified `sha256` values; optional `source` records release provenance |
| `published_topic_splits.json` | `train`, `dev`, and `test` topic lists, with linked families kept together |

These filenames are retained for compatibility with the research code; no Drive link or file identifier is required by the checksum verifier. The preparation code expects the FrECI normalized documents, claims, targets, events, articles, topics, segments, and alignment tables. Inspect its checks before adopting a different release.

Set `FRECI_DATA` to the authorized corpus root. Its portable default is `data/freci/` beneath the repository. `FRECI_WORK`, `FRECI_RESULTS`, and `FRECI_MODELS` can redirect local generated artifacts and model caches. The shared `experiments/pilot.json` records study settings, not evaluation data.

Model file URLs, revisions, and checksums are retained in `experiments/models.json` and `experiments/laya_model.json`. The bundled runtime manifest targets macOS arm64; other systems need a compatible llama.cpp runtime specified through `LLAMA_SERVER`. `requirements-laya.txt` records the original Laya environment. No model files or runtime binaries are included.

The model fetch command downloads large external files, and inference requires local workers and study inputs. Neither is needed to understand the idea or run the synthetic tests. New inference has not been run for this introductory repository.

Keep reference labels out of actual inference inputs. Record new model, data, and prompt versions, and measure router overhead as part of the total. The existing small pilot does not establish a general multilingual or efficiency result.

The ignore rules exclude local datasets, corpus manifests, outputs, credentials, caches, and environments. Review new artifacts before adding them to version control.
