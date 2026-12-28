# Tracengine 0.2 detector benchmarks

For the current photo classifier see [Image Detector v2](image-v2.md). This page documents the v1 baseline, Python classifier and copy-move checks.

Both classifiers are **opt-in review tools**. The fraction of a project made with AI is unknown. A low score cannot clear a file and a high score cannot establish authorship. The models run locally on CPU using data-only JSON weights. No scan content is used to train them.

## Interpreting the results

Recall counts how often AI-labeled examples were flagged. The false positive rate counts how often examples labeled real or human were flagged. ROC AUC measures ranking across thresholds. Scores are uncalibrated. A score of 0.9 gives neither an AI probability nor a percentage of AI work.

We set each review threshold to the higher of 0.5 and the empirical 99th percentile of negative validation scores, rounding the percentile index up. This does not guarantee a 1% false positive rate in practice. Rates below use only eligible retained examples. Recompressed and reformatted examples are transformations of the same test inputs.

| Evaluation | AI flagged (recall) | Human or real flagged (false positives) | ROC AUC |
| --- | ---: | ---: | ---: |
| Original images | 94/873 (10.77%) | 8/408 (1.96%) | 0.7712 |
| JPEG quality 72 | 84/870 (9.66%) | 7/408 (1.72%) | 0.7852 |
| External images | 306/2,283 (13.40%) | 98/3,700 (2.65%) | 0.6087 |
| Additional external holdout | 113/809 (13.97%) | 11/1,586 (0.69%) | 0.7818 |
| Python by held-out task | 100/494 (20.24%) | 0/494 (0.00%) | 0.9361 |
| Reformatted Python | 103/487 (21.15%) | 2/489 (0.41%) | 0.9094 |

These are development benchmarks. Scores on earlier versions of these splits were inspected while correcting preprocessing and sensitivity to formatting. The training, validation and test partitions are disjoint within each final run. Dataset labels, creator independence, source pipeline differences and training overlap between upstream generators and the evaluation corpora have not been independently verified. Run a new blinded evaluation before public claims or consequential use.

## Image classification

The selected image model uses logistic regression on standardized, clipped features. Training used 6,914 originals and 6,882 eligible JPEG variants. Another 1,808 originals determined the review threshold of 0.9130.

| Source and class | Input | Ineligible | Repeated fingerprint | Retained |
| --- | ---: | ---: | ---: | ---: |
| Development, AI | 5,195 | 848 | 201 | 4,146 |
| Development, real | 5,500 | 923 | 1 | 4,576 |
| Test, AI | 1,000 | 116 | 11 | 873 |
| Test, real | 1,000 | 184 | 408 | 408 |
| External, AI | 2,500 | 217 | 0 | 2,283 |
| External, real | 4,000 | 300 | 0 | 3,700 |
| Holdout, AI | 833 | 24 | 0 | 809 |
| Holdout, real | 1,667 | 79 | 2 | 1,586 |

The image model examines the central square resized to 160 × 160. Features describe colour, residuals, local texture, correlations, Laplacian response and DCT bands. Small, extreme-aspect, low-contrast or palette-dominated inputs can be skipped. The model can learn camera, resize or compression differences. This makes screenshots, illustrations, scans, edited photos and unseen generators especially uncertain.

We use the published train/test partition, prioritizing test examples and keeping only the first eligible example of each exact 16 × 16 mean-thresholded luminance fingerprint. This heuristic can merge different images or miss related variants. A hash of the fingerprint reserves approximately one fifth of retained training originals for validation. Each training original also contributes a quality-72 JPEG variant when eligible. Two models were compared. The boosted trees detected more positives at the validation threshold (16.2% versus 13.8%). Their external AUC of 0.5293 led us to reconsider that selection rule. We chose the smaller linear model, which also had slightly higher validation AUC (0.8234 versus 0.8204). Full results for both appear in the image report. This decision used the first external results, so we treat them as development measurements.

The first two external shards are label-segregated. A third shard of 2,500 images, kept unscored until the selection rule was fixed, provides an additional check. We deduplicate fingerprints within this new shard and withhold exact feature-vector matches to prior examples. All external shards are from one collection. These tests do not establish performance on independent camera photos or new generators.

## Python classification

The Python model uses 110 depth-three gradient-boosted trees. Training used 3,026 originals plus 2,983 eligible reformatted versions. Another 610 originals determined the review threshold of 0.8996. The original test included 988 solutions.

We normalize nonbreaking spaces and Markdown fences in corpus records, drop unparsable or ineligible samples and deduplicate exact syntax trees. Each source/task contributes equal numbers of AI and human solutions before augmentation. A deterministic task-name hash assigns all solutions for a task to the same split. Related tasks with different names can still overlap. The model uses syntax counts and formatting statistics. Agent Trace claims, repository history and disclosure phrase matches remain separate.

The first model trained on originals alone flagged 184/494 AI and 1/494 human examples. After rewriting the test files through Python’s AST unparser, which standardizes formatting and drops comments, it flagged 169/487 AI and 16/489 human examples. Including similarly normalized variants during training reduced false flags to 2/489 on this stress test. This came at a substantial cost in recall. The shipped model prioritizes caution, missing roughly four out of five AI examples. A zero count on human originals does not imply a zero real-world error rate.

Exercise solutions differ from production codebases. No language beyond Python has a trained model in this release. We have no reliable estimate for multi-author repositories, mixed authorship, copied code, compiled software or unseen generators.

## Single-image copy-move test

Of the first 120 real-labeled external images, 116 had both dimensions at least 320 px. Each was resized to 480 × 400. The test copied a 152 × 152 patch by (+220, +180) and checked whether the detected displacement matched exactly. It found the correct displacement in **98/116 (84.5%)** before compression and **95/116 (81.9%)** after JPEG quality 82. There were **0/116** candidates on the resized controls.

This measures translation recovery for one relatively large patch geometry. It does not measure mask accuracy, general tamper detection or Photoshop identification. Repeating textures can cause false matches. Small, smoothed, scaled, rotated or externally inserted edits may be missed.

## Reproduce locally

Use a separate Python 3.12 environment. Allow roughly 5 GiB of disk for the public datasets plus the environment. Only the download commands need network access after package installation. Re-running training replaces the local weights and reports. Platform and numerical library differences can affect results.

```sh
python -m pip install -r requirements-train.txt
python ml/download.py python corpora
python ml/train.py python corpora
python ml/download.py image corpora
python ml/train.py image corpora
python ml/check_copy_move.py corpora
```

Inspect [image results](../ml/image_benchmark.json), [Python results](../ml/python_benchmark.json) and [copy-move counts](../ml/copy_move_benchmark.json). Model training uses the same feature extractors as the API. Runtime inference needs neither scikit-learn nor PyArrow. Training involves several gigabytes of untrusted third-party data. Use a disposable environment with no credentials.

## Data attribution

- julienlucas (2026), [Midjourney, DALL-E, Stable Diffusion, Nano Banana Pro vs Real Images Dataset](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-nanobananapro-dataset). Image development and original test sets.
- Parvesh Rawal (2025), [AI-vs-Real Dataset](https://huggingface.co/datasets/Parveshiiii/AI-vs-Real). External image test and synthetic copy-move backgrounds.
- serafeimdossas, [Python AI Code Detection](https://huggingface.co/datasets/serafeimdossas/ai-code-detection). Includes Rosetta Code and Project CodeNet material and generated solutions.

Revision-pinned inputs and digests are in [corpus.json](../ml/corpus.json) and [download.py](../ml/download.py). The dataset cards list MIT terms. No raw samples are distributed here. Review upstream work permissions, attributions and model distribution terms before a commercial release.
