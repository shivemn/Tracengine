# Image Detector v2

Tracengine uses a frozen ViT-Tiny encoder and a locally trained binary classifier. The optional result suggests when to review a photo. Its score is uncalibrated. Low scores leave origin unresolved, and high scores can be false alarms. Avoid using this signal to penalize a creator or authenticate evidence.

## Results at the shipped thresholds

| Evaluation | AI / real | Recall v1 → v2 | False positives v1 → v2 | Balanced accuracy v1 → v2 |
| --- | ---: | ---: | ---: | ---: |
| julienlucas test | 870 / 408 | 10.80% → 25.98% | 1.96% → 1.47% | 54.42% → 62.25% |
| JPEG stress test | 867 / 408 | 9.69% → 23.53% | 1.72% → 1.23% | 53.99% → 61.15% |
| AI-vs-Real held-out shard | 808 / 1,585 | 13.98% → 61.51% | 0.69% → 0.44% | 56.65% → 80.53% |
| Synthbuster Plus | 2,513 / 188 | 8.24% → 9.47% | 4.79% → 0.53% | 51.73% → 54.47% |
| COCO photo controls | 0 / 2,302 | — | 5.91% → 0.65% | — |

The comparison uses the same eligible images and each version's own review threshold. Recall is the fraction of AI-labeled examples flagged. The false positive rate is the fraction of real-labeled examples flagged. Balanced accuracy averages recall and specificity, giving both classes equal weight. ROC AUC evaluates ranking over thresholds. Neither accuracy nor model scores measure the fraction of AI work in a file.

The biggest gain was on the held-out AI-vs-Real shard, where v2 found 497 of 808 AI images. On Synthbuster Plus it found only 238 of 2,513. The latter includes 96/200 DALL·E 3 images and just 4/177 GLIDE images. Its single false alarm among 188 real Synthbuster Plus images leaves substantial uncertainty. On the larger COCO control sample, false alarms fell from 136 to 15 among 2,302 images.

The pooled test mix includes 8,674 original images and excludes the JPEG variants. V2 flagged 961/4,191 AI images and 29/4,483 controls, compared with 414 and 164 for v1. Accuracy rose from 54.57% to 62.43%, recall from 9.88% to 22.93%, and the false positive rate fell from 3.66% to 0.65%. Results depend on this collection mix and its labels. Do not extrapolate the pooled rates to user uploads.

See the [machine-readable results](../ml/image_v2_benchmark.json) for counts, eligibility, validation scores and the breakdown by generator. JPEG rows are transformed copies. Do not pool them with originals. V1 used only julienlucas for fitting. V2 also trains on development samples from AI-vs-Real, so its third shard tests new images from a known distribution. Earlier versions of the original and Rawal splits were examined during v1 development. Synthbuster Plus and COCO are the new cross-collection checks. The COCO sample is treated as photographic controls.

## Training and evaluation

1. Read revision-pinned Parquet files and verify their digests. Take a fixed-seed sample of up to 610 rows per julienlucas development shard and 1,850 per Rawal development shard. Process all rows in the designated evaluation shards. Never use user uploads.
2. Apply the existing photo eligibility checks to both detectors. Withhold very small, extreme-aspect, low-contrast or heavily flat images. Deduplicate before splitting, prioritizing test collections. Reject a 256-bit mean-thresholded grayscale thumbnail fingerprint within six bits of a retained one. This heuristic may merge distinct scenes or miss related variants.
3. Split development data by fingerprint hash into approximately 65% training, 15% model selection and 20% calibration. Keep eligible quality-72 JPEG variants of roughly one quarter of training samples in training only. The published julienlucas test receives its own JPEG stress test.
4. Concatenate 126 v1 color, texture and frequency features with 1,728 ViT features. The transformer sees the full frame resized to 160 × 160. It uses an interpolated positional grid, approximate GELU, patch means and standard deviations after blocks 3, 6, 10 and 12, and a final classification token. The v1 features still use a square center crop.
5. Standardize on training data, clip to six standard deviations and fit regularized logistic regression with equal weighting by collection and class. Select regularization by mean standardized partial ROC AUC up to 5% false positives on the two validation sources. Freeze that model before choosing a cutoff on separate calibration negatives. The target of at most 0.75% applies only to that calibration sample. Distribution shifts can push actual rates higher.
6. Score with the same CPU implementation used by the API. The training command checks the exported parameters against scikit-learn predictions. The shipped weights contain the classifier and the expected encoder digest. The runtime loads the encoder from disk and verifies it before use.

From 9,190 development inputs, 1,190 were ineligible and 225 failed deduplication. Training used 4,961 originals plus 1,297 JPEG variants. Validation used 1,186 originals and selected regularization alpha 100. The 1,628 calibration images included 801 negatives, of which six crossed the selected threshold of 0.975088. Across all four original test groups, 675 of 9,803 inputs were ineligible and 454 were excluded by the fingerprint filter.

## Reproduction

With Python 3.12 in an activated environment at the repository root, allow about 10 GiB for data and working space plus dependencies. Use a fresh cache for each encoder, data or preprocessing change. These commands overwrite local v2 parameters and results. Training requires no GPU. Numerical libraries can cause small differences.

```sh
python -m pip install -r requirements-train.txt
python services/api/tracengine/vision.py
python ml/download.py v2 corpora
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ml/v2_features.py corpora artifacts/v2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ml/train_v2.py artifacts/v2
```

In PowerShell set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"` before running the last two Python commands without their shell prefixes. For normal use, follow the [app setup](../README.md). No raw training samples, feature caches or third-party encoder binaries are in Git.

## CPU timing and verification

Run `OPENBLAS_NUM_THREADS=1 python ml/check_v2.py corpora` after setup and extraction. The smoke check submits six eligible images through the local API, including worker startup, provenance checks and copy-move analysis. All six scores matched the offline scorer within 0.00001 and yielded the same review flags. The median request took 0.699 seconds on the development CPU. This small serial check excludes network upload time and does not predict production throughput. A second fit from the same feature cache produced byte-identical weights and benchmark JSON.

## Credits and limitations

- [ViT-Tiny AugReg, timm](https://huggingface.co/timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k), pretrained on ImageNet-21k and fine-tuned on ImageNet-1k. The encoder parameters remain frozen. The [installer](../services/api/tracengine/vision.py) pins the Apache-2.0 checkpoint by revision and digest.
- [julienlucas, 2026](https://huggingface.co/datasets/julienlucas/midjourney-dalle-sd-nanobananapro-dataset) and [Parvesh Rawal, AI-vs-Real Dataset, 2025](https://huggingface.co/datasets/Parveshiiii/AI-vs-Real). The development and known-source evaluation inputs are listed in [corpus.json](../ml/corpus.json).
- [marco-willi, Synthbuster Plus](https://huggingface.co/datasets/marco-willi/synthbuster-plus), all nine test shards, and [BitMind, MS-COCO-unique](https://huggingface.co/datasets/bitmind/MS-COCO-unique), first test shard. Evaluation only. See [challenge.json](../ml/challenge.json).

Labels are inherited. Creator, prompt and camera independence and overlap with encoder pretraining cannot be established. Subject matter and file processing may explain part of the measured separation. These tests do not establish reliability for screenshots, illustrations, composites, conventional edits, local inpainting or unseen generators. Review underlying dataset and model rights before commercial use.
