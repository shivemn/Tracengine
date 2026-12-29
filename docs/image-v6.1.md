# Image Detector v6.1

**Do not promote this candidate.** On identical retained originals, v6.1 flagged 211 fewer real images but also detected 496 fewer AI images than v6. Both models failed the per-group release criteria. The default stays on v2. The v6.1 preview is disabled unless explicitly enabled for noncommercial research.

- V6.1 detected **3,772 of 6,561 AI images (57.49%)**. Its 95% Wilson interval is 56.29–58.68%. The target is at least 70%.
- It flagged **62 of 7,272 real images (0.85%)**. The 95% Wilson interval is 0.67–1.09%, so even the pooled estimate cannot establish a rate below 1%. The rate among scored real inputs was 62 of 7,253 (0.85%).
- WildFake accounts for **44 of the 62 false flags**. Its 16.99% false-positive rate makes this model unsuitable for automatic judgments. The same 259 real examples also exposed a serious issue in v6, which flagged 248. Neither detector should be used to accuse a creator.
- The largest gain came on the GenImage SD 1.5 holdout, from 239 to 641 detections out of 654. On Synthbuster Plus, recall improved from 33.67% to 57.79% for SD 1.3 and from 35.68% to 59.80% for SD 1.4. Firefly remained at 5 of 200 detections, up from 3. These improvements did not transfer reliably to other sources.
- V6.1 missed the target on Julienlucas, Rawal, Synthbuster Plus, WildFake and COCO-based FLUX. An additional FLUX collection could not be scored. A positive-only or control-only group can test only one side of the target.

Of 16,305 original inputs, 14,508 passed the image filter and 13,833 remained after deduplication. V6.1 abstained on 249 retained images. The resulting 98.20% decision coverage applies to retained inputs. In particular, **all 600 sampled FLUX white paper images were rejected** because the largest quantized color bin occupied over 32% of the normalized crop. The release check counts this group as a failure. After observing the eligibility issue, we added a different COCO-based FLUX shard as a supplemental check before scoring. No model parameters, eligibility rules or thresholds were changed.

## Original images

| Group | AI / real | V6 recall | V6.1 recall | V6 FPR | V6.1 FPR | V6.1 false flags | V6.1 abstentions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Julienlucas | 795 / 406 | 52.83% | 39.62% | 1.72% | 0.49% | 2 | 31 |
| Rawal | 807 / 1,585 | 85.63% | 68.28% | 0.19% | 0.57% | 9 | 41 |
| Synthbuster Plus | 2,508 / 187 | 47.29% | 49.08% | 0.00% | 0.00% | 0 | 81 |
| COCO | 0 / 2,214 | — | — | 0.23% | 0.09% | 2 | 0 |
| WildFake | 930 / 259 | 98.71% | 49.25% | 95.75% | 16.99% | 44 | 62 |
| GenImage SD 1.5 | 654 / 636 | 36.54% | 98.01% | 0.63% | 0.16% | 1 | 4 |
| Nano Banana / Open Images | 299 / 1,465 | 82.27% | 78.60% | 0.27% | 0.27% | 4 | 5 |
| FLUX white paper | 0 / 0 eligible | — | — | — | — | — | — |
| FLUX from COCO | 568 / 0 | 100.00% | 60.04% | — | — | — | 25 |
| Dresden | 0 / 335 | — | — | 0.00% | 0.00% | 0 | 0 |
| FiveK expert E | 0 / 150 | — | — | 1.33% | 0.00% | 0 | 0 |
| SIDD-CC phones | 0 / 35 | — | — | 0.00% | 0.00% | 0 | 0 |
| Earlier four | 4,110 / 4,392 | 55.89% | 51.02% | 0.34% | 0.30% | 13 | 153 |
| Additional groups | 2,451 / 2,880 | 80.42% | 68.34% | 8.96% | 1.70% | 49 | 96 |
| All originals | 6,561 / 7,272 | 65.05% | 57.49% | 3.75% | 0.85% | 62 | 249 |

A dash means a group lacks that class. FPR is the share of retained real images flagged for review. Recall counts an abstention as a missed detection. The gate requires at least 70% recall, strictly below 1% false positives among scored controls, and at least 90% coverage in each applicable group. Input eligibility and duplicate filtering happen before this calculation. Summaries are descriptive and cannot override a failed group.

## Sharing and screenshot tests

| Transformation | AI / real | V6 original → transformed recall | V6.1 original → transformed recall | V6 transformed FPR | V6.1 transformed FPR |
|---|---:|---:|---:|---:|---:|
| Double JPEG | 1,251 / 1,478 | 64.59% → 37.25% | 58.91% → 23.74% | 2.23% | 0.68% |
| Chromium capture | 200 / 93 | 65.50% → 28.00% | 59.50% → 14.50% | 0.00% | 0.00% |

Each row compares the same originals before and after processing. A seeded subset underwent a JPEG pass at quality 85 capped at 800 pixels followed by quality 72 capped at 480. Screenshots used an offline 480 × 520 Chromium layout with a cropped image, header and footer. These are simulations of sharing. Actual social platforms and devices may process images differently. The first four source prefixes yielded only AI examples. We added the first 100 eligible COCO originals for screenshot controls, of which 93 remained after filtering and deduplication. Neither version flagged any of those controls. The 95% upper bound is 3.97%.

## What changed

The 88 MB DINOv2-S encoder runs once per image. V6.1 sends its 5,136 whole-image and multiscale features to the frozen [v6](image-v6.md) classifier and a new 32-unit contrastive classifier. The added file is about 296 KiB. The API runs locally on CPU without PyTorch or a second encoder. It checks the encoder identifier, the exact v6 model digest, the new tensors and their shapes before scoring.

1. Rebuild the v6 fingerprint index and check retained counts per shard against the published fit. Keep all 10,982 development originals out of evaluation. Reused development examples keep their original split. Filter additions and then tests against previously retained 256-bit luminance fingerprints at Hamming distance six or less. This reduces leakage but cannot exclude all crops, subject overlap or exposure during encoder pretraining.
2. Supplement a subset of v6 development data with Tiny-GenImage, Flickr30k Stable Diffusion outputs and Open Images. Training used 4,262 originals, including 129 labeled SD 1.5 and 472 Flickr30k Stable Diffusion generations. No separately labeled Firefly training set was available. Keep Firefly as a diagnostic inside Synthbuster Plus.
3. Pair 4,236 training originals with uploads using variable crops, social feed layouts, resizing and one to three JPEG passes. Add 128 eligible local Chromium screenshots from training keys. For each triplet, compare the original with its own upload and an opposite-label original. Choose the latter by cosine similarity of the frozen image embedding with a penalty for differences in log height and width. This approximates subject and resolution matching. It does not guarantee identical subjects or editing history.
4. Upweight 237 difficult real training images selected using three out-of-fold fits. Optimize weighted binary cross-entropy plus a triplet loss on normalized embeddings. Keep views of each image together. Evaluate the signed eight-bit input weights on 1,072 validation originals and their eligible uploads. Select epoch seven. Validation assigned 90% to the contrastive classifier and 10% to v6 after scaling. A separate linear classifier received zero weight.
5. Set the threshold once on 750 calibration controls using the highest logit across each control's views. A 0.8% error budget allows six controls. Four were flagged in at least one view, including two originals. Keep the v6 abstention margin of 0.08 in logit space. A review score cannot tell how much of an image was generated or give a calibrated probability of AI use.

## Evidence and scope

- The [fit record](../ml/v61_fit.json) contains the learned shares, hard negatives, development counts and feature digest. The [benchmark](../ml/image_v61_benchmark.json) contains counts, exclusions, Wilson intervals, conditional rates, matched transforms and per-source results. Both detectors use their own frozen thresholds on identical retained inputs. Pooled comparisons with other releases can change just from the selection of examples.
- The original four collections were used for earlier benchmarks. WildFake's cross-generator validation shard is a separate collection. Tiny-GenImage and the SD 1.5 test both draw from the GenImage family. Nano Banana, FLUX and Open Images include different files from previously encountered families. Some source collections contain only one class. Nano Banana and Open Images form a paired benchmark of different sources, so the score may partly reflect dataset artifacts.
- Dresden uses 11 additional shards. FiveK uses four expert E validation shards. Its subjects come from a different split than the v6 training edits. SIDD-CC uses one noisy sRGB frame per available scene and device pair across five phone families. The phone collection was used in earlier evaluations, outside model fitting. A zero count on a small control set cannot establish a population false-positive rate under 1%.
- The [additional sources](../ml/v61_sources.json), [phone frames](../ml/v61_phones.json) and v6 manifests pin revisions and SHA-256 values. [Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) lists CC BY-NC-SA 4.0. [WildFake evaluation data](https://huggingface.co/datasets/techjam-aigc/wildfake-eval-subset) specifies research and noncommercial use. Treat this experiment as noncommercial. Before commercial use, review all source terms and retrain on cleared data. This experiment adds no source images to the repository.

## Runtime check

Thirteen real input files went through the HTTP endpoint and the standalone evaluator. Twelve received scores and one produced an abstention. All review and abstention decisions matched. The largest absolute score difference was 0.00000846. Median HTTP time was 1.379 seconds while other CPU jobs were running. This sample is too small to estimate sustained throughput.

## Next experiment

Start with a separate, rights-cleared set of real web photos and generated counterparts. Match dimensions, compression, subject matter and encoding before training, and test whether the predictions change when only the export pipeline changes. Include a dedicated Firefly training collection if available. Reserve new generator and camera collections for a single final test. Keep the current WildFake and Synthbuster results as regression checks. Report eligibility failures as well as recall and false flags for each source.

## Reproduce the comparison

Use a clean checkout with Python 3.12, Node 24 and enough storage for the corpus. Run from the repository root in Bash. Keep the checked-in v6 model and fit record unchanged. For Windows, use WSL or expand the brace patterns into individual shard names. Review terms before downloading. No private uploads, paid services, GPU or cloud inference are used.

```bash
python -m pip install -r requirements-dev.txt -r requirements-train.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
(cd apps/web && npm ci && npx playwright install chromium)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
python services/api/tracengine/dino.py
python ml/download.py v61 corpora
python ml/v61_index.py corpora artifacts/v61
python ml/v61_extract.py corpora artifacts/v61 --shards j2 j4 j6 j8 j10 0 1 tiny0 tiny1 sd oi train_screen
OMP_NUM_THREADS=2 python ml/train_v61.py artifacts/v61
OMP_NUM_THREADS=2 python ml/v61_extract.py corpora artifacts/v61 --workers 2 --shards j0 j1 2 s{0..8} coco
python ml/v61_extract.py corpora artifacts/v61 --shards test_screen control_screen wild sd15 nano oie flux flux_coco d{22..32} edit{0..3} phones
python ml/evaluate_v61.py artifacts/v61
python ml/check_v6.py corpora --version v6.1
```

The reference run used Chromium 158.0.8127.0. Use a fresh cache for each run. V6 and v6.1 development views differ, so never point these commands at an existing v6 feature directory. Training replaces the local v6.1 weights and fit record. Evaluation checks their digest and the exact development features before writing the benchmark. Chromium, fonts, numerical kernels and CPU thread counts may affect features or fit. Use `CHROMIUM_PATH` for a local compatible browser. The browser only renders local pixels.

For a local preview set `$env:TRACENGINE_V61="1"` in PowerShell and run `docker compose up --build`. Choose **Include experimental AI analysis** and **v6.1**. Remove the variable and rebuild to disable. The [API](engineering.md#image-detector-v61-research-preview) returns an abstention with no flag or score near the cutoff. An unavailable model returns an explanation. A low score leaves origin unresolved.
