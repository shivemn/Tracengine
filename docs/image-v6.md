# Image Detector v6

> **New evidence from the [v6.1 comparison](image-v6.1.md).** The same v6 model falsely flagged 248 of 259 real WildFake images. The original benchmark below did not include that collection. Avoid automated decisions based on the detector.

**Keep v6 opt-in.** Two of ten groups missed the release target. Detection improved on the matched compression sample, but the model still missed three quarters of AI images on that test. V2 remains the default.

## Results

On 12,598 eligible held-out originals, v6 detected **3,757 of 5,612 AI images (66.95%)** and incorrectly flagged **19 of 6,986 photo controls (0.27%)**. Approximate 95% Wilson intervals were 65.70–68.17% for detection and 0.17–0.42% for false positives. Coverage was 98.80%. Of 151 abstentions, 148 were AI images and three were controls. The table counts those 148 abstentions as missed detections. Rates among scored images alone were 68.76% and 0.27%.

The target applies separately to each group with at least 70% detection where positives exist, below 1% false positives where controls exist, below 1% among scored controls and at least 90% coverage. Photo-only groups check false alarms and coverage. Generator-only groups check detection and coverage. The julienlucas group missed both detection and false-positive requirements. Synthbuster Plus missed detection. Within Synthbuster, detection ranged from 1.50% on Firefly to 89.50% on DALL·E 3.

A dash indicates an absent class. The last three rows aggregate overlapping groups and are excluded from the release decision.

| Group | AI / photos | Detection | False positives | Abstained |
| --- | ---: | ---: | ---: | ---: |
| julienlucas | 795 / 406 | 52.83% | 1.72% | 35 |
| AI-vs-Real | 807 / 1,585 | 85.63% | 0.19% | 24 |
| Synthbuster Plus | 2,508 / 187 | 47.29% | 0.00% | 82 |
| COCO photos | 0 / 2,215 | — | 0.23% | 1 |
| Nano Banana / Open Images | 299 / 1,477 | 87.96% | 0.20% | 6 |
| RealVisXL | 566 / 0 | 98.94% | — | 3 |
| FiveK expert D edits | 0 / 72 | — | 0.00% | 0 |
| SIDD phones | 0 / 27 | — | 0.00% | 0 |
| Dresden cameras | 0 / 128 | — | 0.00% | 0 |
| Mobius / AFHQ | 637 / 889 | 100.00% | 0.11% | 0 |
| Original four | 4,110 / 4,393 | 55.89% | 0.34% | 142 |
| Supplemental groups | 1,502 / 2,593 | 97.20% | 0.15% | 9 |
| All originals | 5,612 / 6,986 | 66.95% | 0.27% | 151 |

### Paired compression test

A deterministic fingerprint sample of roughly one fifth of originals went through JPEG quality 85 at up to 800 pixels, then quality 72 at up to 480 pixels. Both models processed the same surviving pairs from the three earlier two-class groups. Originals and transformed copies are counted separately. The full report also includes the other stress groups.

| Group | AI / photos | V5 detection before → after | V6 detection before → after | V5 false positives after | V6 false positives after |
| --- | ---: | ---: | ---: | ---: | ---: |
| julienlucas | 154 / 90 | 32.47% → 7.14% | 48.05% → 17.53% | 0.00% | 0.00% |
| AI-vs-Real | 165 / 308 | 67.27% → 40.00% | 84.85% → 52.12% | 0.00% | 0.00% |
| Synthbuster Plus | 446 / 43 | 30.72% → 6.28% | 49.55% → 16.59% | 0.00% | 0.00% |
| Combined | 765 / 441 | 38.95% → 13.73% | 56.86% → 24.44% | 0.00% | 0.00% |

On the same 765 AI images, v6 found 187 after recompression versus 105 for v5. Neither flagged any of the 441 recompressed controls. Absolute detection improved by 10.72 percentage points. The drop from original to compressed recall was also larger for v6. Compression remains a substantial limitation. The full v5 and v6 benchmark pools differ, so their pooled results do not isolate the model change.

### Interpretation

- High Mobius and RealVisXL results may reflect collection-specific artifacts. Do not extrapolate to other generators. The two weakest original groups contain 3,303 of the 5,612 AI images.
- Zero errors among 27 phone photos, 72 professional edits or 128 Dresden controls cannot establish a population error rate below 1%. These are small control checks.
- In the next experiment prioritize generators that transferred poorly, including Firefly and older diffusion models. Collect independently sourced positives and conventional edits matched for subject matter, resolution and processing. Use new test collections before changing the threshold. Avoid reusing these benchmarks as tuning sets.

## Training and runtime checks

The fit used 7,102 training originals, 7,050 paired JPEG copies and 1,464 other transformed copies. Cross-validation identified 373 hard controls for upweighting, including 10 Dresden images and two FiveK edits. Selection used 1,710 validation originals. The blend assigned 40% to the full network, 40% to the local network and 20% to the linear model after rescaling.

At the frozen cutoff of 0.727343, v6 detected 877 of 1,061 calibration positives and flagged 5 of 1,109 original controls. Six distinct controls triggered review on at least one view. These calibration results do not estimate independent performance.

The fitted file is about 408 KB. In 13 local API spot checks the median scan took 0.730 seconds. Decisions matched offline evaluation and the maximum absolute score difference was 0.0000158. This small sample does not measure sustained throughput. See the [fit record](../ml/v6_fit.json) and [benchmark results](../ml/image_v6_benchmark.json) for split sizes, per-source counts, confidence intervals and stress results.

## Try locally

From the repository root in PowerShell, enable the v6 preview before rebuilding.

```powershell
$env:TRACENGINE_V6="1"
docker compose up --build
```

Open [localhost:8000](http://localhost:8000), upload a photo, select **Include experimental AI analysis**, then choose **v6**. To disable this preview, remove the variable and rebuild. The default selection stays on v2. The [API](engineering.md#image-detector-v6-preview) separates scored, abstained and unavailable results.

## How v6 works

1. Normalize orientation and limit the long edge to 1,800 pixels. The existing eligibility rules exclude very flat images, extreme aspect ratios and images below 192 pixels on either side. The detector sees decoded pixels. It does not use file paths, camera identifiers or embedded generator labels.
2. Use a frozen DINOv2-S transformer on a 98 × 98 whole-image view. Collect the final class token and means and standard deviations of patch tokens at three depths. Bypass the v3 learned adapter and classifier. Add the existing 816 spectral statistics at 128, 256 and 384 pixels.
3. Examine a center tile of up to 256 × 256 pixels, four 128 × 128 off-center tiles and a center tile from a half-resolution image. Preserve alignment to the eight-pixel grid within each scale. The four off-center tiles are stacked for one set of measurements. These local features capture differences between neighboring pixels, periodic noise patterns and spectral peaks in brightness and color. This adds 1,632 measurements. These tiles support a whole-image decision and do not localize edits.
4. Fit a linear model and two neural networks, one on all 5,136 features and one on the 2,448 spectral and local features. The networks use 32 hidden units and quantize their input weights to signed eight-bit values. Compare the quantized versions during training. No GPU or hosted service is required. A v6-only installation uses the same pinned 88 MB encoder as v3 and v4.
5. Give the two classes equal aggregate training weight before mining. Scale source weights within a class by the square root of its original count. Divide an original's weight among its views. Use three training folds to score each control with a pilot classifier trained without that control or its copies. For each source, rank real images by the highest score among their views. Multiply weights for the top tenth, rounded down with at least one per source, by 2.5 and restore the overall control weight.
6. Choose epochs and ensemble weights on validation only. The objective combines standardized partial ROC AUC up to 2% false positives on originals (65%) and JPEG views (35%). Each score averages a pooled estimate and an equally weighted average over sources with at least 15 positives. Normalize branch logits on validation before blending.
7. Set one cutoff on separate calibration controls. Use the highest score over all available views of each control, allowing at most 0.8% of distinct controls to trigger review. Withhold the score within 0.08 logit of the cutoff. The score is an uncalibrated ranking signal. It cannot determine what proportion of an image was AI-generated.

## Data and splitting

[Source manifest](../ml/v6_sources.json), [base corpus](../ml/corpus.json), [challenge sets](../ml/challenge.json) and [additional base shard](../ml/genimage.json) identify the exact public inputs. No private scans were used. Review upstream checkpoint and dataset terms before commercial reuse.

- Development uses 580 seeded rows from each julienlucas shard 2–10 and 1,500, 1,500 and 1,000 rows from AI-vs-Real shards 0, 1 and 3. It adds separate FLUX.1-dev and SDXL samples, Open Images training photos, six Dresden camera shards and expert E retouches from a FiveK training shard.
- Each eligible development original gets a JPEG variant at quality 65, 75, 85 or 92. Modes include a long-edge cap of 720 or 1,800 pixels, or two passes at up to 960 and 512 pixels. A hash-selected fifth also gets a compressed crop, downsample or simulated feed. Variants failing image eligibility checks are dropped.
- Keep the first original within six bits of a 256-bit luminance fingerprint, processing development before tests. Split development originals by fingerprint hash, approximately 65% training, 15% validation and 20% calibration. All copies inherit the same assignment. The fit reads only development caches. Evaluation verifies the fitted model and development digests before computing results.
- Earlier tests cover julienlucas shards 0–1, AI-vs-Real shard 2, Synthbuster Plus and COCO. Their distributions were familiar from earlier experiments. Development-first duplicate filtering can change counts relative to prior releases. Use the paired comparison for direct v5 comparisons.
- New tests use a different Nano Banana shard, an Open Images test shard, a RealVisXL shard, expert D FiveK edits from a separate split and the AFHQ animal collection alongside Mobius generations. Nano Banana and RealVisXL use new examples from previously evaluated generator families. The AFHQ photo and Mobius groups are separate samples without asserted one-to-one pairing. Four additional Dresden shards test transfers within that camera collection. The [SIDD-CC phone sample](../ml/v5_devices.json) repeats the earlier v5 control set and contains related scenes. The supplemental total includes the phone controls.
- Fingerprints can miss recrops or merge similar scenes. Public dataset labels may contain errors, and the upstream encoder's training overlap is unknown. The offline camera loader accepts up to 50 megapixels before normalization. An original file can exceed upload limits even if its normalized pixels were eligible. Wilson intervals assume independent observations and cannot measure collection bias.

## Reproduce the run

Use Python 3.12, the pinned development and training dependencies and enough working space for the public shards, feature caches and Python packages. The v5 replay needs SigLIP. V6 inference itself only needs DINOv2-S. In a clean checkout, run the following from the repository root.

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python services/api/tracengine/dino.py
python services/api/tracengine/model.py download
python ml/download.py v6 corpora
python ml/v6_extract.py corpora artifacts/v6
python ml/v6_reference.py corpora artifacts/v6
python ml/train_v6.py artifacts/v6
python ml/evaluate_v6.py artifacts/v6
python ml/check_v6.py corpora
```

Training overwrites the local v6 head and fit record. Evaluation writes the benchmark JSON. Use a fresh cache after changing sources, preprocessing or encoder weights. The cache stores half-precision features. CPU implementation, numerical libraries and threading can cause small differences. The development digest intentionally rejects a mismatched cache.
