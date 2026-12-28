# Image Detector v4

This opt-in CPU model scores an eligible photo for manual review. A low score leaves its origin uncertain. The output cannot establish authorship, authenticate evidence or measure the percentage of creative work done by AI.

## Results

**V4 missed the promotion target.** Each two-class group had to reach at least 70% recall at a false positive rate below 1%. Photo-only groups needed a false positive rate below 1%. V4 passed both criteria on AI-vs-Real and Wukong/COCO, and passed the photo-only checks on COCO and Flickr30k. It failed on julienlucas, Synthbuster Plus and Nano Banana/Open Images. V2 remains the default.

All models use the same eligible originals in this comparison. Recall means the fraction of AI-labeled images flagged for review. False positive rate means the fraction of photo controls flagged in error.

| Group | AI / photos | Recall v3 → v4 | False positives v3 → v4 |
| --- | ---: | ---: | ---: |
| julienlucas | 870 / 408 | 29.08% → 42.64% | 0.98% → 1.23% |
| AI-vs-Real | 808 / 1,585 | 71.78% → 76.61% | 0.06% → 0.00% |
| Synthbuster Plus | 2,513 / 188 | 13.09% → 37.49% | 1.06% → 5.85% |
| COCO first shard | 0 / 2,302 | — | 0.26% → 0.26% |
| Original four combined | 4,191 / 4,483 | 27.73% → 46.10% | 0.29% → 0.49% |
| Wukong / COCO second shard | 675 / 2,099 | 77.33% → 96.15% | 0.29% → 0.24% |
| Nano Banana / Open Images | 304 / 1,460 | 70.07% → 82.57% | 5.48% → 4.59% |
| Flickr30k | 0 / 6,157 | — | 0.29% → 0.08% |
| All originals | 5,170 / 14,199 | 36.69% → 54.78% | 0.82% → 0.70% |

Across 19,369 originals, v4 found 2,832 of 5,170 AI images and flagged 99 of 14,199 photo controls. V3 found 1,897 and flagged 117. V4's pooled 95% Wilson intervals are 53.42–56.13% for recall and 0.57–0.85% for false positives. These intervals assume independent examples. They cannot account for collection bias. V4's overall accuracy was 87.42% on this photo-heavy mix, with 77.04% balanced accuracy. V3's comparison rates here differ from its original report because the mix and overlap checks changed.

On Synthbuster Plus, detection varied from 88% for DALL·E 3 to 1.5% for Firefly. V4 raised false alarms from 2 to 11 among 188 real controls there. The new Open Images controls accounted for 67 false alarms alone. This variation makes pooled accuracy unreliable as a forecast for uploads.

### Transformations

| Matched subset | AI / photos | V4 recall before → after | V4 false positives before → after |
| --- | ---: | ---: | ---: |
| Synthbuster, double JPEG | 447 / 43 | 38.48% → 8.95% | 6.98% → 0.00% |
| Wukong / COCO, double JPEG | 144 / 395 | 95.83% → 27.08% | 0.25% → 0.51% |
| Nano Banana / Open Images, double JPEG | 52 / 302 | 76.92% → 17.31% | 2.65% → 0.33% |
| Nano Banana / Open Images, Chromium | 150 / 146 | 79.33% → 60.00% | 6.16% → 3.42% |

The browser rendered 300 screenshots. Of those, 298 remained eligible and 296 matched retained originals. Compression remains a major failure mode despite training with JPEG variants.

### Training and runtime

Of 34,188 candidate originals, 31,260 passed image checks and 30,315 remained after duplicate screening. Development used 7,031 training originals plus 2,352 transformed copies, 1,659 validation originals and 2,256 calibration originals. Validation selected 45% frozen transformer logit, 41.25% combined residual network and 13.75% boosted trees. The native-only candidate received zero weight. At the selected threshold of 0.823679, 4 of 830 calibration photos were flagged across their available views. The cutoff was fixed before evaluating test data.

The bundled v4 file adds about 122 KB to the existing v3 assets. Across 12 local API requests the median response time was 0.883 seconds. Each decision agreed with the offline implementation, and the maximum absolute score difference was about 0.00000062. This small spot check does not estimate server capacity.

## How to try it

Run the following in PowerShell from the project directory. The first build downloads a pinned DINOv2-S encoder of about 88 MB. V3 and v4 share that file. To use v4 alone omit the v3 setting.

```powershell
$env:TRACENGINE_V4="1"
$env:TRACENGINE_V3="1"
docker compose up --build
```

Open [localhost:8000](http://localhost:8000), add a photo and select **Include experimental AI analysis**. Choose **v4** under **Image detector**. The standard build keeps both previews off. For native setup or API usage see [engineering notes](engineering.md#image-detector-v4-preview). Scans require no remote inference, GPU, PyTorch or paid API.

## What changed

- Reuse the [v3 transformer](image-v3.md) for a frozen image score. Extract 546 extra statistics on the native pixel grid of a central crop up to 320 pixels across after the scanner's standard image normalization. These include color-channel correlations, high-frequency detail, phase variation and co-occurrences of nearby residuals. Combine with 816 spectral features measured at three scales.
- Train two small neural networks, one using only the new features and one using all 1,362 statistics. Each has 32 hidden units. Evaluate quantized 8-bit input weights during model selection. Fit a separate candidate of 120 shallow boosted trees on the same statistics and check its exported score against scikit-learn. Search a fixed grid of blends with v3 on validation data only. New residual models never train on v3 predictions.
- Give the two classes equal aggregate weight. Within a class, a source's contribution scales with the square root of its number of original images. Split an original's weight across all of its views. For roughly one third of development images include one JPEG copy, limiting the long edge to 1,800, 640 or 480 pixels with quality 85, 75 or 65 respectively. Calibration takes the highest score for each control across its available views. Choose a cutoff giving at most 0.5% empirical false alarms on those controls.
- Rank candidates by the average of pooled and source-averaged standardized partial ROC AUC up to 2% false positives. The source average uses groups with at least 15 validation AI examples against pooled controls. The comparison uses the shipped v3 cutoff and one fixed v4 cutoff for every collection.

## Data and independence

All images came from public research datasets. No user scans were used. [Source manifest](../ml/v4_sources.json), [original collections](../ml/corpus.json), [challenge collections](../ml/challenge.json) and [legacy supplemental shards](../ml/genimage.json) record URLs, revisions and SHA-256 checksums. The downloader selects just the files needed by v4.

- Development uses seeded samples from julienlucas shards 2–10 (520 rows per shard) and AI-vs-Real shards 0, 1 and 3 (1,550, 1,550 and 1,200 rows). New inputs include 1,200 samples each from the first BitMind [FLUX.1-dev](https://huggingface.co/datasets/bitmind/MS-COCO-unique___FLUX.1-dev) and [Stable Diffusion XL](https://huggingface.co/datasets/bitmind/MS-COCO-unique___stable-diffusion-xl-base-1.0) shards, 160 [GPT Image](https://huggingface.co/datasets/a3xrfgb/gpt-image-mega-4k) examples from a3xrfgb, and the first [DIV2K HR](https://huggingface.co/datasets/bdanko/DIV2K_train_HR) photo shard.
- Both generated sides of [Rapidata Imagen 4 preference](https://huggingface.co/datasets/Rapidata/Imagen4_t2i_human_preference) shards 0, 10, 20, 30 and 40 contribute examples using the supplied model names. Repeated bytes within each shard are removed before counting inputs. Images sharing the same normalized prompt receive the same split. Few distinct prompts limit conclusions about this source.
- New evaluation uses the first [Nano Banana](https://huggingface.co/datasets/bitmind/nano-banana) shard, the first test shard from [Open Images V7](https://huggingface.co/datasets/bitmind/open-images-v7-subset-splits), and two additional [Flickr30k](https://huggingface.co/datasets/AnyModal/flickr30k) photo shards. All three collections were excluded from v4 fitting, validation and calibration. The Nano Banana and Open Images pair differs in content and processing, so it can reward source-specific shortcuts.
- Retain the v3 original four tests, the Wukong sample and COCO second shard as regression checks. Earlier releases examined those sources. The julienlucas and Rawal groups use different images from known collections. Synthbuster Plus contains multiple generators, including models represented in development. Treat photo labels as assumptions.
- Use v3 eligibility checks. Prioritize test images when discarding fingerprints within six bits of a retained 256-bit luminance fingerprint. For all additions beyond the original four tests, screen against the full legacy julienlucas and Rawal development shards. This may exclude more images than the v3 benchmark. Assign remaining development examples by hash into nominal 65% training, 15% validation and 20% calibration, using the original v3 hash rule except for prompt grouping. Derivatives inherit their original's assignment. Near-duplicate checks can miss related crops. Pretraining data and unlabeled upstream generator overlap remain uncertain.
- For approximately one in five images from Synthbuster Plus, Wukong/COCO and Nano Banana/Open Images, simulate forwarding with two JPEG passes, up to 800 pixels at quality 85 then 480 pixels at quality 72. Capture a separate offline Chromium feed preview of the first 150 eligible Nano Banana images and 150 eligible Open Images photos. Compare only matched, still-eligible pairs. The simulated transformations do not measure a live social platform. Never add these correlated variants to the original test totals.

## Reproduce

Start in a clean checkout with Python 3.12, Node 24 and an activated virtual environment. Allow at least 20 GB free. The pinned inputs alone total about 15 GB. Use a fresh cache after changes to model weights, sampling, preprocessing or datasets. Training overwrites the checked-in v4 head and training record. CPU libraries and browser versions can cause small differences.

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python services/api/tracengine/dino.py
npm --prefix apps/web ci
(cd apps/web && npx playwright install chromium)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
python ml/download.py v4 corpora
python ml/v4_index.py corpora artifacts/v4
python ml/v4_extract.py corpora artifacts/v4
python ml/screens_v4.py corpora artifacts/v4
python ml/train_v4.py artifacts/v4
python ml/evaluate_v4.py artifacts/v4
python ml/check_v3.py corpora --version v4
```

The screenshot run used Chromium 158.0.8127.0. Set `CHROMIUM_PATH` for a local executable. See the [training record](../ml/v4_fit.json) and [benchmark JSON](../ml/image_v4_benchmark.json) for sample counts, thresholds, per-generator results and intervals. No training images are shipped. Review all upstream data and checkpoint terms before commercial deployment.
