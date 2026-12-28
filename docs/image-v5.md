# Image Detector v5

**Research preview only.** V5 reduced false alarms and missed more AI images than v4. The scanner keeps v2 selected by default. Neither a score nor an abstention verifies authorship.

## Results

V5 flagged **3,067 of 6,045 AI images (50.74%)** and **31 of 10,734 photo controls (0.29%)**. Matched v4 counts were 3,637 and 100. That is 69 fewer false alarms at the cost of 570 fewer detections. Pooled 95% Wilson intervals for v5 were 49.48–52.00% for detection and 0.20–0.41% for false positives.

The target was at least 70% detection of eligible AI images and under 1% false positives in each applicable group. We also required at least 90% coverage per group and under 1% false positives among scored controls. Six of 15 groups failed. Recall fell short on julienlucas, AI-vs-Real, Synthbuster Plus and both Nano Banana samples. False positives exceeded 1% on Synthbuster Plus, Open Images and professional edits. The new groups pooled above the target, but RealVisXL accounted for 575 of the 875 new AI images. That aggregate hides the weaker Nano Banana result.

V5 withheld 419 scores, including 376 AI images and 43 real controls. Coverage was 97.50%. The table counts abstentions in the denominators, so withholding a score on an AI image counts as a miss. Among scored images alone, recall was 54.10% and the false positive rate was 0.29%. A dash indicates a class absent from the group.

| Group | AI / photos | Recall v4 → v5 | False positives v4 → v5 | V5 abstentions |
| --- | ---: | ---: | ---: | ---: |
| julienlucas | 870 / 408 | 42.64% → 31.84% | 1.23% → 0.25% | 51 |
| AI-vs-Real | 808 / 1,585 | 76.61% → 68.07% | 0.00% → 0.06% | 55 |
| Synthbuster Plus | 2,513 / 188 | 37.49% → 30.16% | 5.85% → 2.66% | 171 |
| COCO | 0 / 2,302 | — | 0.26% → 0.04% | 7 |
| Wukong / COCO | 675 / 2,099 | 96.15% → 74.07% | 0.24% → 0.05% | 65 |
| Nano Banana / Open Images | 304 / 1,460 | 82.57% → 68.75% | 4.59% → 1.23% | 38 |
| Flickr30k sample | 0 / 2,096 | — | 0.14% → 0.05% | 1 |
| Nano Banana, new shard | 300 / 0 | 76.67% → 69.00% | — | 26 |
| RealVisXL | 575 / 0 | 100.00% → 98.43% | — | 3 |
| DPED camera | 0 / 97 | — | 0.00% → 0.00% | 0 |
| DPED Kvadra | 0 / 74 | — | 0.00% → 0.00% | 0 |
| FiveK professional edits | 0 / 37 | — | 5.41% → 5.41% | 0 |
| SIDD phones | 0 / 27 | — | 0.00% → 0.00% | 0 |
| Dresden DSLRs | 0 / 32 | — | 0.00% → 0.00% | 0 |
| Other Dresden cameras | 0 / 329 | — | 0.30% → 0.30% | 2 |
| Earlier groups combined | 5,170 / 10,138 | 54.78% → 44.37% | 0.96% → 0.28% | 388 |
| New groups combined | 875 / 596 | 92.00% → 88.34% | 0.50% → 0.50% | 31 |
| All originals | 6,045 / 10,734 | 60.17% → 50.74% | 0.93% → 0.29% | 419 |

### Changes after sharing

Each row compares both versions on the same transformed images. Original counts exclude these copies. The benchmark uses paired originals to separate the effect of sharing from sample selection. Double JPEG limits the long edge to 800 pixels at quality 85, then 480 pixels at quality 72. Crop removes one eighth from each edge and restores the original size. Resize targets 80% with a 540-pixel long-edge cap and 192-pixel minimum dimensions. Chromium 158.0.8127.0 rendered a local photo page at 480 × 520. It used different dimensions and rendering from the training mockup.

| Group | AI / photos | Recall v4 → v5 | False positives v4 → v5 | V5 abstentions |
| --- | ---: | ---: | ---: | ---: |
| Synthbuster Plus, double JPEG | 447 / 43 | 8.95% → 6.26% | 0.00% → 0.00% | 12 |
| Wukong / COCO, double JPEG | 144 / 395 | 27.08% → 4.86% | 0.51% → 0.25% | 8 |
| Nano Banana / Open Images, double JPEG | 52 / 302 | 17.31% → 9.62% | 0.33% → 0.00% | 6 |
| Nano Banana / Open Images, resize | 52 / 303 | 21.15% → 26.92% | 0.99% → 0.00% | 8 |
| Nano Banana / Open Images, crop | 52 / 300 | 90.38% → 75.00% | 24.67% → 6.00% | 16 |
| Nano Banana / Open Images, Chromium | 150 / 146 | 60.00% → 52.67% | 3.42% → 1.37% | 14 |

Of 300 screenshots, 298 passed eligibility checks and 296 matched retained originals. On those same inputs, browser rendering reduced v5 recall from 63.33% to 52.67%. Double JPEG reduced recall on the matched Wukong subset from 74.31% to 4.86%. Cropping produced 18 false alarms among 300 photo controls. A shared or edited file is particularly weak evidence.

## Interpretation and next experiment

Zero false positives on 27 phone and 32 DSLR images still allows 95% Wilson upper bounds of 12.46% and 10.72% respectively. We need many more distinct scenes, devices and editors to support a low error claim. The next run should prioritize licensed examples of conventional editing and paired original and recompressed images from diverse generators. Hold out new camera families, editors and generators before fitting. Compare candidates at a common false-positive budget using development data. Keep the current test groups for regression checks and reserve new collections for a fresh release decision.

The CPU API agreed with the training implementation on 12 spot checks. Maximum score difference was 0.0000013 and caching the features at half precision changed scores by at most 0.0000611 in those checks. Median local API time was 1.681 seconds during concurrent checks. This small sample does not establish production throughput.

## Data and independence

This is a **held-out image benchmark**. Some distributions and older test results were already familiar from v4. The new camera collections and RealVisXL were reserved for evaluation. The second Nano Banana shard tests new images from a known generator. We cannot exclude overlap with the upstream training of [SigLIP-B](https://huggingface.co/Ateeqq/ai-vs-human-image-detector/tree/60e82406916921b823616bee33397baab38af3f0) or DINOv2-S. Dataset labels can be noisy. No customer uploads were used for training.

- Keep the [v4 development splits and test groups](image-v4.md#data-and-independence), including prompt grouping for Imagen. Sample one third of the eligible Flickr controls by a deterministic fingerprint hash to conserve CPU. The matched baseline above uses v4 on this same sample.
- Add a different Open Images shard to development. Of 1,630 images, 1,473 were eligible and 1,467 survived duplicate checks. The split added 943 training controls, 233 validation controls and 291 calibration controls. Open Images test results therefore measure transfer between shards of the same collection.
- Screen additions against retained v4 examples, including unsampled Flickr originals, and the historical development index. Reject luminance fingerprints at Hamming distance six or less from a retained fingerprint. The filter can miss matching scenes with different framing and can exclude distinct but similar images. All transformations remain tied to their source.
- Use the [pinned additional sources](../ml/v5_sources.json) for a second Nano Banana shard, 600 seeded RealVisXL examples, professionally retouched MIT–Adobe FiveK expert E photos and the DPED mirror's test archive. The camera group had Sony ILCE-6600 EXIF. Device identity was missing for the separate Kvadra group. The two DPED groups can contain related scenes.
- Use one noisy sRGB capture per sampled scene and device combination in [SIDD-CC](../ml/v5_devices.json). The 30 inputs span G4, GP, IP, N6 and S6. The [Dresden sample](../ml/v5_dresden.json) uses the first 12 archived shards. Group images with Nikon D70, D70s or D200 model tags as DSLRs and report remaining devices separately. The metadata defines test groups and is never input to the detector.
- Camera controls can be large. Decode up to 50 megapixels offline and apply orientation and a 1,800-pixel long-edge limit before feature extraction. This evaluates normalized pixels. It does not imply that every original file meets the API's smaller upload limits. All results exclude unsupported or ineligible images. Small controls and repeated scenes make population estimates particularly uncertain.
- Validation selected a 20% SigLIP, 10% frequency CNN and 70% frozen v4 blend of rescaled logits. The run used 7,974 training originals, 2,452 additional training views, 1,892 validation images and 2,547 calibration images. At a threshold of 0.773652, calibration flagged 987 of 1,426 positives and 4 of 1,121 controls, with 76 abstentions. No test-specific thresholds were used.

See the [training record](../ml/v5_fit.json) and the [complete benchmark](../ml/image_v5_benchmark.json) for counts, generator breakdowns, conditional rates and 95% Wilson intervals. Intervals assume independent examples and do not account for shifts in the upload population.

## Local setup

From the repository in PowerShell, enable the opt-in preview.

```powershell
$env:TRACENGINE_V5="1"
docker compose up --build
```

Visit [localhost:8000](http://localhost:8000), choose a photo, select **Include experimental AI analysis** and choose **v5**. V2 stays selected until you change it. Use [the API instructions](engineering.md#image-detector-v5-preview) for a native setup. Remove the variable and rebuild to disable v5. Neither the training corpus nor a GPU, a hosted inference API or PyTorch is needed to scan. The two pinned encoders add about 460 MB to a fresh default build. V3 and v4 reuse the same DINOv2-S weights when enabled.

## Detector and threshold

- A 12-block SigLIP-B encoder runs on a 64 × 64 image to limit CPU cost. Its positional grid is interpolated from 14 × 14 to 4 × 4. This trades spatial detail for throughput. The model learns a rank-four update to the last feed-forward projection and a linear readout over pooled activations. The update is evaluated on mean activations because the projection is linear. This lets training reuse cached features.
- The second branch uses a 192 × 192 center tile aligned to an eight-pixel grid after the scanner's standard normalization. A two-layer convolutional network learns from 14 channels of block DCT amplitudes and Haar detail in luminance and color differences. It pools means and standard deviations. A third branch provides the frozen [v4](image-v4.md) score.
- Weight the classes equally and give each source weight proportional to the square root of its original count within class. Split an original's weight across its copies. For about a third of legacy training images, add one view selected by fingerprint. The options are two JPEG encodes, a central crop resized back to the original dimensions, downsampling, and a rendered photo-feed mockup. No added views enter validation or calibration.
- Select the epoch for each branch and blend weights on validation only, using the mean of pooled and generator-averaged standardized partial ROC AUC up to 2% false positives. Each generator average uses at least 15 positives. Scale validation logits to standard deviation three before combining. Use a separate calibration split to fix a single review threshold targeting at most 0.5% empirical false alarms before abstention.
- Withhold the score within 0.12 logit of the cutoff or beyond the validation 99.5th percentile of the root mean square of standardized vision features. The distance rule is a heuristic and can miss unfamiliar inputs. A withheld score, a low score and a missing model are distinct states. None proves authenticity or measures the share of AI editing.

## Reproduction

Use Python 3.12, Node 24, the system `zstd` executable and a clean cache. Budget about 25 GB of working storage plus dependencies. The public source manifests contain URLs, revisions and file hashes. Only metadata, aggregate results and the small fitted head are checked in. Check the terms for every data source and encoder before reusing or distributing the model commercially.

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python services/api/tracengine/dino.py
python services/api/tracengine/model.py download
npm --prefix apps/web ci
(cd apps/web && npx playwright install chromium)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python ml/download.py v5 corpora
python ml/v4_index.py corpora artifacts/v4
python ml/v4_extract.py corpora artifacts/v4
python ml/v5_extract.py corpora artifacts/v5
python ml/v5_views.py corpora artifacts/v5
python ml/v5_extra.py corpora artifacts/v5
python ml/train_v5.py artifacts/v4 artifacts/v5
python ml/evaluate_v5.py artifacts/v4 artifacts/v5
python ml/check_v3.py corpora --version v5
```

The final three commands fit and overwrite the local v5 head and fit record, evaluate the fixed artifact, and compare training code with complete HTTP scans. To check only the shipped model, skip fitting and use its matching development cache. Rebuild cached features if any input, preprocessing or encoder changes. The evaluation verifies the fitted head and development data digests. A different CPU, numerical library, or browser may give small differences. Set `CHROMIUM_PATH` for a local Chromium executable.
