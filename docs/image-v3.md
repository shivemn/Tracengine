# Image Detector v3

V3 is an opt-in research preview. The score is a review signal. It cannot establish authorship, measure how much AI was involved or certify an image as authentic. Check provenance, the original file and the creator's explanation before drawing conclusions.

## Results

**V2 stays the default.** The promotion criterion was at least 70% recall and below 1% false positives on each of the original four collections pooled, Synthbuster Plus separately and the new Wukong/COCO pair. V3 cleared the criterion only on the new pair. Across 11,588 original images it detected 1,684 of 4,866 AI examples and falsely flagged 19 of 6,722 controls. The 95% intervals are 33.28–35.96% for recall and 0.18–0.44% for false positives.

| Evaluation | AI / controls | Recall v2 → v3 | False positive rate v2 → v3 |
| --- | ---: | ---: | ---: |
| julienlucas | 870 / 408 | 25.98% → 29.08% | 1.47% → 0.98% |
| AI-vs-Real | 808 / 1,585 | 61.51% → 71.78% | 0.44% → 0.06% |
| Synthbuster Plus | 2,513 / 188 | 9.47% → 13.09% | 0.53% → 1.06% |
| COCO first shard | 0 / 2,302 | — | 0.65% → 0.26% |
| Original four combined | 4,191 / 4,483 | 22.93% → 27.73% | 0.65% → 0.29% |
| Wukong and COCO second shard | 675 / 2,239 | 3.70% → 77.33% | 0.49% → 0.27% |
| All originals | 4,866 / 6,722 | 20.26% → 34.61% | 0.60% → 0.28% |

Overall accuracy rose from 66.17% to 72.38% and balanced accuracy from 59.83% to 67.16%. V3 found 966 AI images missed by v2 and missed 268 that v2 caught. It resolved 38 prior false alarms and introduced 17. Wukong accounts for 497 of 698 net additional detections, so the aggregate improvement depends heavily on the test mix. On Synthbuster Plus, v3 found 113/200 DALL·E 3 images but just 6/192 SD3-medium and 3/183 Stable Diffusion 2 images. Two errors among 188 real controls yield a wide 95% interval of 0.29–3.80%.

### Matched transformations

Of 300 selected images, 299 passed eligibility on every view. After duplicate and development overlap checks, 149 Wukong images and 141 COCO controls remained. These are subsets of the new holdout.

| View | AI detected v2 → v3 | V3 recall | Controls flagged v2 → v3 |
| --- | ---: | ---: | ---: |
| Original | 2 → 109 | 73.15% | 0 → 0 |
| Browser screenshot | 34 → 68 | 45.64% | 9 → 0 |
| Two JPEG passes | 0 → 53 | 35.57% | 0 → 0 |

The screenshot and recompression steps substantially reduced detection. Zero false alarms in 141 controls still allows a 95% upper bound of 2.65% for each view. A low score on a forwarded image offers little reassurance.

### Reading the numbers

The run sampled 35,204 rows. Of these, 30,811 were eligible and 29,566 remained after duplicate and overlap checks. The training split held 11,633 originals, up from 4,961 for v2. Validation used 2,763 and calibration used 3,582. Epoch 7 was selected. The review threshold of 0.937826 produced 9 false alarms among 1,847 calibration controls. All 11,588 evaluation originals were held out of fitting and threshold selection.

Recall counts AI-labeled images flagged for review. The false positive rate counts photo controls flagged in error. Each release uses its own fixed threshold, with identical eligible examples. [Full results](../ml/image_v3_benchmark.json) include raw counts, ROC AUC for two-class samples, per-source results and 95% Wilson intervals for rates. These intervals assume independent observations. They do not account for source bias, repeated subjects or label errors.

## Training and evaluation design

1. Use pinned public data only. The two mixed collections from [v2](image-v2.md) contribute all development rows from julienlucas shards 2–10 and Rawal shards 0, 1 and 3. From BitMind's GenImage collections, sample up to 700 rows per first shard with seed 2026 before checking eligibility. Train on ADM, GLIDE, MidJourney and VQDM. MidJourney's shard contains 403 rows. Each named generator receives the same total training weight, regardless of its eligible count.
2. Withhold the four v2 test groups and the new Wukong and COCO samples before fitting. Reject unreadable or oversized images and apply the same photo eligibility checks as v2, including the 192-pixel minimum, contrast, aspect ratio and flat-color checks. For the new holdout, reconstruct v2 development sampling from the original row indices and reject matches to retained v2 examples before assigning v3 splits. Prioritize tests when removing near duplicates within six bits of a retained 256-bit grayscale fingerprint. This can merge distinct images or miss crops and other edits.
3. Hash each remaining fingerprint into training, validation and calibration partitions with nominal proportions of 65%, 15% and 20%. Train with equal weight for the two classes. Each mixed collection contributes a quarter of total weight in photos and an eighth in AI images. The four named generators each contribute 1/16. The mixed collections lack per-image generator labels, so full generator balance and zero upstream overlap cannot be guaranteed.
4. Use a 98×98 input with a 7×7 patch grid on [DINOv2-S](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056). Cache the final class token and final MLP activations. Fine-tune a rank-four update to the last MLP output projection and a linear classification head. The last block has no further cross-token attention, so only the class token requires the update. Add patch means and standard deviations from blocks 4, 8 and 11. On grayscale residuals at 128, 256 and 384 pixels, compute DCT and Fourier band features, local DCT statistics and spatial correlations. This gives 816 frequency and texture features alongside 2,688 transformer features.
5. Use AdamW for 24 epochs. Select the best validation mean standardized partial ROC AUC up to 5% false positives, averaged over the six AI sources against pooled controls. Set a separate review threshold using only calibration negatives, targeting at most 0.5% empirical false positives. [Training record](../ml/v3_fit.json) includes the threshold, sample counts, eligibility, selection history and adapter digest. Calibration on one mix cannot guarantee a low false positive rate elsewhere.
6. Compare with v2 on the original four collections, then on a new GenImage Wukong shard sample paired with the second COCO photo shard. Wukong is held out from named generator training. COCO is treated as photographic. The different sources and file pipelines can make this pair easier to distinguish. Synthbuster Plus includes multiple generators, some also represented during training. The four older groups were examined during v2 development. Report all these results separately.
7. From the first 150 eligible images of each new source in sample order, capture offline browser screenshots in Chromium 158.0.8127.0. Center-crop to cover a 480×440 image area in a 480×520 viewport, with a header and footer. Separately reduce the long edge to at most 800 pixels and JPEG quality 85, then 480 pixels and quality 72. This simulates forwarding. No social network or user account was used. Compare only matched, eligible triplets. Do not pool these correlated variants with the original-image benchmark.

## Local use

Follow the [Windows setup](../README.md#start-on-windows). In PowerShell, enable v3 in the same terminal as the build.

```powershell
$env:TRACENGINE_V3="1"
docker compose up --build
```

For native use, run `python services/api/tracengine/dino.py` once and set the same environment variable before starting Uvicorn. Choose the experimental image analysis option and then choose **v3** under **Image detector**. To restore the standard Docker build, set the variable to `"0"` and rebuild. See [API options](engineering.md#image-detector-v3-preview).

The additional encoder is 88.25 MB and the trained adapter file is about 101 KB. Across eight complete local API scans, one from each of eight evaluation shards, median response time was 1.076 seconds on the test CPU. Every decision matched the PyTorch reference. The largest absolute score difference was approximately 0.0000035. This is a numerical spot check and a small latency sample. It does not measure concurrent capacity.

## Reproduce

Use a clean checkout with Python 3.12, Node 24 and a virtual environment. Allow at least 18 GB of free storage for data, dependencies, caches and temporary images. The 31 input files alone total 12.75 GB. Caches are local feature data. Use a fresh output directory after changing inputs, encoders, sampling or preprocessing. Training overwrites the checked-in adapter and reports. The evaluation reads the fixed adapter after training. Material changes to the protocol need a new independent test.

```sh
python -m pip install -r requirements-dev.txt -r requirements-train.txt
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python services/api/tracengine/vision.py
python services/api/tracengine/dino.py
npm --prefix apps/web ci
(cd apps/web && npx playwright install chromium)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
python ml/download.py v3 corpora
python ml/v3_extract.py corpora artifacts/v3
python ml/v3_compare.py corpora artifacts/v3
python ml/stress_v3.py corpora artifacts/v3
python ml/train_v3.py artifacts/v3
python ml/evaluate_v3.py artifacts/v3
python ml/check_v3.py corpora
```

The comparison can reuse v2 feature files with `--old` pointing to the matching cache. Set `CHROMIUM_PATH` to use a specific local Chromium executable. Browser versions, font availability and CPU libraries can affect numerical results. Docker inference needs no training packages, GPU, API key or external inference service.

## Sources

The [original corpus](../ml/corpus.json), [challenge files](../ml/challenge.json) and [additional shards](../ml/genimage.json) list exact URLs and SHA-256 digests. See the [v2 data notes](image-v2.md) for julienlucas, Parvesh Rawal, Synthbuster Plus and MS-COCO-unique. Additional generator samples come from BitMind's [GenImage ADM](https://huggingface.co/datasets/bitmind/GenImage_ADM), [GLIDE](https://huggingface.co/datasets/bitmind/GenImage_glide), [MidJourney](https://huggingface.co/datasets/bitmind/GenImage_MidJourney), [VQDM](https://huggingface.co/datasets/bitmind/GenImage_VQDM) and [Wukong](https://huggingface.co/datasets/bitmind/GenImage_wukong) mirrors. The [installer](../services/api/tracengine/dino.py) pins Meta's DINOv2-S encoder by revision and digest. No benchmark images are distributed here. Review upstream data, image and checkpoint permissions before commercial deployment.
