# Engineering notes

## Request flow

The static Next.js application sends multipart form data to FastAPI. The coordinator rejects unsupported or over-limit fields, limits in-flight jobs to two per server process (one when v3, v4, v5, v6, v6.1 or SigLIP is configured), closes file handles and sends a bounded message via stdin to a new Python worker. Reports return via stdout. Native development launches the worker directly. In Compose, the gateway fetches public GitHub snapshots and dispatches to the private scanner over HTTP. Only the gateway mounts persistent SQLite storage for accounts, opt-in summary history and subscription state. See [deployment and recovery](cloudflare.md).

- `GET /api/health` reports server version, detector configuration (`image_v3`, `image_v4`, `image_v5`, `image_v6`, `image_v61`) and SigLIP configuration (`model_enabled`). It is not a model readiness check.
- `POST /api/scans` requires the header `X-Tracengine: 1`, a known Content-Length, and form field `kind` equal to `image`, `code` or `document`. Send `file` or a public GitHub slug in `repo` for code. Add the optional `reference` or `trace`. Image tolerance is an integer `threshold` from 5 to 80, default 26.
- Optional multipart field `estimate=1` requests the local model on the submitted image or Python files. Omit to skip. The `image_probe` result has a score, review threshold, flag and model version when eligible. For code, `python_probe` summarizes coverage and flags. Each listed file may have a `style` result. See the [image v2 evaluation](image-v2.md) and [Python benchmarks](benchmarks.md).
- Responses contain a versioned report with metrics, findings, caveats, table rows and optional data-URL previews. Bad input returns 422, oversized files return 413, occupied slots return 429 and worker timeouts return 504. Do not log raw request or response bodies.
- GitHub requires network access to api.github.com and codeload.github.com. If needed, configure the operator-owned TRACENGINE_HTTPS_PROXY on the host. The app accepts no arbitrary download URL, token or user-specified proxy.

Example in a shell with curl:

```sh
curl -fsS -H 'X-Tracengine: 1' -F kind=document -F file=@README.md http://127.0.0.1:8000/api/scans
```

## Image interpretation

Inspect embedded credentials on original bytes before using normalized RGB pixels. The SDK reports status under its configured trust policy. No issuer allowlist or remote credential recovery service is bundled. An absent or untrusted manifest leaves origin uncertain. Plain metadata and workflow keys are unverified clues.

For a single image, ORB descriptors vote on repeated patches with a common translation. We require spatially distributed matches and verify similarity on connected, textured pixel neighborhoods. The strongest supported pair is shown. The `copy_move` result distinguishes insufficient detail, no strong match and a candidate. When available, two `[x,y,width,height]` boxes use the normalized analysis resolution supplied in `analysis_size`. Repeated architecture or design elements can trigger this check. It can miss rotation, scaling, small patches, low detail and edits from another image.

The comparator tries similar framing first, then ORB matches and a RANSAC similarity transform. It declines weak alignments. Within the overlap, it thresholds the largest channel difference after mild Gaussian blur. Denominator and overlap are returned separately. The working image is bounded to 1,800 px on its longer side, with transparency composited on white. Fine edits, colour management, similar backgrounds, resampling and framing can affect the result.

Run `python ml/check_pairs.py` for a repeatable geometry regression over seeded random textures with known white rectangles and unrelated controls. These artificial examples test bookkeeping and alignment. They provide no estimate of detector accuracy on real media.

### Image Detector v2

The `estimate=1` option scores the submitted photo. It does not score the reference. The Python worker runs a frozen ViT-Tiny with NumPy and OpenCV and a Tracengine-trained linear classifier. The API exposes `image_probe.model` as `image-v2` or `image-v1`. The review threshold is specific to each model. Low scores remain inconclusive. No preprocessing, score or scan content goes to a third-party inference service.

Docker runs `python services/api/tracengine/vision.py` at build time. Native users can run it before starting the server. It reads one revision-pinned checkpoint, verifies SHA-256 and installs it in `models/vit/`. The runtime does not fetch missing weights. If the file is absent the scanner uses v1 with a warning. A corrupt encoder withholds the model score while leaving other checks available. No GPU, PyTorch, scikit-learn or background inference server is required to scan.

### Image Detector v3 preview

Set `TRACENGINE_V3=1` before the Compose build, or run `python services/api/tracengine/dino.py` and set the variable before starting a native server. The installer verifies the DINOv2-S encoder and stores it under `models/dino/`. The repository includes the trained adapter and review threshold. The scan worker uses NumPy, OpenCV and safetensors on CPU. It never downloads the encoder during a request.

Send both `estimate=1` and `detector=v3` on an image request. An unknown detector, disabled v3, missing opt-in or use of v3 on another input type returns HTTP 422. A v3 request skips the separate SigLIP classifier. Eligible results carry `image_probe.model` equal to `image-v3`. A missing or unreadable encoder leaves the scan without a score and adds an availability finding. See [v3 results, stress tests and reproduction](image-v3.md).

### Image Detector v4 preview

Set `TRACENGINE_V4=1` before building in Compose or starting a native server. Native users install the DINOv2 encoder with the v3 setup command. The v4 runtime uses the bundled v3 transformer adapter and an additional CPU classifier. It checks the v3 file digest and v4 tensor digest. Enabling v4 leaves v3 selection off unless separately configured.

Request `kind=image`, `estimate=1` and `detector=v4`. The response identifies the model as `image-v4`. V4 shares v3's eligibility rules, timeouts and single-worker limit. Ineligible images and model failures return a finding without an image score. The model never runs automatically or falls back to an older version. See the [evaluation protocol and results](image-v4.md).

### Image Detector v5 preview

Set `TRACENGINE_V5=1` before building with Compose or starting a native server. For native use, run `python services/api/tracengine/dino.py` and `python services/api/tracengine/model.py download` from the repository root first. This preview can run with the standalone v3, v4 and SigLIP options disabled. It uses a pinned DINOv2-S plus SigLIP-B in the same worker, with one scan in flight. Only training needs PyTorch.

Send `kind=image`, `estimate=1` and `detector=v5`. On eligible images `image_probe.model` is `image-v5`. When `status` is `scored`, a true `flag` requests manual review. A false flag leaves the origin unresolved. When `status` is `abstained`, both `flag` and `score` are null. Preserve that distinction in clients. If weights are unavailable or the image is ineligible, the report contains an explanatory finding and omits `image_probe`. Historical or embedded credentials remain separate findings. See [validation and reproduction](image-v5.md).

### Image Detector v6 preview

Set `TRACENGINE_V6=1` before building with Compose or starting the native server. Native users run `python services/api/tracengine/dino.py` from the repository root first. Enabling v6 alone loads DINOv2-S without SigLIP. V6 uses the fixed positional resampling grid bundled with v3 and bypasses the v3 learned projection and classifier. The v3, v4 and v5 choices remain independently configurable. Enabling any preview limits the server to one active scan per process.

Choose `kind=image`, `estimate=1`, `detector=v6`. A scored result has `image_probe.model=image-v6`, `status=scored`, a numeric review score and a boolean flag. A flag suggests checking the original source. With `status=abstained`, both score and flag are null. An unavailable detector or ineligible image produces an explanatory finding and no probe. No preview silently substitutes a different detector. [V6 methodology and limitations](image-v6.md) include separate thresholds for review and the model release decision.

### Image Detector v6.1 research preview

For noncommercial experiments set `TRACENGINE_V61=1` before building with Compose. Native installations use the same encoder setup as v6. The v6.1 switch alone enables `detector=v6.1`. It requires `kind=image` and `estimate=1` and returns `image_probe.model=image-v6.1` with the same decision states as v6. Both model files and the pinned encoder must match. The preview shares one encoder pass with its internal v6 classifier even when the v6 menu choice is disabled. Review [benchmark scope and limitations](image-v6.1.md) before use.

### Separate optional SigLIP research classifier

The default server keeps this off. To test the [SigLIP checkpoint](https://huggingface.co/Ateeqq/ai-vs-human-image-detector/tree/60e82406916921b823616bee33397baab38af3f0) on CPU, use the native setup and stop the running server first. From the root in an activated Python 3.12 environment on x64 Windows or Linux:

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6
python services/api/tracengine/model.py download
```

The installer checks the expected config and safetensors digests. Budget roughly 355 MiB for the checkpoint plus the Python environment. Model files are ignored by Git. Restart from PowerShell:

```powershell
$env:TRACENGINE_MODEL = "1"
python -m uvicorn tracengine.main:app --app-dir services/api
```

On Linux use `TRACENGINE_MODEL=1 python -m uvicorn tracengine.main:app --app-dir services/api`. Each eligible image starts a fresh offline model worker, which trades latency for a short process lifetime. The raw AI-class output is uncalibrated. A programmatically drawn store card produced an extreme AI score during testing. We therefore skip small images and images dominated by flat colours. That simple filter will miss some unsuitable inputs and may decline valid photos.

Keep this experiment out of consequential use. Before promoting a model, document data and weight permissions, benchmark unseen generators and independently sourced real camera photos, test crops, screenshots, compressed forwards and conventional edits, and publish false positives, recall, abstentions and calibration by input type. Keep source-related variants in the same split. A signed edit assertion and a classifier score describe different things.

## Source and trace support

The [Agent Trace](https://agent-trace.dev/) importer reads a single JSON record. This minimal example illustrates the fields consumed for a local file named sample.py:

```json
{
  "files": [{
    "path": "sample.py",
    "conversations": [{
      "contributor": {"type": "ai"},
      "ranges": [{"start_line": 2, "end_line": 3}]
    }]
  }]
}
```

Ranges are inclusive and 1-based. Per-range contributor labels can override conversation labels. Conflict and missing attribution count as unknown. Counts include blank lines and comments, and exclude skipped files. A GitHub trace needs vcs.revision equal to the exact snapshot SHA. For local uploads there is no revision binding. No trace signature or producer identity is verified. The percentage measures claims in submitted records only.

The optional Python model reads syntax and formatting features from the first 200 eligible files. Each needs at least ten nonempty lines, 45 syntax nodes and a name, with at most 800 lines and 64,000 characters. For every supported language, the first five possible disclosure matches per file have line numbers for manual review. File scores never enter Agent Trace percentages. The detail view prioritizes flagged files and lists up to 100 files. The model does not assess other languages, mixed human/AI proportions or authorship of individual lines.

ZIP comparison drops a shared enclosing directory from each archive, filters common dependency and build directories, then compares source bytes by relative path. Moved paths can appear as additions and removals. Minified code, code comments and generated boilerplate complicate authorship. Compiled apps and game binaries are outside this release.

## Document support

PDFium reads text and renders pages. Exact render differences can include harmless formatting. Pages with an empty text layer trigger English Tesseract OCR on a grayscale render up to 2,200 px. The per-PDF budget allows six attempts, 3.5 seconds per invocation and approximately eight seconds overall. Every page still needs text for a word comparison. A partial, hidden or misleading text layer may prevent OCR. A nonempty OCR result can be wrong. Confirm names and numbers visually.

The response includes up to 6,000 characters per recovered page in `ocr_preview` for the submitted PDF. The UI excludes these excerpts and comparison rows from JSON downloads. DOCX reads standard main-body XML only. Draft comparison uses whitespace-delimited tokens and approximate sequence matching, so repeated content or languages without spaces can give poor alignment.

pyHanko checks up to eight regular embedded PDF signatures against the original bytes for each input. Reports distinguish integrity, revision coverage, modification policy and trust. No live certificate or revocation fetching takes place. Revocation checking uses offline soft-fail mode. Unsupported data or conflicting counts may leave gaps. A successful check does not authenticate the underlying statements in a document. Timestamp-only signatures, signatures on other file types and handwriting are outside scope.

By default there are no trust anchors. For a native installation, set `TRACENGINE_PDF_ROOTS` to the absolute path of an independently chosen PEM certificate bundle before starting the server. Never accept a root supplied by the submitted file as an authority. With Compose, use a local `compose.override.yaml` and mount a public certificate bundle read-only. Keep private keys out of the project.

```yaml
services:
  scanner:
    environment:
      TRACENGINE_PDF_ROOTS: /run/roots.pem
    volumes:
      - ./roots.pem:/run/roots.pem:ro
```

## Release checks

1. Exercise worker isolation, CPU and memory usage, timeouts and temporary storage with realistic uploads. Review dependency updates before a public rollout.
2. Check retention, deletion, authentication and quota enforcement on a restored backup. Audit edge and origin logs for sensitive data.
3. Evaluate each model separately and document its rights and failure modes. Validate PDF trust roots and signed manifest policies.
4. Start with a single gateway. Before scaling to multiple replicas, move rate limits, checkout locks and accounts to shared transactional services. Measure scan latency and costs before introducing a job queue.
