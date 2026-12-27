# Engineering notes

## Request flow

The static Next.js application sends multipart form data to FastAPI. The coordinator rejects unsupported or over-limit fields, limits in-flight jobs to two per server process (one with the experimental model), closes file handles and sends a bounded message via stdin to a new Python worker. Reports return via stdout. No durable queue or database is needed for this local workflow.

- `GET /api/health` reports server version and whether inference is configured. It is not a model readiness check.
- `POST /api/scans` requires the header `X-Tracengine: 1`, a known Content-Length, and form field `kind` equal to `image`, `code` or `document`. Send `file` or a public GitHub slug in `repo` for code. Add the optional `reference` or `trace`. Image tolerance is an integer `threshold` from 5 to 80, default 26.
- Responses contain a versioned report with metrics, findings, caveats, table rows and optional data-URL previews. Bad input returns 422, oversized files return 413, occupied slots return 429 and worker timeouts return 504. Do not log raw request or response bodies.
- GitHub requires network access to api.github.com and codeload.github.com. If needed, configure the operator-owned TRACENGINE_HTTPS_PROXY on the host. The app accepts no arbitrary download URL, token or user-specified proxy.

Example in a shell with curl:

```sh
curl -fsS -H 'X-Tracengine: 1' -F kind=document -F file=@README.md http://127.0.0.1:8000/api/scans
```

## Image interpretation

Inspect embedded credentials on original bytes before using normalized RGB pixels. The SDK reports status under its configured trust policy. No issuer allowlist or remote credential recovery service is bundled. An absent or untrusted manifest leaves origin uncertain. Plain metadata and workflow keys are unverified clues.

The comparator tries similar framing first, then ORB matches and a RANSAC similarity transform. It declines weak alignments. Within the overlap, it thresholds the largest channel difference after mild Gaussian blur. Denominator and overlap are returned separately. The working image is bounded to 1,800 px on its longer side, with transparency composited on white. Fine edits, colour management, similar backgrounds, resampling and framing can affect the result.

Run `python ml/check_pairs.py` for a repeatable geometry regression over seeded random textures with known white rectangles and unrelated controls. These artificial examples test bookkeeping and alignment. They provide no estimate of detector accuracy on real media.

### Optional research classifier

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

ZIP comparison drops a shared enclosing directory from each archive, filters common dependency and build directories, then compares source bytes by relative path. Moved paths can appear as additions and removals. Minified code, code comments and generated boilerplate complicate authorship. Compiled apps and game binaries are outside this release.

## Document support

PDFium extracts text and renders pages. Exact render differences can include harmless formatting. Signature objects are counted but their identity, coverage and allowed revisions are unverified. No OCR or embedded image classifier runs on document pages. DOCX reads standard main-body XML only. Draft comparison uses whitespace-delimited tokens and approximate sequence matching, so repeated content or languages without spaces can give poor alignment. Unknown coverage should remain explicit.

## Before a public beta

1. Move parsers to isolated, non-networked jobs with resource ceilings, bounded temporary storage, and a separate outbound GitHub fetcher. Validate malformed inputs and quota enforcement under load.
2. Require authentication for retained records. Add per-user limits and private expiring storage only if history is requested. Verify deletion and log redaction before making retention guarantees.
3. Establish separate gates for real photo matching, classifier generalization, signed manifest trust policy and PDF revision verification. Keep uncertain cases visible.
4. Measure throughput, cold starts and cost per completed scan. Add durable job scheduling and a PostgreSQL ledger before enabling long-running work or billing.
