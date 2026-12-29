# Tracengine

[![Tracengine checks](https://github.com/shivemn/Tracengine/actions/workflows/checks.yml/badge.svg)](https://github.com/shivemn/Tracengine/actions/workflows/checks.yml)

Inspect a file, compare two versions, and see the evidence behind each finding. This beta covers still images, source projects and documents. It cannot measure the fraction of creative work performed by AI.

## Hosting and accounts

[Deploy with Cloudflare Tunnel](docs/cloudflare.md) for the complete application. The same origin serves nine static detector guides, the sitemap, scanner, account API and optional Razorpay checkout. Use **Sign in → Create account** and store the one-time recovery key. Saving a scan summary requires explicit opt-in. History supports export, individual removal and bulk deletion. Free users can save ten summaries. Pro increases the limit to 500. Billing stays off until configured.

## Start on Windows

With Git and Docker Desktop running in Linux container mode, open PowerShell in an **empty** project folder.

```powershell
git clone https://github.com/shivemn/Tracengine.git .
docker compose build tracengine
docker compose up -d --wait
```

Open [localhost:8000](http://localhost:8000). Select **Try an example** for a scan with no personal files. The image example draws two store cards in your browser, changes a price digit and sends both through the real comparison pipeline. Switch to the aligned reference to check it. Stop with `docker compose down`. For updates run `git pull --ff-only`, then repeat the build and start commands.

Guest scans need no login, paid API or GPU. Optional username accounts and private scan summaries use SQLite in a persistent Docker volume. Initial setup downloads dependencies. Public repository scans use GitHub. The default build includes Image Detector v2, the Python classifier and English Tesseract OCR. It downloads a pinned 22.9 MB ViT-Tiny encoder once during setup. Image inference runs locally. The separate SigLIP experiment is excluded.

[Image Detector v6.1](docs/image-v6.1.md) is an opt-in, noncommercial research experiment. On the same 13,833 retained originals, v6.1 reduced false flags from 273 to 62 but detected 496 fewer AI images than v6. Both versions failed the release criteria. See the [WildFake results](docs/image-v6.1.md#original-images) before enabling either preview. The default remains v2.

To try [Image Detector v6](docs/image-v6.md), set `$env:TRACENGINE_V6="1"` before rebuilding and starting the stack. Choose **Include experimental AI analysis** and select **v6**. It examines whole images and local detail. This preview uses a single 88 MB encoder on CPU. Read the [per-dataset results](docs/image-v6.md#results) before using its review flag.

To try [Image Detector v5](docs/image-v5.md), set `$env:TRACENGINE_V5="1"` before rebuilding and starting the stack. Select **Include experimental AI analysis** and choose **v5** in the image detector menu. This research preview can decline to score uncertain images. It adds about 460 MB of encoder downloads and runs locally on CPU. [Review its measured limitations](docs/image-v5.md#results) before use.

To try [Image Detector v4](docs/image-v4.md), set `$env:TRACENGINE_V4="1"` in PowerShell before rebuilding and starting the stack. For a comparison with [v3](docs/image-v3.md), also set `$env:TRACENGINE_V3="1"`. Both previews share the same 88.25 MB encoder. Select **Include experimental AI analysis**, then choose the version under **Image detector**. V2 remains selected by default. Read the [comparison and limitations](docs/image-v4.md#results) before interpreting a score.

## What works

| Mode | Input | Output |
| --- | --- | --- |
| Image | JPG, PNG or WebP, plus an optional reference | Embedded C2PA status and action claims, software and workflow clues, optional AI scoring and a single-image check for copied regions. For aligned copies, see a red overlay, reference, changed area and overlap. |
| Code | UTF-8 source, project ZIP, or a public GitHub owner/repository | Language and line counts, Python function inventory, optional Python style analysis, possible AI disclosure phrases, and recent GitHub co-author markers. Add a second source file or ZIP to see exact changes, or supply a trace record for line attribution. |
| Document | PDF, DOCX, TXT or Markdown, plus an optional earlier copy | English OCR for scanned PDF pages, PDF page render changes, offline digital signature checks, DOCX tracked revision counts, and word-level differences with excerpts. |

After choosing an image or project, select **Include experimental AI analysis** to see a review score. A high score can be a false alarm. Both classifiers can miss AI examples. Read the [v2 image benchmarks](docs/image-v2.md) and [Python benchmarks](docs/benchmarks.md) before interpreting a scan.

With one image, the two red boxes mark similar regions. They cannot determine copy direction or prove an edit. For PDFs the app checks signed bytes and reports revision coverage. Signer trust requires [configured roots](docs/engineering.md#document-support). Handwritten signatures are outside scope.

Use the newer copy first. Neither input is inherently authoritative. Files may be altered without leaving recoverable evidence. The JSON summary excludes previews, source listings and document excerpts, but can contain user-supplied metadata. Review it before sharing.

### Local development without Docker

Use Python 3.12 and Node 24. From the repository root on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe services/api/tracengine/vision.py
npm --prefix apps/web ci
npm --prefix apps/web run build
.\.venv\Scripts\python.exe -m uvicorn tracengine.main:app --app-dir services/api --host 127.0.0.1 --port 8000
```

On Linux or macOS:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
python services/api/tracengine/vision.py
npm --prefix apps/web ci
npm --prefix apps/web run build
python -m uvicorn tracengine.main:app --app-dir services/api
```

For native installs, the vision setup command verifies the encoder before saving it. Without that file, eligible scans explicitly report the v1 fallback. A failed integrity check disables image scoring.

For native installs, add Tesseract with English data to PATH. Confirm that `tesseract --list-langs` lists `eng`. Missing Tesseract leaves OCR unavailable.

Rebuild the frontend after edits and restart the server. Next.js exports static pages, which FastAPI serves on the same origin. There is no separate Node server in the runtime image.

### Checks

With the virtual environment activated and the frontend built:

```sh
python -m pytest -q
python ml/check_pairs.py
ruff check services tests ml
ruff format --check services tests ml
cd apps/web
npm run typecheck
npx playwright install chromium
npm test
```

### Limits and data handling

- Per file 15 MiB, per request 32 MiB. Still images up to 24 MP and 16,000 px per side. Source files and trace records up to 1 MiB each. ZIP files up to 4,000 entries and 48 MiB expanded. PDF files up to 50 pages.
- Anonymous scans run in short-lived subprocesses with a 45 second timeout. The server uses multipart temporary files during processing and keeps no report archive. Clearing a report releases the UI state. Exported files remain on your device.
- Each public GitHub import requests the last 30 commits and a ZIP pinned to the first commit from the default branch. GitHub rate limits apply. Private projects can be submitted as ZIPs to a local instance. The app never installs or executes project code.
- Use native development mode only on a trusted machine. Compose moves parsing to a private container with no external network, account volume or billing credentials. Keep the origin private and follow the [release checklist](docs/cloudflare.md) before public use.

See [technical notes](docs/engineering.md) for the API, attribution format, optional CPU model, evaluation boundaries and release checklist.
