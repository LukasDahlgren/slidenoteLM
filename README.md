# slidenoteLM

Standalone, local-first web app that turns a lecture recording (one audio or video file) and its slide PDF into one information-dense English Markdown file optimized for **NotebookLM**.

Combines slide text and diagrams with spoken explanations, worked examples, and student questions. Export the notes and upload them to NotebookLM yourself; no NotebookLM account connection is required.

## Getting started

This is an early release. Bring your own **Groq** and **Google Gemini** credentials, and install **FFmpeg** (including FFprobe). API usage may incur charges from those providers. Model access depends on your account; the model names in `.env.example` can be overridden.

For desktop installers, check [GitHub Releases](https://github.com/LukasDahlgren/slidenoteLM/releases). If no installer is available for your platform, use the source instructions below. Windows installers are unsigned; Mac builds use ad-hoc signing and are not notarized. macOS runtime behavior still needs verification on a Mac.

To run the web app from source after installing the [prerequisites](#prerequisites):

```sh
git clone https://github.com/LukasDahlgren/slidenoteLM.git
cd slidenoteLM
python -m venv .venv
```

On Windows (PowerShell):

```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

On macOS / Linux (use `python3` above if needed):

```sh
cp .env.example .env
.venv/bin/python -m pip install -r backend/requirements.txt
```

Fill in `GROQ_API_KEY` and `GEMINI_API_KEY` in `.env`. Start the backend in one terminal:

```powershell
# Windows
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

```sh
# macOS / Linux
.venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

In a second terminal at the repository root:

```sh
npm --prefix frontend ci
npm --prefix frontend run dev
```

Open the address printed by Vite (normally `http://localhost:5173`). Its development proxy targets the backend on port **8001**. Upload your recording and slide PDF, generate notes, then download the Markdown. Keep the backend running while jobs process.

## Data and generated notes

The app and queue run on your machine, but live processing uses external APIs: audio chunks go to Groq for transcription; slide PDFs go to Google for OCR; transcript and extracted slide content go to Google for alignment and note generation. Vertex AI is an alternative Google configuration. Recordings, intermediate files, and notes are stored in the local `data` directory (or your configured desktop profile). Treat that directory and `.env` as private.

Generated notes can contain omissions or mistakes, including inconsistent numbers or timelines. Check important details against the lecture sources. Use lecture materials you have permission to process, and avoid attaching private recordings or credentials to public issues.

## Contributing and license

Licensed under [MIT](./LICENSE). See [CONTRIBUTING.md](./CONTRIBUTING.md) for development checks and bug reports. [PLAN.md](./PLAN.md), [LECTURE_SOURCE_PLAN.md](./LECTURE_SOURCE_PLAN.md), and [QUEUE_DESIGN.md](./QUEUE_DESIGN.md) contain development plans and architectural context; their checklists may reflect earlier milestones.

## Desktop app

The Electron app starts the local processing service when you open it. On Windows, use **Settings → Open configuration folder** to find its `.env`. On macOS, use **File → Open Configuration Folder**. Supply the Groq and Gemini credentials listed below and restart the app. FFmpeg and FFprobe must be on PATH, or you can set `FFMPEG_PATH` and `FFPROBE_PATH` in the same file. The desktop queue and generated notes live in the `data` folder beside it. Quitting stops the desktop worker, so leave the window open or minimized while jobs are running.

### Windows

From a Windows development checkout with the Python virtual environment set up as described below:

```powershell
npm --prefix frontend ci
npm --prefix desktop ci
npm --prefix desktop run dev
```

To build the Windows x64 installer with the bundled Python runtime:

```powershell
.venv\Scripts\python.exe -m pip install -r desktop\requirements.txt
npm --prefix desktop run dist:win
```

The unsigned installer and unpacked app are written to `desktop/release`. The source app uses a separate development profile and can fall back to the checkout's `.env`. The desktop app uses loopback port `43821` by default. If the port is taken, set `SLIDENOTELM_DESKTOP_PORT` in the launch environment.

### macOS

Build on a Mac using Python and Node for your Mac's architecture. The build produces an Apple Silicon (`arm64`) or Intel (`x64`) disk image in `desktop/release`, with Python bundled. Install FFmpeg separately with `brew install ffmpeg`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt -r desktop/requirements.txt
npm --prefix frontend ci
npm --prefix desktop ci
npm --prefix desktop run dist:mac
```

The **Build desktop app** workflow builds Windows x64, Apple Silicon, and Intel Mac installers. A manual run in GitHub Actions provides the installers as workflow artifacts. The Mac builds use ad-hoc signing and are intended for testing. Use a Developer ID signature and Apple notarization for distribution through Gatekeeper.

### Update or ship

Run these commands from the repository root after the desktop build dependencies above are installed.

- `npm run update:win` rebuilds, silently installs, and launches the Windows app.
- `npm run update:mac` rebuilds, replaces, and launches the Mac app. It updates an existing copy in `~/Applications` or uses `/Applications`.
- `npm run ship` builds the desktop app, bumps its patch version, commits the version, and pushes the release tag and `main` to `origin`. GitHub Actions publishes the three installers to GitHub Releases after the builds pass.

Finish any desktop jobs and quit the app before updating. Before shipping, commit the changes you want to release and start from a clean `main`. Use `npm run ship -- minor` or `npm run ship -- major` for other version bumps. If a push fails after the release version was committed, use `npm run ship -- --resume` to push the current version without bumping again.

## Prerequisites

- **Python 3.11+** (tested with 3.13)
- **Node.js 24 LTS** and **npm** (matches the desktop build workflow)
- **ffmpeg** (and `ffprobe`) available on your system `PATH`:
  - Windows: `winget install Gyan.FFmpeg` (then reopen your terminal)
  - macOS: `brew install ffmpeg`
- API credentials (for live transcription, OCR, alignment, and note generation):
  - **Groq API key** (`GROQ_API_KEY`) for Whisper transcription
  - **Google Gemini API key** (`GEMINI_API_KEY`) — or Vertex AI (`GOOGLE_GENAI_USE_VERTEXAI=true`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`) — for **Gemini 4 Hydrogen** (`gemini-4-hydrogen`) on structured slide OCR (`LOW` thinking; no `pdfplumber` fallback) and alignment (`LOW` thinking), plus **Gemini 4 Neon** (`gemini-4-neon`) on section Markdown notes (`LOW` thinking). *(Note: ensure your Gemini API billing tier / Google AI Studio plan has access to your configured Gemini models.)*

## Setup

### 1. Environment variables

Copy `.env.example` to `.env` and fill in your API keys (or use Bitwarden Secrets Manager below so API keys never sit in plaintext on disk):

```bash
cp .env.example .env
```

#### Optional: Bitwarden Secrets Manager (`bws`)

`backend/app/config.py` loads `.env` with `override=False`, so secrets injected by `bws run` automatically take precedence over `.env`.

1. Install the `bws` CLI:
   - **Windows:**
     ```powershell
     winget install -e --id Bitwarden.BWS
     ```
   - **macOS (Apple Silicon):**
     ```bash
     curl -fsSL "https://github.com/bitwarden/sdk-sm/releases/download/bws-v2.1.0/bws-aarch64-apple-darwin-2.1.0.zip" -o /tmp/bws.zip
     unzip -o /tmp/bws.zip -d /tmp/bws_extract
     install -m 755 /tmp/bws_extract/bws ~/.local/bin/bws
     rm -rf /tmp/bws.zip /tmp/bws_extract
     ```
   *(If your Bitwarden account is hosted in the EU region, run `bws config server-base https://vault.bitwarden.eu` once.)*
2. In Bitwarden Secrets Manager, create a project (e.g., `slidenoteLM`), add secrets named `GROQ_API_KEY` and `GEMINI_API_KEY`, and create a Machine Account with read access to that project.
3. Add the non-secret project UUID to `.env` as `BWS_PROJECT_ID=<YOUR_PROJECT_UUID>` (leave `GROQ_API_KEY`, `GEMINI_API_KEY`, and `BWS_ACCESS_TOKEN` out of `.env` — and do **not** save `BWS_ACCESS_TOKEN` in persistent OS environment variables or `~/.zshrc`).
4. Launch the backend:
   - **Windows (PowerShell):**
     ```powershell
     .\scripts\run-backend.ps1
     ```
     *(Use `.\scripts\run-backend.ps1 -SkipBws` to run directly from `.env` without `bws`.)*
   - **macOS / Linux:**
     ```bash
     ./scripts/run-backend.sh
     ```
     *(Use `./scripts/run-backend.sh --skip-bws` to run directly from `.env` without `bws`.)*
   Both scripts prompt for `BWS_ACCESS_TOKEN` with hidden input so the token is never written to disk or shell history.

### 2. Backend

```bash
python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r backend\requirements.txt
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -r backend/requirements.txt
  ```

### 3. Frontend

```bash
cd frontend
npm install
```

## Deploying to Railway

The repository includes a multi-stage [`Dockerfile`](./Dockerfile) and [`railway.json`](./railway.json) for single-container deployment: Vite builds `frontend/dist`, and FastAPI serves both the SPA and `/api/*` with `ffmpeg` and the Bitwarden Secrets Manager (`bws`) CLI installed, honoring Railway's `$PORT` and healthchecking `/api/health`.

1. **Create a Railway service** from this GitHub repo (Railway automatically detects `railway.json` and `Dockerfile`).
2. **Attach a Persistent Volume** mounted at `/data` so the SQLite database and generated Markdown notes survive redeploys, and set `DATA_DIR=/data` in Railway Variables.
3. **Configure secrets & environment variables** in Railway:
   - **Recommended — Bitwarden Secrets Manager (`bws`)** (keeps API keys and app password solely in Bitwarden):
     - `DATA_DIR=/data`
     - `BWS_PROJECT_ID=<your-slidenoteLM-project-uuid>` *(non-secret Bitwarden project UUID)*
     - `BWS_ACCESS_TOKEN=<machine-account-access-token>` *(scoped read-only to the `slidenoteLM` Bitwarden project)*
     - `PIPELINE_LLM_MODE=stub` *(or your configured LLM mode)*
     - Store `GROQ_API_KEY`, `GEMINI_API_KEY` *(or Vertex AI vars)*, and `APP_PASSWORD` *(plus optional `APP_SESSION_SECRET`)* solely in your Bitwarden `slidenoteLM` project; the container starts via `bws run --project-id "$BWS_PROJECT_ID"` and injects them into `uvicorn` at runtime. *(Setting `BWS_ACCESS_TOKEN` without `BWS_PROJECT_ID` fails startup loudly instead of running without secrets.)*
   - **Alternative — Direct Railway Variables** (no Bitwarden):
     - Omit `BWS_ACCESS_TOKEN` and the container launches `uvicorn` directly using Railway Variables:
       - `DATA_DIR=/data`
       - `APP_PASSWORD=<choose-a-strong-password>` *(enables the built-in login gate; leave unset locally to disable auth)*
       - `APP_SESSION_SECRET=` *(optional; when empty, session cookie signing derives a stable key from `APP_PASSWORD` so restarts keep sessions valid)*
       - `GROQ_API_KEY=<your-groq-key>`
       - `GEMINI_API_KEY=<your-gemini-key>` *(or Vertex AI vars)*
       - `PIPELINE_LLM_MODE=gemini` *(uses `gemini-4-hydrogen` for OCR/alignment and `gemini-4-neon` for notes; set `stub` for deterministic offline testing)*
4. **Custom domain with Cloudflare (important for large recordings):**
   - If you route a custom domain through Cloudflare, set the DNS record to **DNS only (grey cloud)** instead of Proxied (orange cloud). Cloudflare Free enforces a **100 MB** upload body limit that would reject larger lecture videos, whereas DNS-only lets uploads go straight to Railway.

## API Rate Limits

All `/api/*` endpoints use a built-in per-IP sliding-window rate limiter (emitting `X-RateLimit-*` and `Retry-After` headers), and outbound Groq Whisper / Google Gemini calls include configurable RPM pacing. Defaults (per 60s window) can be tuned or disabled (`0` or `RATE_LIMIT_ENABLED=false`) via environment variables documented in [`.env.example`](./.env.example):

- `POST /api/auth/login`: `10/min` (`RATE_LIMIT_AUTH_LOGIN_PER_MINUTE`)
- `/api/auth/*`: `60/min` (`RATE_LIMIT_AUTH_PER_MINUTE`)
- `POST /api/jobs`: `10/min` (`RATE_LIMIT_JOBS_CREATE_PER_MINUTE`)
- `GET /api/jobs/*` (status, preview, download): `120/min` (`RATE_LIMIT_JOBS_READ_PER_MINUTE`)
- `GET /api/health` & other `/api/*`: `120/min` (`RATE_LIMIT_HEALTH_PER_MINUTE`, `RATE_LIMIT_DEFAULT_PER_MINUTE`)
- Groq uses a 20 RPM limit. Gemini OCR uses 60 RPM and slide alignment and notes share a 90 RPM limit (capped overall by `GEMINI_COMBINED_RATE_LIMIT_RPM=120`).

Multiple queued lectures process concurrently across 4 multi-slot stage lanes (`audio_prep`: 2, `transcription`: 2, `ocr`: 3, `llm`: 3; up to 4 lectures in flight at once). Slide OCR runs alongside audio preparation and transcription, and alignment starts once both are ready.

Gemini drafts up to nine lecture sections at once. Each worker receives a slide outline and the previous four transcript segments for continuity. The final document follows lecture order. Short off-slide remarks between slides stay in the surrounding section with their own timestamp.

| Setting | Default |
| --- | ---: |
| `QUEUE_MAX_IN_FLIGHT_JOBS` | 4 |
| `QUEUE_LANE_AUDIO_PREP_CONCURRENCY` | 2 |
| `QUEUE_LANE_TRANSCRIPTION_CONCURRENCY` | 2 |
| `QUEUE_LANE_OCR_CONCURRENCY` | 3 |
| `QUEUE_LANE_LLM_CONCURRENCY` | 3 |
| `OCR_MAX_PAGES_PER_BATCH` | 8 |
| `OCR_PARALLEL_WORKERS` | 8 |
| `OCR_GLOBAL_MAX_CONCURRENT` | 16 |
| `OCR_RATE_LIMIT_RPM` | 60 |
| `LLM_NOTES_MAX_OUTPUT_TOKENS` | 49152 |
| `LLM_GLOBAL_MAX_CONCURRENT` | 24 |
| `LLM_RATE_LIMIT_RPM` | 90 |
| `GEMINI_COMBINED_RATE_LIMIT_RPM` | 120 |
| `LLM_NOTES_PARALLEL_WORKERS` | 9 |
| `NOTES_MAX_SLIDES_PER_SECTION` | 8 |
| `NOTES_MAX_SECTION_DURATION_SECONDS` | 900.0 |
| `NOTES_MAX_SECTION_TRANSCRIPT_CHARS` | 14000 |
| `NOTES_INLINE_OFF_SLIDE_MAX_SECONDS` | 35.0 |
| `NOTES_INLINE_OFF_SLIDE_MAX_CHARS` | 300 |


## Status

The app includes a persistent lecture queue, parallel transcription and slide OCR, Gemini alignment and Markdown generation, a React web interface, and an Electron desktop wrapper. Optional password authentication and Railway deployment are supported. Automated tests cover the backend and frontend; they do not prove source fidelity for every lecture. The development checklists in [PLAN.md](./PLAN.md) include a procedure for comparing generated notes against speech-only details in the original recording.
