# Render Backend Deployment Audit — 2026-12-31

## 1. Executive Summary

The Render restart loop had one code-level root cause and one
external-configuration cause:

- **Code (fixed):** `scripts/fetch_word_bundle.sh` exited non-zero on any
  download failure (its own header promised the server would still
  start). Render's `&&` start command therefore never reached uvicorn:
  bundle 404 → exit 1 → restart → 404 forever. Both fetch scripts now
  reject bad bundles loudly but exit 0, matching their documented
  contract; the backend starts and honestly reports the missing
  capability (word mode falls back to the small baked-in demo model,
  the gated sentence model reports unavailable).
- **External (needs manual verification):** the word-bundle download
  returned **404**. The Hugging Face repo
  `therandomuser03/signsage_word_bundle` was probed unauthenticated
  from this machine: the API returns **401** ("Invalid username or
  password"), which proves the repo **exists and is private** — a
  nonexistent repo returns 404. So the 404 at download time means the
  configured URL's commit/filename does not match the repo contents,
  or the token Render presented could not read it (HF answers 404 for
  private paths it will not disclose). The exact file/commit cannot be
  verified without credentials, which were not requested or used.
  §14 gives the exact checklist.

Secondary fixes: SIGNSAGE_WORD_MODEL_DIR now points at writable `/tmp`
in `render.yaml` (the `/models/...` path fails for the non-root
container user — confirmed mechanism, and the main-bundle dir had the
same latent problem, also moved to `/tmp`); the frontend's
`video_width`/`video_height` were being silently dropped by the
backend (aspect now forwarded to the FDMSE adapter on both word
routes); `.dockerignore` now excludes local captures/datasets so local
builds don't upload them.

Local test results: 469 backend tests pass (same 19 pre-existing
failures as before this change: 17 missing-`jiwer`, 2 vocabulary-drift
expectations); 11 new tests pass. **This does not prove the Render
deployment works** — deployment remains unverified until the HF
configuration in §14 is confirmed and the service is redeployed.

## 2. Root Cause Analysis

### Confirmed

| # | Issue | Evidence | Affected | Severity | Resolution |
|---|---|---|---|---|---|
| 1 | Word-bundle download failure killed startup | Script raised `SystemExit(message)` (= exit 1) on HTTP error/checksum/zip problems, contradicting its header contract; `render.yaml` chains with `&&`. Log: 404 → "Exited with status 1" loop | `backend/scripts/fetch_word_bundle.sh`, `render.yaml`, `backend/scripts/fetch_bundle.sh` (same pattern) | Critical | Both scripts: ERROR log, reject bundle, exit 0 (§7) |
| 2 | Destination dir default mismatch | Script default `/tmp/word_model`; `docs/DEPLOYMENT.md` claimed default `/srv/word_model`; resolver never checks `/tmp/word_model` unless `SIGNSAGE_WORD_MODEL_DIR` is set absolute. `/models/...` paths are unwritable by uid 10001 on a root-owned disk mount (`mkdir` fails → exit≠0 under `set -e` → same death loop) | `fetch_word_bundle.sh`, `docs/DEPLOYMENT.md`, `render.yaml` | High | `render.yaml` sets both bundle dirs under `/tmp`; scripts treat unwritable DEST as ERROR+exit 0; doc fixed |
| 3 | `video_width`/`video_height` dropped | Frontend sends them (`TranslatePage.tsx:873,1168`); backend routes never read them; `adapter.classify(landmarks)` called without aspect → always assumed 16:9 (`aspect_source="assumed"`) | `backend/app/api/routes/word_translation.py`, `backend/app/ml/word_sequence.py` | Medium (accuracy) | `_payload_aspect()` + plumbing (§7) |
| 4 | Partial extraction possible | Old scripts extracted directly into DEST, then checked entries; a bad bundle left debris in DEST | both fetch scripts | Medium | Extract to `DEST.staging`, verify required entries, then move into DEST; staging removed on any failure |

### Confirmed external condition (not a code bug)

| Issue | Evidence | Resolution |
|---|---|---|
| Word bundle URL returns 404 | Render log; repo probe: unauthenticated HF API → 401 proves repo exists+private; file/commit/token correctness unverifiable without credentials | Improved script diagnostics (404 message enumerates URL/commit/filename/token checks); manual steps §14 |

### Contributing factors

- `SIGNSAGE_BUNDLE_URL` unset on Render (main bundle): expected —
  declared `sync: false` in `render.yaml`, set manually in dashboard.
  Its absence is non-fatal by design (see §5).
- Unbounded dependency ranges (`fastapi>=0.110`, `torch>=2.0`, … in
  `pyproject.toml`): fresh builds drift to newest releases (the log's
  FastAPI 0.170.8 / torch 2.16 / mediapipe 1.5.0). Reproducibility
  risk, not the crash cause. Not changed (no evidence-based pin chosen).
- Log packages (`transformers`, `groq`) are absent from the Docker
  image's `pyproject.toml` deps but present in the deploy log, which
  is inconsistent with `backend/Dockerfile` (`pip install .`). Either
  the live service was built differently (e.g. from
  `requirements.txt`) or transitive deps changed. The app only needs
  `transformers` lazily for the experimental ISLiM endpoint (errors
  gracefully) and does not import the `groq` SDK (uses httpx), so this
  is not startup-fatal either way. Flagged for the maintainer to
  confirm in the Render dashboard which service definition is live.

### Unresolved suspicions

- Whether Render's git clone pulls Git LFS objects for
  `backend/word_model/model.pt` (baked-in demo model). If not, the
  image contains a 130-byte pointer file and word mode loads the demo
  model unsuccessfully → capabilities report
  `model_load_failed`. After this change that failure is visible in
  logs/capabilities instead of a crash loop. Verify in Render build
  logs or by checking the file in a shell (§14).
- Python "3.14" in the deploy log: the repo pins `python:3.11-slim`
  (Dockerfile) and `requires-python >=3.11`. The 3.14 inference is not
  supported by repository evidence; if the live service is a native
  Python service (not the Docker blueprint), its runtime is set in the
  dashboard. All listed packages installed successfully, so no
  incompatibility was observed in the log.

## 3. Original Backend Architecture

Startup chain (Render, `render.yaml`):

```
startCommand: bash scripts/fetch_bundle.sh && bash scripts/fetch_word_bundle.sh && exec uvicorn app.main:app --port $PORT
```

- `fetch_bundle.sh` → downloads `SIGNSAGE_BUNDLE_URL` to
  `SIGNSAGE_MODEL_BUNDLE_DIR` (default `/models/signsage_deployment_bundle`),
  verifies SHA-256 if set, extracts, checks
  `sign_to_text_deployment.json`, `landmark_contract.json`,
  `checkpoint/`, `tokenizer/`. Unset URL → warn, exit 0. Any download
  failure → exit 1.
- `fetch_word_bundle.sh` → same pattern for `SIGNSAGE_WORD_BUNDLE_URL`
  → `SIGNSAGE_WORD_MODEL_DIR` (default `/tmp/word_model`), required
  files `model.pt`, `model_config.json`, `preprocessing.json`,
  `labels.json`, `metrics.json`. Differences vs main bundle: different
  env vars, default path, and required entries — otherwise identical
  engine (token only to `huggingface.co` over HTTPS, stripped on
  cross-host redirects, 300 s timeout, tmp-file cleanup on failure).
- App: `app/main.py` lifespan only warms the Sign→Text pipeline when
  promoted/dev-flagged (logs, never fatal). Word model loads lazily +
  via an `@router.on_event("startup")` hook in `word_translation.py`
  (also never fatal). Model discovery:
  main bundle via `resolve_bundle_dir()` (`model_storage.py`);
  word model via `resolve_word_model_dir()` (absolute env if exists →
  `<backend>/word_model` → `<repo>/models/word_v3` → cwd fallback).
  `WordClassifierAdapter.load()` dispatches to `FDMSEWordAdapter`
  when `preprocessing.json` exists, else the `meta.json` word_v3 path.
- Health (`GET /api/v1/health`): reports main-bundle presence +
  `word_recognition_enabled` = the settings flag only (not load state).
  Capabilities (`GET /api/v1/capabilities`): actually loads the word
  adapter and reports real version/vocab/threshold or
  `model_load_failed: …`.

## 4. Environment Variable Audit

| Variable | Purpose | Required? | Read by | Expected configuration |
|---|---|---|---|---|
| `SIGNSAGE_BUNDLE_URL` | Main bundle zip URL | No (gated feature) | `fetch_bundle.sh` | Pinned `resolve/<commit>/<file>?download=true` URL, set in Render dashboard |
| `SIGNSAGE_BUNDLE_SHA256` | Main bundle integrity | If URL set | `fetch_bundle.sh` | SHA-256 of the zip; mismatch → bundle rejected |
| `SIGNSAGE_MODEL_BUNDLE_DIR` | Main bundle on disk | If URL set | `fetch_bundle.sh`, `config.py: model_bundle_dir`, Dockerfile ENV | `/tmp/signsage_deployment_bundle` (render.yaml) |
| `SIGNSAGE_MODEL_PROMOTED` | Promotion gate | No (default false) | `config.py`, lifespan, capabilities | `"false"` on Render — keep |
| `SIGNSAGE_HF_TOKEN` (fallback `HF_TOKEN`) | HF read auth (private repos) | If bundle repo private | both fetch scripts | Read-only token for an account that can read the repo; sent only to `huggingface.co` |
| `SIGNSAGE_WORD_BUNDLE_URL` | Word bundle zip URL | No (fallback demo model exists) | `fetch_word_bundle.sh` | Pinned resolve URL with exact filename `word_bundle_aug_v1_final_e2dd975a_a3c1959d.zip` |
| `SIGNSAGE_WORD_BUNDLE_SHA256` | Word bundle integrity | If URL set | `fetch_word_bundle.sh` | Expected `1677788f…18cd89` for the aug_v1 zip (verify against uploaded file) |
| `SIGNSAGE_WORD_MODEL_DIR` | Word bundle on disk | If URL set | `fetch_word_bundle.sh`, `config.py: word_model_dir`, resolver | `/tmp/word_model` (render.yaml, writable) |
| `SIGNSAGE_WORD_MODE_ENABLED` | Word endpoints on/off | No (default true) | `config.py`, routes, capabilities | `"true"` |
| `SIGNSAGE_WORD_DEFAULT_ASPECT` | Aspect fallback | No | `fdmse_word_adapter.py` | Unset (16:9) |
| `SIGNSAGE_DEVICE` | torch device | No | config/adapters | `cpu` |
| `SIGNSAGE_LOG_LEVEL` | Logging | No | `main.py` | `INFO` |
| `SIGNSAGE_CORS_ORIGINS` | CORS origins | No | `config.py`, `main.py` | `["https://signsage.vercel.app"]` |
| `SIGNSAGE_SUPABASE_URL` / `…_PUBLISHABLE_KEY` | Auth/history | No (guest mode works) | config, services | Dashboard secrets |
| `SIGNSAGE_GROQ_API_KEY` / `…_TTS_API_KEY` | LLM/TTS | No | services (httpx) | Dashboard secrets |
| `SIGNSAGE_TTS_PROVIDER`, `SIGNSAGE_GROQ_TTS_VOICE` | TTS selection | No | config, tts service | `auto` / `hannah` |
| `FORWARDED_ALLOW_IPS` | Proxy trust for rate limits | Render | uvicorn (`--forwarded-allow-ips`) | `"*"` in render.yaml |
| `PORT` | Listen port | Render-injected | uvicorn start command | `$PORT` (never hardcode) |

Full settings list: `backend/app/core/config.py`; templates:
`backend/.env.example`, `frontend/.env.example`. No secret values are
recorded here.

## 5. Main Model Bundle Findings

Lifecycle: dashboard URL+SHA → `fetch_bundle.sh` download (HF token if
private) → SHA check → zip check → extract → required-entry check →
`resolve_bundle_dir()` at request/lifespan time.

- It is the Sign→Text sentence bundle (checkpoint + tokenizer +
  contracts). Its only trained run failed the promotion gate
  (WER 1.0046, collapse; research run 352868924), so
  `SIGNSAGE_MODEL_PROMOTED=false` keeps it unserved regardless of
  presence; lifespan does not load it; translation endpoints refuse
  with `MODEL_UNAVAILABLE`; health reports `model_bundle_found=false`.
- Unset `SIGNSAGE_BUNDLE_URL` in the log is therefore the expected
  no-op state, not a crash cause. The bundle is **optional at
  startup** by design; what was wrong is only that a *failed download*
  (when configured) also killed startup — now fixed like the word bundle.
- Independent lifecycle from the word bundle: separate URL/SHA/token
  use, separate directory, separate loader. Nothing in the main-bundle
  path was changed except failure policy and the `/tmp` default
  (previous `/models/...` default unwritable by uid 10001 on a
  root-owned mount — same mechanism the user hit for the word dir).
- Runtime asset note: `backend/data/isl/mediapipe/*.task` (13 MB) **is**
  required by the video-upload pipeline (`video_pipeline.py`) and
  stays in the build context; only `data/isl/videos/` (38 MB) was
  excluded.

## 6. Word Model Bundle Findings

Pipeline: `SIGNSAGE_WORD_BUNDLE_URL` → HTTPS GET (Bearer token only
for `huggingface.co`, stripped on cross-host redirect) → stream to
`<DEST>/word_bundle.download` → optional SHA-256 → `is_zipfile` →
extract to staging → required-entry check → move into DEST →
`resolve_word_model_dir()` (env absolute path wins if it exists) →
`WordClassifierAdapter.load()` → `FDMSEWordAdapter` (dispatched by
`preprocessing.json`) → capabilities/health reporting.

- **Download/auth:** token name in scripts matches render.yaml
  (`SIGNSAGE_HF_TOKEN`, fallback `HF_TOKEN`). 401/403 handling now
  distinguishes "no token" vs "token rejected"; 404 message now lists
  the three checks (pinned URL form, commit+filename existence,
  private-repo token). Repo existence/privacy confirmed by probe
  (401 unauthenticated). Cannot confirm the aug zip filename/commit
  inside the repo without credentials — manual step §14.
- **Integrity:** SHA-256 verified when configured; mismatch rejects
  before extraction; partial downloads deleted; staging extraction
  prevents partial installs. Expected aug SHA from the task:
  `1677788f990e39a0813ef02a249606d095c398565c894a1ae33853b69718cd89`
  (unchanged). Note the repo-local `bundle.zip` is a *different*
  export (SHA `2a45e3f3…`, same aug metrics 88.0%/91.0%, weights
  digest `dd68c18c…` = currently documented deployed version) — do
  not reuse its SHA for the HF file.
- **Storage:** `/tmp/word_model` chosen. Trade-off: ephemeral —
  re-downloaded (~6 MB) on each fresh instance/deploy; survives
  in-instance restarts only if the same container filesystem is
  reused. Permanent disk under `/models` is not writable by the
  non-root user, and no paid disk was added. If download-on-start
  latency ever matters, the fix is a writable mountpoint owned by
  uid 10001, not a path change.
- **Loading (verified locally):** the aug-format bundle loads through
  the real adapter — `FDMSEWordAdapter`, version
  `fdmse-isl-2002w-v4-<model.pt-sha8>`, 2,002 labels, threshold from
  `metrics.json` (0.59 in the local export), `sign_features_v4`
  contract enforced (pose face points, feature shape, standardisation
  vectors). Successful download ≠ loaded is handled: load failure is
  logged ERROR at startup and capabilities returns
  `word_recognition_enabled=false` + reason; the baked-in demo model
  is used only when the resolved dir is the demo's (resolver falls
  back with a warning when the env path does not exist).

## 7. Startup Architecture Changes

Policy (both bundles): **not configured** → warn, exit 0.
**Download/checksum/archive/destination failure** → loud ERROR with
actionable guidance, bundle rejected (nothing installed), exit 0.
**Complete bundle already on disk** → skip. The `&&` chain in
`render.yaml` is now safe: scripts only exit non-zero on genuine
script errors (e.g. python missing), and the server always reaches
uvicorn. Capabilities/health therefore tell the truth: word version
reported is the actually-loaded model's (demo `word_v3_8w_s123` vs
FDMSE `fdmse-isl-2002w-v4-…`), never a claimed-but-missing bundle.

Other changes:

- `video_width`/`video_height` plumbing: routes derive aspect →
  `/word` passes it to adapters with `supports_aspect` (FDMSE only);
  `/sentence` threads it through `WordSequencePipeline.transcribe()`.
  Missing/invalid dimensions fall back to the adapter's assumed
  aspect (backward compatible). The WebSocket path does not send
  dimensions today and is unchanged.
- `.dockerignore`: excludes `data/isl/videos`, `captures_*`,
  `debug_captures`, `*.egg-info`, nested `__pycache__` (local contexts
  previously shipped ~90 MB+ of captures/videos).

## 8. Files Changed

| Path | Reason | Nature |
|---|---|---|
| `backend/scripts/fetch_word_bundle.sh` | Exit-1-on-failure killed startup; direct extraction could leave partial installs; 404 diagnostics poor | Rewritten failure policy; staging extraction; unwritable-DEST handling; 401/403/404 guidance |
| `backend/scripts/fetch_bundle.sh` | Same defects (latent: URL currently unset) | Same treatment, main-bundle entries |
| `render.yaml` | Word/main dirs unwritable or unset; disk mount unusable by non-root user | Both bundle dirs → `/tmp/...`; disk block removed; policy comment |
| `backend/Dockerfile` | Default main-bundle dir matched render /tmp | ENV default → `/tmp/signsage_deployment_bundle` |
| `backend/.dockerignore` | Local captures/videos in build context | Added exclusions (runtime `.task` assets kept) |
| `backend/app/api/routes/word_translation.py` | Client aspect dropped | `_payload_aspect()`; forward aspect on `/word`, `/sentence` |
| `backend/app/ml/word_sequence.py` | Pipeline couldn't forward aspect | `transcribe(aspect=)`, window classify gating |
| `backend/app/ml/fdmse_word_adapter.py` | — | `supports_aspect = True` flag |
| `backend/app/ml/word_classifier_adapter.py` | — | `supports_aspect = False` flag |
| `backend/tests/unit/test_fetch_bundle_scripts.py` | §11 script tests (mocked HTTP) | New: 8 tests |
| `backend/tests/integration/test_word_routes_api.py` | Aspect regression coverage | +3 tests |
| `docs/DEPLOYMENT.md` | Wrong documented defaults (`/srv/word_model`, `/models/...`) | Corrected to `/tmp` writable paths |
| `docs/RENDER_BACKEND_DEPLOYMENT_AUDIT.md` | Mandatory report | New (this file) |
| `CHANGELOG.md` | Project rule: changelog with behaviour changes | Entry added |

## 9. Dependency Changes

None. No packages added, removed, or repinned.

Audit notes (no action taken without evidence): the Docker image
(3.11-slim, `pip install .` from `pyproject.toml`) lacks
`transformers` (used only lazily by the experimental ISLiM endpoint,
which fails gracefully) and the `groq` SDK (unused; services call
Groq over httpx). `requirements.txt` (local dev) includes both.
Ranges are unbounded above, so builds drift — pinning was not done
blindly; if reproducibility becomes a problem, generate a lockfile
from a known-good build instead of guessing pins.

## 10. Deployment Configuration

Final intended Render state (blueprint `render.yaml`, runtime
`docker`, `dockerfilePath ./backend/Dockerfile`, context `./backend`,
health check `/api/v1/health`, listen `0.0.0.0:$PORT`):

- Start: `bash scripts/fetch_bundle.sh && bash scripts/fetch_word_bundle.sh && exec uvicorn app.main:app --host 0.0.0.0 --port $PORT`
  (safe now: fetch scripts exit 0 on bundle problems).
- Set in dashboard (values, never in git): `SIGNSAGE_WORD_BUNDLE_URL`,
  `SIGNSAGE_WORD_BUNDLE_SHA256`, `SIGNSAGE_HF_TOKEN`; main-bundle trio
  only if/when a promoted bundle exists.
- In `render.yaml`: `SIGNSAGE_WORD_MODEL_DIR=/tmp/word_model`,
  `SIGNSAGE_MODEL_BUNDLE_DIR=/tmp/signsage_deployment_bundle`,
  `SIGNSAGE_MODEL_PROMOTED=false`, `SIGNSAGE_WORD_MODE_ENABLED=true`,
  CORS, device, log level, proxy trust.
- No persistent disk (removed; bundles re-download to `/tmp`).

## 11. Build Size Analysis

The 2.1 GiB upload is the built **image**, not the source context:
tracked `backend/` source is ~3.6 MB (plus LFS objects). Image bulk
is installed wheels — CPU torch + MKL (~800 MB installed), mediapipe,
opencv, sentencepiece, piper-tts + onnxruntime, transformers if the
live service used `requirements.txt`, plus the ~60 MB Piper voice
baked at build time. Local-only bulk that **was** leaking into local
build contexts (`backend/.venv` 1.8 GB was already dockerignored;
`captures_replay` 41 MB, `data/isl/videos` 38 MB,
`debug_captures` 3.6 MB, egg-info, nested `__pycache__`) is now
excluded. On a fresh Render clone most of that is absent anyway;
no runtime assets were excluded (word demo model, mediapipe `.task`
files, scripts, app package data all still copied).

## 12. Test Results

Run locally with `backend/.venv` (Python 3.15, torch CPU):

| Suite | Result |
|---|---|
| New: `tests/unit/test_fetch_bundle_scripts.py` (loopback HTTP mock: good+SHA, SHA mismatch, 404, missing entries, unwritable DEST, unset URL; main bundle good + 404) | **8 passed** |
| New aspect tests (`test_payload_aspect_parsing`, route forwarding, pipeline forwarding) | **3 passed** |
| `tests/integration/test_word_routes_api.py` (incl. above) | 22 passed |
| Full backend suite (excluding 2 files below) | **469 passed, 2 skipped, 19 failed** |
| Pre-existing failures (unchanged by this work) | 17× `test_evaluation_metrics` (`jiwer` not installed — research-only dep); `test_avatar_gloss_service` gloss drift; `test_api_auth_history` vocab size 17≠14 |
| `test_checkpoint_best_state.py`, `test_training_path_probe.py` | Collection blocked by missing `pandas` (research-only dep via `research/experiments/train_sign_to_text.py`) — pre-existing |
| Local aug bundle load check (`WordClassifierAdapter.load` on extracted repo `bundle.zip`) | Loads as FDMSEWordAdapter, 2002 labels, threshold 0.59 |
| HF repo probe (unauthenticated) | Repo exists + private (401) |
| Frontend tests | Not re-run (no frontend change in this task); last run 80/80 |
| Live Render deployment | **Not performed / not claimed** |

## 13. Remaining Issues

Requires manual confirmation/action outside this repo:

1. **HF bundle coordinates:** confirm in the repo (with a token):
   filename exactly `word_bundle_aug_v1_final_e2dd975a_a3c1959d.zip`,
   its commit SHA, and that the SHA-256 of the uploaded file equals
   `1677788f…18cd89`. Then set the three dashboard vars (§14).
2. **Token:** `SIGNSAGE_HF_TOKEN` must exist in Render with read
   access to `therandomuser03/signsage_word_bundle`. (Related but
   separate: `SIGNSAGE_BUNDLE_URL` for the main bundle is unset —
   intentional while the sentence model is unpromoted.)
3. **Live service definition:** confirm in the dashboard whether the
   service actually runs the Docker blueprint (log packages suggest
   `requirements.txt`/native env). If native Python, port §10's env
   and start command there (runtime version per dashboard).
4. **Git LFS in Docker build:** verify `word_model/model.pt` inside
   the image is the real 77 KB file, not an LFS pointer.
5. `pandas`/`jiwer` missing from the backend venv blocks 3 research-
   coupled test files (pre-existing; add a research requirements file
   if those tests should run everywhere).
6. Health endpoint's `word_recognition_enabled` reflects only the
   settings flag; capabilities is the truthful signal. Left unchanged
   to avoid breaking the existing contract.

## 14. Deployment Instructions

1. **Verify the HF file** (locally, with your token — never paste it
   into logs/chat):
   `curl -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/models/therandomuser03/signsage_word_bundle`
   → note the commit SHA (`sha`) and confirm the file
   `word_bundle_aug_v1_final_e2dd975a_a3c1959d.zip` is listed.
   Download it once and check `sha256sum` ==
   `1677788f990e39a0813ef02a249606d095c398565c894a1ae33853b69718cd89`;
   if it differs, update `SIGNSAGE_WORD_BUNDLE_SHA256` to the
   *uploaded file's* actual SHA (do not force this report's value).
2. **Render dashboard → signsage-backend → Environment:** set
   - `SIGNSAGE_WORD_BUNDLE_URL=https://huggingface.co/therandomuser03/signsage_word_bundle/resolve/<COMMIT_SHA>/word_bundle_aug_v1_final_e2dd975a_a3c1959d.zip?download=true`
   - `SIGNSAGE_WORD_BUNDLE_SHA256=<verified SHA>`
   - `SIGNSAGE_HF_TOKEN=<read token>`
   - Confirm `SIGNSAGE_WORD_MODEL_DIR=/tmp/word_model` (from blueprint)
     and the service type/runtime matches §10/§13.3.
3. **Commit & push** these changes (maintainer action; not done here)
   → Render auto-deploys (or Manual Deploy).
4. **Verify in deploy logs:** `[WORD_MODEL] checksum OK.` +
   `[WORD_MODEL] bundle ready at /tmp/word_model`, then uvicorn start.
   Even if the bundle step fails, the server now starts — check
   `GET /api/v1/capabilities`: expect `word_recognition_enabled=true`,
   `word_recognition_model_version=fdmse-isl-2002w-v4-<first8-of-model.pt-sha>`,
   vocabulary size 2002.
5. Frontend: no change needed; it already sends video dimensions.

## 15. Rollback Instructions

- **Code:** changes are uncommitted in the working tree (previous
  restructure also staged). Discard with
  `git restore backend/scripts/ render.yaml backend/Dockerfile backend/.dockerignore backend/app docs/DEPLOYMENT.md`
  and remove the two new test files + this report; or, after a future
  commit, `git revert <commit>`. Scripts remain backward compatible:
  old behaviour can also be restored by keeping scripts and only
  reverting `render.yaml`.
- **Config:** previous working values were
  `SIGNSAGE_WORD_MODEL_DIR=/models/word_aug_v1_e2dd975a` (broken —
  unwritable) — rolling back config alone reintroduces the loop;
  instead unset `SIGNSAGE_WORD_BUNDLE_URL` to disable the download
  (server starts, demo word model serves) while fixing HF coordinates.
- **Disk:** the removed `/models` persistent disk can be re-added in
  the dashboard/`render.yaml` if a future bundle needs persistence;
  ensure its mountpoint is writable by uid 10001 before pointing
  bundle dirs at it.
