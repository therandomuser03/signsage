# Project Structure Audit and Change Log — 2026-12-31

## 1. Executive Summary

SignSage had grown organically: the application (`backend/`, `frontend/`)
and its documentation were in good shape, but around them several
generations of research work sat in ambiguous places — a finished training
notebook at the repository root, a historical `outputs/` folder (including
~295 MB of checkpoints from the failed sentence-translation model) beside
the application code, two divergent generations of the same documents in
both the root and `docs/`, one tracked generated test artifact, a broken
`.gitignore` line plus an unanchored `archive/` pattern that silently
blocked `research/archive/` from Git, and nine test/script files with
hardcoded `/mnt/...` paths that already failed to collect on this machine
(the checkout lives at `/mnt/Drive-D/...`, the paths said `/mnt/D/...`).

Objective: reorganise only what was misplaced or duplicated, preserve
every resource (nothing of substance deleted), fix paths that break on
another laptop, and change no application, model, API, or deployment
behaviour. Documentation was updated where the layout changed. This file
records exactly what was done.

## 2. Initial Repository Inventory

State before any change: branch `dev` (tracking `origin/dev`), clean
working tree, HEAD `bf0571c` ("add 06 notebook"). 779 tracked files.
Largest on-disk areas: `FDMSE-ISL.zip` (30 GB, untracked/ignored),
`staging_kaggle_results/` (15 GB, ignored), `research/` (19 GB),
`backend/` (2.0 GB, mostly `.venv`), `frontend/` (452 MB, mostly
`node_modules/`), `outputs/` (296 MB), `graphify-out/` (19 MB, ignored).

Original root layout (tracked files by top-level directory):

```text
signsage/
├── AGENTS.md CHANGELOG.md CONTRIBUTING.md CREDITS.md README.md SECURITY.md TASKS.md
├── LICENSE render.yaml start.sh .gitignore .gitattributes
├── SignSage_06_FINAL_Complete.ipynb        <- final FDMSE notebook, at root
├── backend/      (189 tracked) FastAPI app, tests, scripts, model bundles
├── frontend/     (158 tracked) React/Vite app
├── research/     (352 tracked) notebooks, experiments, training, track_b, …
├── docs/         (16 tracked)  PRD, ARCHITECTURE, MODELS_AND_DATA, … + copies of root docs
├── models/       (8 tracked)   word_v3/, iSign_t5_small_motion/
├── outputs/      (18 tracked)  historical reports + sentence-model checkpoints
├── data/         (12 tracked)  landmarks/*.npy, manifests/subset6.csv (+ ignored videos/)
├── tools/        (13 tracked)  avatar sign-clip authoring scripts + signlib/
├── graphify-out/ (ignored)     generated knowledge-graph cache
├── bundle.zip    (5.5 MB, ignored) word-model bundle for Render
└── FDMSE-ISL.zip (30 GB, ignored) dataset archive
```

## 3. Audit Findings

1. **Root notebook misplaced.** `SignSage_06_FINAL_Complete.ipynb` — the
   final FDMSE-ISL word-model notebook (24 cells, "Notebook 06 — FINAL")
   — sat at the root while notebooks 01–04 live in `research/FDMSE/`.
   Nothing referenced it by path.
2. **Historical outputs mixed with the app root.** `outputs/` held dated
   audit/validation reports, UIDs, a tokenizer, and two `.pt` checkpoints
   (`signsage_transformer_full*.pt`, the sentence model whose gate failed:
   WER 1.0046, see TASKS.md). Only files inside `outputs/` referenced
   these paths; backend tests use bundle-relative fake paths, not
   `outputs/`.
3. **Duplicated documentation.** `docs/AGENTS.md`, `docs/CONTRIBUTING.md`
   and `docs/CREDITS.md` were byte-identical to the root files (md5
   verified). `docs/CHANGELOG.md` and `docs/SECURITY.md` were older,
   divergent copies — root is canonical (root CHANGELOG has newer
   entries; root SECURITY documents the video-upload exception). Two
   copies of the agent/security instructions invite editing the wrong one.
   `docs/README.md` (the docs index) already links to the root files.
4. **`.gitignore` defects.** (a) `archive/` unanchored matched
   `research/archive/` at any depth, so `research/archive/README.md` and
   `research/archive/train_isl_sign_to_text.ipynb` existed on disk but
   could never be tracked. (b) Line
   `backend/pyproject.toml.lock* 2>/dev/null || true` contained a stray
   shell fragment. (c) `graphify-out/` was listed twice.
5. **Tracked generated artifact.** `frontend/test-results/.last-run.json`
   (Playwright output) was committed; the directory was not ignored.
6. **Machine-specific absolute paths.** Nine files under `backend/tests/`
   and `backend/scripts/` hardcoded `/mnt/D/Codes/signsage/...` or
   `/mnt/Drive-D/Codes/signsage/...`. Verified impact: the three
   `backend/tests/unit/ml/` files importing research code failed at
   collection on this machine (`ModuleNotFoundError`, paths do not
   exist). Fifteen historical one-off scripts under `research/` have the
   same defect (left untouched; see §10).
7. **Stale doc reference.** `docs/SIGN_ANIMATION.md` claimed the root
   `tools/` scripts might be missing and pointed at
   `tools/render_verification.mjs`, which actually lives in
   `frontend/tools/`.
8. **Undocumented local-only assets.** `FDMSE-ISL.zip`,
   `bundle.zip`, `staging_kaggle_results/`, `graphify-out/` and
   `data/videos/` are required or useful locally but were not explained
   in the README layout. `start.sh` silently requires a desktop terminal
   emulator (headless alternative undocumented).

Everything else inspected — backend/frontend structure, `tools/` (avatar
authoring, referenced from `docs/SIGN_ANIMATION.md`), the two different
`SignSage_01_FDMSE_Extraction_v2.ipynb` versions (`research/` vs
`research/FDMSE/`, different md5, both preserved), `models/`,
`backend/models/*`, `backend/word_model/`, `staging_kaggle_results/` —
was correctly placed and left alone.

## 4. Final Directory Structure

```text
signsage/
├── AGENTS.md CHANGELOG.md CONTRIBUTING.md CREDITS.md README.md SECURITY.md TASKS.md
├── LICENSE render.yaml start.sh .gitignore .gitattributes
├── backend/      FastAPI inference server (+ tests/, scripts/, models/ bundles)
├── frontend/     React + Vite app (+ tools/ render checks, e2e/)
├── research/     Notebooks/experiments (never serving code)
│   ├── FDMSE/    Notebooks 01–06 incl. SignSage_06_FINAL_Complete.ipynb
│   ├── archive/  Historical material, preserved for reference
│   │   ├── outputs/      former root outputs/ (reports, checkpoints, tokenizer)
│   │   └── docs-stale/   superseded docs/CHANGELOG.md + docs/SECURITY.md copies
│   └── …         experiments, evaluation, track_b, training, image_classification, …
├── docs/         PRD, ARCHITECTURE, MODELS_AND_DATA, DESIGN_SYSTEM, CODE_STYLE,
│                 TESTING, DEPLOYMENT, SIGN_ANIMATION, README (index), assets/
├── models/       word_v3/ (serving fallback), iSign_t5_small_motion/
├── data/         landmarks/, manifests/ (videos/ private + gitignored)
├── tools/        Avatar sign-clip authoring/verification scripts + signlib/
├── graphify-out/ LOCAL ONLY — generated cache, gitignored
├── staging_kaggle_results/ LOCAL ONLY — Kaggle run outputs, gitignored
├── bundle.zip    LOCAL ONLY — word-model bundle for Render (see DEPLOYMENT.md)
└── FDMSE-ISL.zip LOCAL ONLY — dataset archive, never commit (see CREDITS.md)
```

## 5. Detailed Change Log

### Moved (21 files, `git mv`, contents unchanged)

| Original | New |
|---|---|
| `SignSage_06_FINAL_Complete.ipynb` | `research/FDMSE/SignSage_06_FINAL_Complete.ipynb` |
| `outputs/*` (18 files: reports, `train/val/test_uids.json`, `tokenizer_fingerprint.json`, `translation/tokenizer/signsage_en_sp.*`, `checkpoint_reload_verified/signsage_transformer_full*.pt` + summaries) | `research/archive/outputs/*` |
| `docs/CHANGELOG.md` | `research/archive/docs-stale/CHANGELOG.md` |
| `docs/SECURITY.md` | `research/archive/docs-stale/SECURITY.md` |

### Removed (4 files — all recoverable from Git history, see §11)

| File | Justification |
|---|---|
| `docs/AGENTS.md` | Byte-identical to root `AGENTS.md` (md5 `bc241907…`) |
| `docs/CONTRIBUTING.md` | Byte-identical to root `CONTRIBUTING.md` (md5 `d935b18d…`) |
| `docs/CREDITS.md` | Byte-identical to root `CREDITS.md` (md5 `7eb1e964…`) |
| `frontend/test-results/.last-run.json` | Generated Playwright artifact; directory now ignored |

No other file was deleted. In particular: no datasets, models,
checkpoints, notebooks, experiments, or historical reports were removed;
the two divergent doc copies were archived, not deleted (§6).

### Created / newly tracked (2 files + this report)

- `research/archive/README.md` and `research/archive/train_isl_sign_to_text.ipynb`
  — pre-existing files (Nov 2026) that the buggy unanchored `archive/`
  gitignore pattern had silently excluded from Git; now tracked after
  anchoring the pattern. Contents unchanged.
- `docs/PROJECT_STRUCTURE_AUDIT_AND_CHANGELOG.md` — this report.
- `research/archive/docs-stale/` — new directory holding the archived docs.

### Modified (14 files)

| File | Change |
|---|---|
| `.gitignore` | `archive/` → anchored `/archive/` (and `_cleanup_quarantine/` → `/_cleanup_quarantine/`) so `research/archive/` is trackable; removed stray ` 2>/dev/null \|\| true` shell fragment from the lockfile pattern; removed duplicate `graphify-out/` entry |
| `frontend/.gitignore` | Added `test-results/` |
| `backend/tests/integration/test_isolated_words_api.py` | Default isl_bundle path resolved relative to repo (`parents[2]/models/isl_bundle`) |
| `backend/tests/integration/test_rate_limiting.py` | Default word_v3 path relative (`parents[3]/models/word_v3`) |
| `backend/tests/integration/test_sentence_route_api.py` | Same relative word_v3 default |
| `backend/tests/integration/test_word_routes_api.py` | Same relative word_v3 default |
| `backend/tests/ml/test_external_isign_t5_smoke.py` | `sys.path` backend insert and pose-encoder path relative to repo |
| `backend/tests/unit/ml/test_checkpoint_best_state.py` | Both `sys.path` inserts relative to repo root |
| `backend/tests/unit/ml/test_evaluation_metrics.py` | Both `sys.path` inserts relative to repo root |
| `backend/tests/unit/ml/test_training_path_probe.py` | Both `sys.path` inserts relative to repo root |
| `backend/scripts/evaluate_external_isign.py` | Backend/root `sys.path` inserts and pose-encoder path relative to repo |
| `docs/SIGN_ANIMATION.md` | Replaced stale “tools/ may be missing” note; render check path corrected to `frontend/tools/render_verification.mjs` |
| `README.md` | Layout tree updated; new “Local-only assets” table and headless-run note |
| `CHANGELOG.md` | Unreleased entry describing this restructure |

Counts: **21 moved, 4 removed, 2 newly tracked (+1 created report),
14 modified, 0 application-logic changes.**

## 6. Preserved Resources

Intentionally retained, unmodified unless noted:

- All datasets and derived data: `FDMSE-ISL.zip` (local), `data/`
  (landmarks, manifests, private `data/videos/`), `backend/data/isl/`,
  `research/track_b/` data/recordings/exports, `staging_kaggle_results/`.
- All models/checkpoints: `models/word_v3/model.pt`, `backend/word_model/model.pt`,
  `backend/models/*` bundles, `models/iSign_t5_small_motion/`, and the
  archived sentence-model checkpoints now under
  `research/archive/outputs/checkpoint_reload_verified/` (the failed-gate
  model of run 352868924 — kept as evidence, gate unchanged).
- All 13 notebooks, including both versions of
  `SignSage_01_FDMSE_Extraction_v2.ipynb` (contents differ; neither was
  discarded) and the previously untracked `research/archive/train_isl_sign_to_text.ipynb`.
- All historical reports now under `research/archive/outputs/`, and the
  superseded doc copies under `research/archive/docs-stale/`.
- `tools/`, `backend/scripts/`, `frontend/tools/`, `start.sh`,
  `render.yaml`, Docker/Vercel configuration — untouched.

## 7. Reference and Dependency Updates

- Pre-move checks confirmed: no code, script, config, or doc referenced
  `SignSage_06_FINAL_Complete.ipynb`, root `outputs/`, `docs/CHANGELOG.md`,
  `docs/SECURITY.md`, `docs/AGENTS.md`, `docs/CONTRIBUTING.md`, or
  `docs/CREDITS.md` by path; `docs/README.md` already linked to the root
  copies via `../`. Backend tests reference `checkpoint/signsage_transformer_full.pt`
  only as a bundle-internal fake path — unaffected by the `outputs/` move.
- Updated: `docs/SIGN_ANIMATION.md` tool paths; `README.md` layout;
  `CHANGELOG.md` entry. Internal-only path strings inside archived
  `outputs/*.json` reports (e.g. historical absolute checkpoint paths)
  were left as historical record.
- The nine absolute-path fixes (§5) change only how paths are resolved
  (`Path(__file__).resolve().parents[…]`); the directories pointed to are
  identical. Environment-variable overrides (`SIGNSAGE_WORD_MODEL_DIR`,
  `SIGNSAGE_REAL_ISL_BUNDLE`) still take precedence.
- No dependencies added or changed; `requirements.txt`/`pyproject.toml`/
  `package.json` untouched.

## 8. Portability Improvements

- Tests/scripts no longer require the checkout to sit at `/mnt/D/Codes/signsage`
  or `/mnt/Drive-D/Codes/signsage`; they work at any clone location.
- `research/archive/` is trackable again (gitignore anchoring) — the
  archived notebook and outputs can now be cloned on another machine.
- README now documents every local-only asset (dataset zip, bundle zip,
  Kaggle staging, `.venv`/`node_modules` recreation, `.env` recreation,
  private signer videos, `graphify-out/`) and a headless alternative to
  the GUI-only `start.sh`.
- Known limits (documented in §10): historical `research/` scripts still
  contain absolute paths; `meta.json` provenance strings inside model
  bundles record the original machine path; research-only Python deps
  (`pandas`, `jiwer`) are not in `backend/requirements.txt`.

## 9. Validation Results

All checks run locally on this machine after the moves (2026-12-31).
Nothing was committed or pushed.

| Check | Result |
|---|---|
| Git status (initial) | Branch `dev`, clean tree, HEAD `bf0571c` |
| Git status (final) | Same branch; all changes staged, nothing committed (21 R, 4 D, 3 A incl. this report, 14 M). No user changes overwritten |
| Markdown relative-link scan (`README.md` + `docs/*.md`) | **0 broken links** |
| Reference grep for old paths (`outputs/`, notebook 06, `docs/CHANGELOG`…) | No live references found outside archived files themselves |
| Backend affected integration tests (word routes, rate limiting, sentence route, isolated words) | **35 passed** |
| Backend full suite (excluding 2 pandas-blocked files below) | **458 passed, 2 skipped, 19 failed** — see failures |
| `backend/tests/unit/ml/test_evaluation_metrics.py` | Collects now (previously collection error); 9 passed, 17 failed on missing `jiwer` (research-only dep, pre-existing) |
| `test_checkpoint_best_state.py`, `test_training_path_probe.py` | Previously collection error (bad `/mnt/D` path); now fail collection only on missing `pandas` (research-only dep, pre-existing) |
| Pre-existing failures (unrelated to this restructure) | `test_avatar_gloss_service.py::test_single_word_sign_still_matches_outside_a_phrase` (gloss `HOW ARE YOU` vs expected `HOW YOU`) and `test_api_auth_history.py::test_capabilities…` (`avatar_vocabulary_size` 17 vs expected 14) — data drift from commit `fb3bbd7`; no app code was touched by this audit |
| Backend baseline (before path fixes) | 3 unit/ml files: collection errors (`ModuleNotFoundError: train_sign_to_text`) because `/mnt/D/...` does not exist here |
| Frontend unit tests (`npm test`) | **80 passed, 0 failed** |
| `test_external_isign_t5_smoke.py` | Collected successfully (1 test); **not run** — loads `t5-small` from Hugging Face and the full external checkpoint |
| Frontend production build (`npm run build`) | **Not run** — no frontend source changed (only `.gitignore`); unit tests pass |
| Config validation | `render.yaml`, `backend/Dockerfile`, `frontend/vercel.json` untouched; no path they reference moved |

Honest summary: the restructure itself validates clean (links, affected
tests, frontend tests). The backend suite has pre-existing failures and
missing research-only dependencies (`pandas`, `jiwer`) that predate and
are unrelated to this change.

## 10. Remaining Issues

1. **Absolute paths in historical research scripts** (15 files, not run
   by CI): `research/evaluation/islim_inference_verification/{compare_architecture,islim_model_reconstructed}.py`,
   `research/openhands_pilot/{extract_poses,predict_clip}.py`, and 11
   files in `research/track_b/` (`batch_extract`, `check_download`,
   `clip_map`, `cross_extractor_test`, `download_missing`, `export_model`,
   `extract_all`, `extract_tasks`, `step1_vocab`, `train_17word`,
   `train_and_eval`). Fix opportunistically if that code is revived.
2. **Research-only deps missing from backend env:** `pandas` (imported via
   `research/experiments/train_sign_to_text.py`) and `jiwer`
   (`research/experiments/evaluation_metrics.py`) block 3 test files.
   Add a research requirements file if those tests should run everywhere.
3. **Two pre-existing backend test failures** from vocabulary drift
   (§9) — fix expectations or gloss data in a separate, logic-touching change.
4. **Two versions of notebook 01** (`research/` and `research/FDMSE/`)
   coexist with different contents; both preserved. Someone should mark
   one canonical in `docs/MODELS_AND_DATA.md`.
5. **Provenance strings** in `models/word_v3/meta.json` and
   `backend/word_model/meta.json` record absolute paths from the training
   machine; left as historical metadata inside model bundles.
6. **Near-duplicate serving bundles** (`models/word_v3/` vs
   `backend/word_model/` vs `backend/models/word_fdmse_v1/`) are
   deliberate resolver fallbacks; consolidation is a serving decision,
   out of scope here.
7. Local-only bulk (`staging_kaggle_results/` 15 GB, `research/results/`
   12 GB) remains machine-local by design; see README table for transfer.

## 11. Recovery Information

Everything is recoverable from Git; no commit was made by this audit, so
the pre-audit state is HEAD `bf0571c` on `dev`.

- **Inspect the change set:** `git status` / `git diff --cached --stat`
  (renames show as `R old -> new`).
- **Undo moves before committing:** `git restore --staged . && git restore .`
  (working tree files were moved, not edited in place, except §5-modified files).
- **Undo after committing:** `git revert <commit>` or
  `git show bf0571c:<old-path>` to view any pre-audit file, e.g.
  `git show bf0571c:docs/SECURITY.md`, `git show bf0571c:docs/AGENTS.md`,
  `git show bf0571c:frontend/test-results/.last-run.json`.
- **Path mapping:** §5 table (old → new) plus archived copies at
  `research/archive/outputs/` and `research/archive/docs-stale/`.
- Working-tree-only assets (`FDMSE-ISL.zip`, `bundle.zip`,
  `staging_kaggle_results/`, `graphify-out/`) were not touched.
