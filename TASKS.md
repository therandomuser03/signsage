# Tasks — Remaining Work for SignSage

Status key: `[ ]` not started · `[~]` in progress · `[x]` done

---

## 1. Word Recognition — LIVE ✅

Deployed to Render and serving the trained FDMSE-ISL model (2,002 words, 88% test top-1).

- Endpoint: `POST /api/v1/translation/word`
- Capabilities: `word_recognition_enabled: true`, vocabulary ~2,002 words
- Model version: `fdmse-isl-2002w-v4-dd68c18c`
- Threshold: 0.59

Nothing left to do here unless you want to swap in the `aug_v1` model from Drive instead of `baseline_v1` (currently deployed).

---

## 2. Avatar Animation Glitch — "Hand Inside Body" 🔴

**Cannot be fixed in code.** The avatar controller (`frontend/src/features/text-to-sign/services/avatarController.ts`) simply plays whatever `.glb` animation clip is in the manifest. If the hand animates inside the body, the clip file itself has incorrect joint positions.

### Root Cause
Animation clips were authored with incorrect hand-to-body positioning during retargeting in Blender. The frontend loads the clip as-is and plays it on the VRM avatar.

### What Needs to Happen
For each sign that looks wrong (hello, water, you, yes, no, help, sorry, me, etc.):

1. **Record the sign** — A fluent ISL signer performs the sign on video (front-facing, good lighting, hands fully visible).
2. **Retarget in Blender** — Map the recorded motion to the MakeHuman/VRM skeleton so hand positions are anatomically correct relative to the torso/shoulders.
3. **Export clip** — Save as `.glb` (animation) + `.json` (metadata) in:
   - `frontend/public/models/avatar/signs/<sign>.glb`
   - `frontend/public/models/avatar/clips/<sign>.json`
4. **Update manifest** — Edit `frontend/public/models/avatar/manifest.json`:
   - Set `animationUrl` to `/models/avatar/signs/<sign>.glb`
   - Set `clip` to `/models/avatar/clips/<sign>.json`
   - Set `source` to `"retarget"` or `"authored-approximation"`
   - Set `needsReview: false` after a fluent signer verifies it
5. **Redeploy frontend** on Vercel.

### Files to Touch
- `frontend/public/models/avatar/manifest.json`
- `frontend/public/models/avatar/signs/*.glb` (new)
- `frontend/public/models/avatar/clips/*.json` (new)

### Skills Needed
- Blender (3D animation/retargeting)
- Fluent ISL signer (to verify correctness)

---

## 3. Continuous Sign-to-Text (Sentence Translation) 🔴

Currently gated off. `/api/v1/translation/sign-to-text` and `/ws/translate` return `heuristic-fallback` because `SIGNSAGE_MODEL_PROMOTED=false`.

### Root Cause
The transformer sign-to-text model (run `352868924`) failed the deployment gate (WER 1.0046, output diversity 0.99%, severe collapse). It is intentionally refused until a future training run passes the gates.

### What Needs to Happen (per PRD §7 — Promotion Criteria)
Before promoting any sign-to-text model, all of the following must be documented:

- [ ] Documented held-out evaluation beating a trivial baseline
- [ ] Output diversity (no collapse)
- [ ] Per-class results
- [ ] Signer-independent evaluation (or explicitly accepted written limitation)
- [ ] Calibrated confidence floor
- [ ] Passing wrong-input-must-reject test
- [ ] Bundle export and load check
- [ ] License review
- [ ] Explicit human release decision

### Current Status
- Run `352868924`: NO-GO (WER 1.0046, BLEU 0.24, diversity 0.99%, top prediction covers 44.84% of outputs)
- FDMSE-ISL isolated-word model: trained (82.1% baseline / 88.0% aug_v1) but this is **isolated word recognition**, not continuous sentence translation
- Continuous sentence-level translation: not available, previous transformer collapsed (WER ≈ 1.0)

### Files to Touch (when a GO run exists)
- `backend/.env` (or Render env vars): `SIGNSAGE_MODEL_PROMOTED=true`, `SIGNSAGE_MODEL_BUNDLE_DIR`, `SIGNSAGE_BUNDLE_URL`, `SIGNSAGE_BUNDLE_SHA256`
- `render.yaml` (if deploying new bundle URL)
- `docs/MODELS_AND_DATA.md` (record evaluation metrics)
- `CHANGELOG.md` (record promotion)

### Skills Needed
- ML training/evaluation expertise
- Fluent ISL reviewer (for qualitative validation)

---

## 4. Webcam vs Studio Accuracy Gap 🟡

The FDMSE-ISL model was trained on studio-recorded video (1200×950, 60 fps, frontal, 20 signers). Webcam input differs (aspect ratio, lighting, distance, background, MediaPipe detection quality).

### What Needs to Happen
1. **Collect webcam test data** — Record signers using the actual app camera, extract landmarks, save as test clips.
2. **Evaluate model on webcam data** — Run the deployed model on real webcam captures, measure accuracy.
3. **Calibrate confidence threshold** — The current threshold (0.59) was calibrated on studio video; it may need adjustment for webcam.
4. **Check extractor parity** — Browser landmark extraction must match training (`sign_features_v4`: pose-derived face points, isotropic x × aspect ratio, robust hand handling).

### Files to Touch
- `backend/app/ml/preprocessing/sign_features_v4.py` (if parity fixes needed)
- `backend/models/word_fdmse_v1/metrics.json` (update motion floor / threshold if recalibrated)

### Skills Needed
- Data collection (webcam recordings)
- ML evaluation

---

## 5. TTS (Text-to-Speech) — Optional 🟡

`tts_piper_available: false` — Piper voice files not found. This is optional; the frontend falls back to browser voices.

### What Needs to Happen (if you want backend TTS)
1. Set `SIGNSAGE_TTS_PROVIDER=piper` or `groq` in Render env vars
2. For Piper: voice files download on first use into `SIGNSAGE_PIPER_CACHE` (default `/tmp/piper`)
3. For Groq: set `SIGNSAGE_GROQ_TTS_API_KEY`

Nothing blocking — the app works without backend TTS (browser voices fallback).

---

## 6. Docker / DVC — Not Required 🟡

### Docker
You do **not** need to build Docker manually. Render reads `render.yaml` and builds from `backend/Dockerfile` automatically on deploy. Your `render.yaml` is already updated.

### DVC
Not needed at this stage. You're already using Hugging Face Hub for model storage (`signsage_word_bundle`), which is simpler. DVC adds complexity (DVC remote, DVC files in Git, DVC installed in container). Consider DVC only if you need heavy data versioning across many experiments later.

---

## 7. Backend Files Location 🟡

**Already correct — Git is the source of truth.** Your backend code is committed and pushed to GitHub (`therandomuser03/signsage`). Model weights are on Hugging Face Hub, not in Git (per project rule: never commit weights).

Google Drive is fine for working copies during development, but Render deploys from the HF URL via `SIGNSAGE_WORD_BUNDLE_URL`, not from Drive.

---

## Summary: Order of Priority

| Priority | Task | Effort | Can be done in code? |
|----------|------|--------|---------------------|
| 1 | Avatar animation clips (re-author in Blender) | High | No — needs ISL signer + Blender |
| 2 | Continuous sign-to-text promotion | High | No — needs new training run + gates |
| 3 | Webcam accuracy calibration | Medium | Partially — needs data collection |
| 4 | TTS setup | Low | Yes — env vars only |
| 5 | Docker/DVC setup | Low | Not needed yet |

Start with **Task 1** (avatar clips) if the sign generator visual quality is your main pain point. Start with **Task 2** (continuous translation promotion) if you need sentence-level translation. Both require domain expertise (ISL signing, Blender, ML training) beyond code changes.
