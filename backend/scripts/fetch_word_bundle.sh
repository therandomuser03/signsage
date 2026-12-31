#!/usr/bin/env bash
# Fetch the isolated-word recognition bundle at container start (Render).
#
# Weights are NOT baked into the image. This script downloads
# SIGNSAGE_WORD_BUNDLE_URL (a word-model bundle zip exported from
# notebook 02/04: model.pt, model_config.json, preprocessing.json,
# labels.json, metrics.json) into SIGNSAGE_WORD_MODEL_DIR and verifies
# the entries the backend requires.
#
# Behaviour (startup policy — this bundle is OPTIONAL at startup: the
# image ships a small demo word model, and /api/v1/capabilities honestly
# reports which model is active or that word recognition is unavailable):
#   - bundle already complete on disk -> skip download.
#   - SIGNSAGE_WORD_BUNDLE_URL unset -> warn and exit 0.
#   - download / checksum / archive failure -> ERROR log, reject the
#     bundle (nothing partially extracted is installed), exit 0 so the
#     server still starts. Never fake readiness.
# Only dependency is python3 stdlib (urllib/zipfile/hashlib).
set -euo pipefail

DEST="${SIGNSAGE_WORD_MODEL_DIR:-/tmp/word_model}"

required_present() {
  [ -f "$DEST/preprocessing.json" ] \
    && [ -f "$DEST/model_config.json" ] \
    && [ -f "$DEST/model.pt" ] \
    && [ -f "$DEST/labels.json" ] \
    && [ -f "$DEST/metrics.json" ]
}

if required_present; then
  echo "[WORD_MODEL] bundle already present at $DEST, skipping download."
  exit 0
fi

if [ -z "${SIGNSAGE_WORD_BUNDLE_URL:-}" ]; then
  echo "[WORD_MODEL] WARNING: no bundle at $DEST and SIGNSAGE_WORD_BUNDLE_URL is unset." >&2
  echo "[WORD_MODEL] Server will still start; /api/v1/capabilities reports the baked-in fallback model or word_recognition_enabled=false" >&2
  exit 0
fi

if ! mkdir -p "$DEST" 2>/dev/null; then
  echo "[WORD_MODEL] ERROR: cannot create destination directory $DEST (check SIGNSAGE_WORD_MODEL_DIR; on Render use a writable path such as /tmp/word_model)." >&2
  echo "[WORD_MODEL] Continuing without the downloaded bundle; /api/v1/capabilities will report the fallback model." >&2
  exit 0
fi

python3 - "$DEST" <<'EOF'
import hashlib
import os
import shutil
import sys
from urllib.parse import urlparse
import urllib.error
import urllib.request
import zipfile

dest = sys.argv[1]
url = os.environ["SIGNSAGE_WORD_BUNDLE_URL"]
expected_sha = os.environ.get("SIGNSAGE_WORD_BUNDLE_SHA256", "").strip().lower()
token = os.environ.get("SIGNSAGE_HF_TOKEN") or os.environ.get("HF_TOKEN", "")
tmp = os.path.join(dest, "word_bundle.download")
staging = dest + ".staging"


def fail(message):
    # Reject the bundle: remove partial download/staging, never install
    # anything unverified. Startup continues (see header policy).
    for path in (tmp, staging):
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
    print(f"[WORD_MODEL] ERROR: {message}", file=sys.stderr, flush=True)
    print("[WORD_MODEL] Word bundle NOT installed; continuing startup without it.", file=sys.stderr, flush=True)
    sys.exit(0)


print("[WORD_MODEL] downloading bundle ...", flush=True)
parsed_url = urlparse(url)
send_token = bool(token) and parsed_url.scheme == "https" and (
    parsed_url.hostname is not None
    and parsed_url.hostname.lower() == "huggingface.co"
)
headers = {}
if send_token:
    headers["Authorization"] = f"Bearer {token}"


class _NoCredentialCrossHostRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_request = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_request is None:
            return None
        old_host = urlparse(req.full_url).hostname
        new_host = urlparse(newurl).hostname
        if old_host is not None and new_host is not None and (
            old_host.lower() != new_host.lower()
        ):
            if "Authorization" in new_request.headers:
                del new_request.headers["Authorization"]
        return new_request


request = urllib.request.Request(url, headers=headers)
opener = urllib.request.build_opener(_NoCredentialCrossHostRedirect())
try:
    with opener.open(request, timeout=300) as response:
        with open(tmp, "wb") as out_file:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out_file.write(chunk)
except urllib.error.HTTPError as exc:
    if exc.code == 404:
        fail(
            "bundle download failed (404 Not Found). Check, in order: "
            "1) SIGNSAGE_WORD_BUNDLE_URL is a pinned "
            "https://huggingface.co/<owner>/<repo>/resolve/<commit-sha>/<exact-filename> URL; "
            "2) that commit and filename exist in the repository; "
            "3) if the repository is private, SIGNSAGE_HF_TOKEN is set on Render and its account can read the repo "
            "(Hugging Face returns 404 for private repos when unauthenticated)."
        )
    if exc.code in (401, 403):
        if not token:
            fail(
                f"authentication required for private bundle repository ({exc.code}) "
                "but no HF token was configured. Set SIGNSAGE_HF_TOKEN (or HF_TOKEN) on Render."
            )
        fail(
            f"authentication failed for private bundle repository ({exc.code}). "
            "Check that SIGNSAGE_HF_TOKEN is a valid token whose account can read the repository."
        )
    fail(f"bundle download failed ({exc.code}): {exc.reason}")
except (urllib.error.URLError, OSError) as exc:
    fail(f"bundle download failed: {exc}")

if expected_sha:
    digest = hashlib.sha256()
    with open(tmp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha:
        fail(
            f"checksum mismatch for downloaded bundle (got {digest.hexdigest()}, want {expected_sha}); "
            "refusing to install. Re-upload the bundle or update SIGNSAGE_WORD_BUNDLE_SHA256 to the uploaded file's SHA-256."
        )
    print("[WORD_MODEL] checksum OK.", flush=True)

if not zipfile.is_zipfile(tmp):
    fail("downloaded bundle is not a zip archive; refusing to extract.")

# Extract to staging and verify BEFORE installing anything into dest.
if os.path.isdir(staging):
    shutil.rmtree(staging, ignore_errors=True)
os.makedirs(staging)
try:
    with zipfile.ZipFile(tmp) as zf:
        zf.extractall(staging)
except Exception as exc:  # BadZipFile, RuntimeError (encrypted), OSError
    fail(f"bundle extraction failed: {exc}")
os.remove(tmp)

required = ["preprocessing.json", "model_config.json", "model.pt", "labels.json", "metrics.json"]
missing = [n for n in required if not os.path.isfile(os.path.join(staging, n))]
if missing:
    fail(f"bundle extracted but missing required entries: {missing}; refusing to install.")

for name in os.listdir(staging):
    target = os.path.join(dest, name)
    if os.path.isdir(target):
        shutil.rmtree(target, ignore_errors=True)
    elif os.path.exists(target):
        os.remove(target)
    os.rename(os.path.join(staging, name), target)
shutil.rmtree(staging, ignore_errors=True)
print(f"[WORD_MODEL] bundle ready at {dest}.", flush=True)
EOF
