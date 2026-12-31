#!/usr/bin/env bash
# Fetch the Sign->Text deployment bundle at container start (Render).
#
# Weights are NOT baked into the image (~100+ MB per run). This script
# downloads SIGNSAGE_BUNDLE_URL (a signsage_deployment_bundle.zip, see
# research/manifests/models/*.yaml) into SIGNSAGE_MODEL_BUNDLE_DIR and
# verifies the entries the backend requires:
#   checkpoint/, tokenizer/, landmark_contract.json, sign_to_text_deployment.json
# (see app/infrastructure/storage/model_storage.py).
#
# Behaviour (startup policy — this bundle is OPTIONAL at startup: the
# sentence model is promotion-gated (SIGNSAGE_MODEL_PROMOTED=false) and
# /api/v1/health honestly reports model_bundle_found=false when absent):
#   - bundle already complete on disk -> skip download.
#   - SIGNSAGE_BUNDLE_URL unset -> warn and exit 0.
#   - download / checksum / archive failure -> ERROR log, reject the
#     bundle (nothing partially extracted is installed), exit 0 so the
#     server still starts. Never fake readiness.
# Only dependency is python3 stdlib (urllib/zipfile/hashlib).
set -euo pipefail

DEST="${SIGNSAGE_MODEL_BUNDLE_DIR:-/models/signsage_deployment_bundle}"

required_present() {
  [ -f "$DEST/sign_to_text_deployment.json" ] \
    && [ -f "$DEST/landmark_contract.json" ] \
    && [ -d "$DEST/checkpoint" ] \
    && [ -d "$DEST/tokenizer" ]
}

if required_present; then
  echo "[MODEL] bundle already present at $DEST, skipping download."
  exit 0
fi

if [ -z "${SIGNSAGE_BUNDLE_URL:-}" ]; then
  echo "[MODEL] WARNING: no bundle at $DEST and SIGNSAGE_BUNDLE_URL is unset." >&2
  echo "[MODEL] Server will still start; /api/v1/health reports model_bundle_found=false" >&2
  echo "[MODEL] and translation endpoints refuse with MODEL_UNAVAILABLE." >&2
  exit 0
fi

if ! mkdir -p "$DEST" 2>/dev/null; then
  echo "[MODEL] ERROR: cannot create destination directory $DEST (check SIGNSAGE_MODEL_BUNDLE_DIR; on Render use a writable path such as /tmp/signsage_deployment_bundle)." >&2
  echo "[MODEL] Server will still start; /api/v1/health will report model_bundle_found=false." >&2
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
url = os.environ["SIGNSAGE_BUNDLE_URL"]
expected_sha = os.environ.get("SIGNSAGE_BUNDLE_SHA256", "").strip().lower()
token = os.environ.get("SIGNSAGE_HF_TOKEN") or os.environ.get("HF_TOKEN", "")
tmp = os.path.join(dest, "bundle.download")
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
    print(f"[MODEL] ERROR: {message}", file=sys.stderr, flush=True)
    print("[MODEL] Word bundle NOT installed; continuing startup without it.", file=sys.stderr, flush=True)
    sys.exit(0)


print("[MODEL] downloading bundle ...", flush=True)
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
            "1) SIGNSAGE_BUNDLE_URL is a pinned "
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
            "refusing to install. Re-upload the bundle or update SIGNSAGE_BUNDLE_SHA256 to the uploaded file's SHA-256."
        )
    print("[MODEL] checksum OK.", flush=True)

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

required = ["sign_to_text_deployment.json", "landmark_contract.json", "checkpoint", "tokenizer"]
missing = [n for n in required if not os.path.exists(os.path.join(staging, n))]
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
print(f"[MODEL] bundle ready at {dest}.", flush=True)
EOF
