#!/usr/bin/env bash
# Fetch the isolated-word recognition bundle at container start (Render).
#
# Weights are NOT baked into the image. This script downloads
# SIGNSAGE_WORD_BUNDLE_URL (a word-model bundle zip exported from
# notebook 02/04: model.pt, model_config.json, preprocessing.json,
# labels.json, metrics.json) into SIGNSAGE_WORD_MODEL_DIR and verifies
# the entries the backend requires.
#
# Behaviour:
#   - bundle already complete on disk (persistent Render disk) -> skip download.
#   - SIGNSAGE_WORD_BUNDLE_URL unset -> warn and exit 0. The server still starts;
#     /api/v1/capabilities reports word_recognition_enabled=false. Never fake readiness.
#   - checksum mismatch / missing entries -> fail loudly (non-zero exit).
#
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
  echo "[WORD_MODEL] Server will still start; /api/v1/capabilities reports word_recognition_enabled=false" >&2
  exit 0
fi

mkdir -p "$DEST"
python3 - "$DEST" <<'EOF'
import hashlib
import os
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


def download_failed(message):
    try:
        if os.path.exists(tmp):
            os.remove(tmp)
    except OSError:
        pass
    raise SystemExit(f"[WORD_MODEL] {message}")


print(f"[WORD_MODEL] downloading bundle ...", flush=True)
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
    if exc.code in (401, 403) and not token:
        download_failed(
            f"authentication required for private bundle repository ({exc.code}) "
            f"but no HF token was configured. Set SIGNSAGE_HF_TOKEN (or HF_TOKEN)."
        )
    download_failed(f"bundle download failed ({exc.code}): {exc.reason}")
except (urllib.error.URLError, OSError) as exc:
    download_failed(f"bundle download failed: {exc}")

if expected_sha:
    digest = hashlib.sha256()
    with open(tmp, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha:
        os.remove(tmp)
        raise SystemExit(
            f"[WORD_MODEL] checksum mismatch for downloaded bundle "
            f"(got {digest.hexdigest()}, want {expected_sha})"
        )
    print("[WORD_MODEL] checksum OK.", flush=True)

if not zipfile.is_zipfile(tmp):
    os.remove(tmp)
    raise SystemExit("[WORD_MODEL] downloaded bundle is not a zip archive; refusing to extract.")

with zipfile.ZipFile(tmp) as zf:
    zf.extractall(dest)
os.remove(tmp)

required = ["preprocessing.json", "model_config.json", "model.pt", "labels.json", "metrics.json"]
missing = [n for n in required if not os.path.exists(os.path.join(dest, n))]
if missing:
    raise SystemExit(f"[WORD_MODEL] bundle extracted but missing required entries: {missing}")
print(f"[WORD_MODEL] bundle ready at {dest}.", flush=True)
EOF
