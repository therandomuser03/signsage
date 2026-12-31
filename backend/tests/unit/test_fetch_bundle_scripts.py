"""Startup-fetch script behaviour against a local mocked HTTP server.

Policy under test (see scripts/fetch_*.sh headers): bundle problems
(404, network, checksum mismatch, bad archive, unwritable destination)
log an ERROR, install nothing partial, and exit 0 so uvicorn still
starts; a good bundle + correct SHA installs completely. No real
credentials or network beyond loopback are involved.
"""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[2]
WORD_SCRIPT = BACKEND / "scripts" / "fetch_word_bundle.sh"
MAIN_SCRIPT = BACKEND / "scripts" / "fetch_bundle.sh"

WORD_FILES = ["preprocessing.json", "model_config.json", "model.pt", "labels.json", "metrics.json"]
MAIN_FILES = ["sign_to_text_deployment.json", "landmark_contract.json"]
MAIN_DIRS = ["checkpoint", "tokenizer"]


def _zip_bytes(names, dirs=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in names:
            zf.writestr(name, "{}")
        for d in dirs:
            zf.writestr(f"{d}/placeholder", "")
    return buf.getvalue()


class _Handler(BaseHTTPRequestHandler):
    routes: dict[str, bytes] = {}

    def do_GET(self):  # noqa: N802 - http.server API
        body = self.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep test output quiet
        pass


@pytest.fixture()
def bundle_server():
    _Handler.routes = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, _Handler.routes
    server.shutdown()


def _run(script: Path, env_updates: dict, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("SIGNSAGE_BUNDLE", "SIGNSAGE_WORD_BUNDLE", "SIGNSAGE_HF_TOKEN", "HF_TOKEN"))
    }
    env.update(env_updates)
    return subprocess.run(
        ["bash", str(script)], env=env, cwd=str(tmp_path),
        capture_output=True, text=True, timeout=60,
    )


def _url(server, path: str) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}{path}"


# --- word bundle -----------------------------------------------------------

def test_word_bundle_good_zip_and_sha_installs(bundle_server, tmp_path):
    server, routes = bundle_server
    payload = _zip_bytes(WORD_FILES)
    routes["/good.zip"] = payload
    dest = tmp_path / "word_model"
    r = _run(WORD_SCRIPT, {
        "SIGNSAGE_WORD_BUNDLE_URL": _url(server, "/good.zip"),
        "SIGNSAGE_WORD_BUNDLE_SHA256": hashlib.sha256(payload).hexdigest(),
        "SIGNSAGE_WORD_MODEL_DIR": str(dest),
    }, tmp_path)
    assert r.returncode == 0
    assert "[WORD_MODEL] bundle ready" in r.stdout
    for name in WORD_FILES:
        assert (dest / name).is_file()


def test_word_bundle_404_exits_zero_and_installs_nothing(bundle_server, tmp_path):
    server, _routes = bundle_server
    dest = tmp_path / "word_model"
    r = _run(WORD_SCRIPT, {
        "SIGNSAGE_WORD_BUNDLE_URL": _url(server, "/missing.zip"),
        "SIGNSAGE_WORD_MODEL_DIR": str(dest),
    }, tmp_path)
    assert r.returncode == 0
    assert "404" in r.stderr
    assert not (dest / "model.pt").exists()
    assert not dest.with_name(dest.name + ".staging").exists()


def test_word_bundle_sha_mismatch_rejected(bundle_server, tmp_path):
    server, routes = bundle_server
    routes["/good.zip"] = _zip_bytes(WORD_FILES)
    dest = tmp_path / "word_model"
    r = _run(WORD_SCRIPT, {
        "SIGNSAGE_WORD_BUNDLE_URL": _url(server, "/good.zip"),
        "SIGNSAGE_WORD_BUNDLE_SHA256": "0" * 64,
        "SIGNSAGE_WORD_MODEL_DIR": str(dest),
    }, tmp_path)
    assert r.returncode == 0
    assert "checksum mismatch" in r.stderr
    assert not (dest / "model.pt").exists()


def test_word_bundle_missing_entries_rejected(bundle_server, tmp_path):
    server, routes = bundle_server
    routes["/thin.zip"] = _zip_bytes(["model.pt"])
    dest = tmp_path / "word_model"
    r = _run(WORD_SCRIPT, {
        "SIGNSAGE_WORD_BUNDLE_URL": _url(server, "/thin.zip"),
        "SIGNSAGE_WORD_MODEL_DIR": str(dest),
    }, tmp_path)
    assert r.returncode == 0
    assert "missing required entries" in r.stderr
    assert not (dest / "model.pt").exists()


def test_word_bundle_unwritable_destination_exits_zero(bundle_server, tmp_path):
    server, routes = bundle_server
    routes["/good.zip"] = _zip_bytes(WORD_FILES)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    r = _run(WORD_SCRIPT, {
        "SIGNSAGE_WORD_BUNDLE_URL": _url(server, "/good.zip"),
        "SIGNSAGE_WORD_MODEL_DIR": str(blocker / "word_model"),
    }, tmp_path)
    assert r.returncode == 0
    assert "cannot create destination" in r.stderr


def test_word_bundle_unset_url_exits_zero(tmp_path):
    dest = tmp_path / "word_model"
    r = _run(WORD_SCRIPT, {"SIGNSAGE_WORD_MODEL_DIR": str(dest)}, tmp_path)
    assert r.returncode == 0
    assert "SIGNSAGE_WORD_BUNDLE_URL is unset" in r.stderr


# --- main bundle -----------------------------------------------------------

def test_main_bundle_good_zip_installs(bundle_server, tmp_path):
    server, routes = bundle_server
    payload = _zip_bytes(MAIN_FILES, MAIN_DIRS)
    routes["/main.zip"] = payload
    dest = tmp_path / "signsage_deployment_bundle"
    r = _run(MAIN_SCRIPT, {
        "SIGNSAGE_BUNDLE_URL": _url(server, "/main.zip"),
        "SIGNSAGE_BUNDLE_SHA256": hashlib.sha256(payload).hexdigest(),
        "SIGNSAGE_MODEL_BUNDLE_DIR": str(dest),
    }, tmp_path)
    assert r.returncode == 0
    assert "[MODEL] bundle ready" in r.stdout
    for name in MAIN_FILES:
        assert (dest / name).is_file()
    for d in MAIN_DIRS:
        assert (dest / d).is_dir()


def test_main_bundle_404_exits_zero_and_installs_nothing(bundle_server, tmp_path):
    server, _routes = bundle_server
    dest = tmp_path / "signsage_deployment_bundle"
    r = _run(MAIN_SCRIPT, {
        "SIGNSAGE_BUNDLE_URL": _url(server, "/missing.zip"),
        "SIGNSAGE_MODEL_BUNDLE_DIR": str(dest),
    }, tmp_path)
    assert r.returncode == 0
    assert "404" in r.stderr
    assert not (dest / "sign_to_text_deployment.json").exists()
