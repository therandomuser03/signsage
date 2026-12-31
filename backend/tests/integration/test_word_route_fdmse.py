"""/translation/word, /sentence and /compose behaviour when the FDMSE-ISL adapter is loaded."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient

from app.ml.fdmse_word_adapter import SignGRU


def _bundle(root, threshold, min_motion=None, n_classes=60):
    torch.manual_seed(0)
    torch.save(SignGRU(n_classes, 122, 16, 16, 2, 0.1).state_dict(), root / "model.pt")
    metrics = {"confidence_threshold": threshold}
    if min_motion is not None:
        metrics["motion"] = {"min_motion_feature": min_motion}
    files = {
        "model_config.json": dict(n_classes=n_classes, proj=16, hidden=16, layers=2, dropout=0.1),
        "preprocessing.json": dict(
            feature_spec="sign_features_v4",
            feature_spec_detail=dict(face_source="pose", forehead_k=1.2, chin_k=0.6),
            n_frames=60, feat_dim=122, standardize_mean=[0.0] * 122, standardize_std=[1.0] * 122,
            extraction=dict(n_frames=48)),
        "labels.json": dict(classes=[f"word{i}" for i in range(n_classes)]),
        "metrics.json": metrics,
    }
    for name, content in files.items():
        (root / name).write_text(json.dumps(content))
    return root


def _frames(hands=True):
    arr = np.random.default_rng(7).uniform(0.2, 0.8, size=(48, 543, 3))
    if not hands:
        arr[:, 501:] = 0.0
    return [{"landmarks": f.tolist()} for f in arr]


@pytest.fixture
def make_client(monkeypatch, tmp_path):
    from app.core.config import get_settings
    from app.ml.models.registry import reset_registry

    def _reset():
        get_settings.cache_clear()
        reset_registry()

    def _make(threshold=0.0, min_motion=None):
        monkeypatch.setenv("SIGNSAGE_WORD_MODE_ENABLED", "true")
        monkeypatch.setenv("SIGNSAGE_WORD_MODEL_DIR", str(_bundle(tmp_path, threshold, min_motion)))
        monkeypatch.setenv("SIGNSAGE_GROQ_API_KEY", "")
        _reset()
        from app.api.routes import word_translation
        monkeypatch.setattr(word_translation, "_word_adapter", None, raising=False)
        monkeypatch.setattr(word_translation, "_word_adapter_dir", None, raising=False)
        from app.main import app
        return TestClient(app)

    yield _make
    _reset()


def _word(client, **extra):
    response = client.post("/api/v1/translation/word", json={"frames": _frames(), **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_client_video_size_sets_aspect(make_client):
    body = _word(make_client(), video_width=640, video_height=480)
    assert body["aspect_source"] == "client"
    assert body["aspect_used"] == pytest.approx(4 / 3)
    assert body["accepted"] is True and body["reason"] == "ok"
    assert body["model_version"].startswith("fdmse-isl-60w-v4-")


def test_missing_video_size_is_reported_as_assumed(make_client):
    body = _word(make_client())
    assert body["aspect_source"] == "assumed"


def test_below_threshold_is_rejected(make_client):
    body = _word(make_client(threshold=0.999))
    assert (body["accepted"], body["word"], body["reason"]) == (False, None, "low_confidence")


def test_below_motion_floor_is_rejected(make_client):
    body = _word(make_client(min_motion=1e9))
    assert (body["accepted"], body["word"], body["reason"]) == (False, None, "static_pose")


def test_no_hands(make_client):
    response = make_client().post("/api/v1/translation/word", json={"frames": _frames(hands=False)})
    assert response.json()["reason"] == "no_hands"


def test_sentence_mode_is_refused(make_client):
    response = make_client().post("/api/v1/translation/sentence", json={"frames": _frames()})
    assert response.status_code == 503
    assert response.json()["code"] == "SENTENCE_MODE_UNAVAILABLE"


def test_compose_error_does_not_list_large_vocabulary(make_client):
    response = make_client().post("/api/v1/translation/compose", json={"words": ["nope"]})
    assert response.status_code == 422
    assert "vocabulary:" not in response.text


def test_capabilities_label_describes_fdmse_model(make_client):
    caps = make_client().get("/api/v1/capabilities").json()
    assert caps["word_recognition_enabled"] is True
    label = caps["word_recognition_label"]
    assert "FDMSE-ISL" in label
    assert "60 words" in label
    assert "not validated on webcam" in label
