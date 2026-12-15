import json
import pytest

from fastapi import HTTPException
from ccds.serving.app import app, version, health, drift


def test_version_returns_metadata(monkeypatch, tmp_path):
    metadata = {
        "model_version": "test-version",
        "trained_at": "2026-12-14T15:00:00+00:00",
    }

    version_path = tmp_path / "version.json"
    version_path.write_text(json.dumps(metadata))

    monkeypatch.setattr(
        "ccds.serving.app.version_file",
        version_path,
    )

    assert version() == metadata

def test_health_when_server_is_ready(monkeypatch):
    class FakeProcess:
        def poll(self):
            return None

    monkeypatch.setattr(
        app.state, "scoring_proc", FakeProcess(), raising=False
    )
    monkeypatch.setattr(
        "ccds.serving.app._upstream_health", lambda: 200
    )

    assert health() == {"status": "ok"}


def test_drift_without_baseline(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "ccds.serving.app.inference_log_path",
        tmp_path / "inference_log.json",
    )
    monkeypatch.setattr(
        "ccds.serving.app.drift_baseline_stats_path",
        tmp_path / "drift_baseline_stats.json",
    )

    with pytest.raises(HTTPException) as exc:
        drift(days=7)

    assert exc.value.status_code == 503


def test_invalid_image():
    from ccds.serving.app import validate_images

    body = json.dumps({"instances": ["/etc/passwd"]})

    with pytest.raises(HTTPException) as exc:
        validate_images(body)

    assert exc.value.status_code == 400


def test_valid_image():
    import base64
    from io import BytesIO
    from PIL import Image
    from ccds.serving.app import validate_images

    buffer = BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="JPEG")

    image = base64.b64encode(buffer.getvalue()).decode()
    payload = {"instances": [image]}

    assert validate_images(json.dumps(payload)) == payload