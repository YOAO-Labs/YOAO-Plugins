"""Phase 3 tests: RapidOCR installed asset subset, 422 gating, download cleanup, compose."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import catalog
import download_models
import main


def _populate_v5_mobile_assets(models_root: Path) -> set[str]:
    needed = set(catalog.required_assets("v5", "mobile", "universal"))
    for rel in needed:
        target = models_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-onnx")
    return needed


def test_setup_exposes_only_installed_assets_and_uninstalled_returns_422(
    tmp_path, monkeypatch
):
    models_root = tmp_path / "models"
    _populate_v5_mobile_assets(models_root)

    monkeypatch.delenv("YOAO_PLUGIN_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AAP_PLUGIN_TOKEN_FILE", raising=False)
    monkeypatch.setenv("RAPIDOCR_DEVICE", "cpu")
    monkeypatch.setenv("RAPIDOCR_IDLE_UNLOAD_SECONDS", "0")
    monkeypatch.setattr(catalog, "MODELS_DIR", str(models_root))

    class _FakeFactory:
        def __init__(self, **_kwargs):
            pass

        def build(self, _resolved):
            return SimpleNamespace(
                text_det=SimpleNamespace(
                    session=SimpleNamespace(
                        session=SimpleNamespace(
                            get_providers=lambda: ["CPUExecutionProvider"]
                        )
                    )
                ),
                text_cls=SimpleNamespace(
                    session=SimpleNamespace(
                        session=SimpleNamespace(
                            get_providers=lambda: ["CPUExecutionProvider"]
                        )
                    )
                ),
                text_rec=SimpleNamespace(
                    session=SimpleNamespace(
                        session=SimpleNamespace(
                            get_providers=lambda: ["CPUExecutionProvider"]
                        )
                    )
                ),
            )

    monkeypatch.setattr(main, "RapidOCREngineFactory", _FakeFactory)

    with TestClient(main.app) as client:
        setup = client.get("/setup").json()
        models = {entry["id"]: entry for entry in setup["models"]}
        assert set(models) == {"ocr-det", "ocr-rec", "ocr-e2e"}
        assert models["ocr-det"]["variant_combinations"] == [["v5", "mobile"]]
        assert models["ocr-e2e"]["variant_combinations"] == [
            ["v5", "mobile", "universal"]
        ]

        # Installed variant warms up cleanly.
        ok = client.post(
            "/warmup",
            json={
                "model_id": "ocr-e2e",
                "model_variants": {
                    "version": "v5",
                    "size": "mobile",
                    "lang": "universal",
                },
            },
        )
        assert ok.status_code == 200

        # Uninstalled variant returns HTTP 422 directly in warmup and predict.
        warmup_missing = client.post(
            "/warmup",
            json={
                "model_id": "ocr-e2e",
                "model_variants": {
                    "version": "v6",
                    "size": "medium",
                    "lang": "universal",
                },
            },
        )
        assert warmup_missing.status_code == 422

        predict_missing = client.post(
            "/predict",
            json={
                "tasks": [{"id": "t1", "file_path": "unused.png"}],
                "context": {
                    "model_id": "ocr-e2e",
                    "model_variants": {
                        "version": "v6",
                        "size": "medium",
                        "lang": "universal",
                    },
                },
            },
        )
        assert predict_missing.status_code == 422

        # Removing an installed file after startup is caught by preflight -> HTTP 422.
        for rel in catalog.required_assets("v5", "mobile", "universal"):
            (models_root / rel).unlink()
        assert client.post("/unload").status_code == 200
        post_delete_warmup = client.post(
            "/warmup",
            json={
                "model_id": "ocr-det",
                "model_variants": {"version": "v5", "size": "mobile"},
            },
        )
        assert post_delete_warmup.status_code == 422


def test_download_asset_uses_unique_temp_file_timeout_and_cleans_up_on_error(
    tmp_path, monkeypatch
):
    dest = tmp_path / "PP-OCRv5" / "det" / "model.onnx"
    payload = b"valid-onnx-bytes"
    expected_sha = hashlib.sha256(payload).hexdigest()
    recorded_timeouts: list[float] = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _ok_urlopen(_url, *, timeout):
        recorded_timeouts.append(timeout)
        return _Resp(payload)

    monkeypatch.setattr(download_models.urllib.request, "urlopen", _ok_urlopen)
    got = download_models.download_asset(
        "https://example.invalid/model.onnx",
        dest,
        expected_sha,
        timeout=12.5,
    )
    assert got == expected_sha
    assert recorded_timeouts == [12.5]
    assert dest.read_bytes() == payload
    assert list(dest.parent.glob("*.part")) == []

    # SHA256 mismatch leaves zero .part files and does not overwrite dest.
    dest2 = tmp_path / "PP-OCRv5" / "det" / "bad.onnx"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        download_models.download_asset(
            "https://example.invalid/bad.onnx",
            dest2,
            "0" * 64,
            timeout=5.0,
        )
    assert not dest2.exists()
    assert list(dest2.parent.glob("*.part")) == []

    # Network timeout leaves zero .part files.
    def _timeout_urlopen(_url, *, timeout):
        raise TimeoutError(f"timed out after {timeout}s")

    monkeypatch.setattr(download_models.urllib.request, "urlopen", _timeout_urlopen)
    dest3 = tmp_path / "PP-OCRv5" / "det" / "slow.onnx"
    with pytest.raises(TimeoutError):
        download_models.download_asset(
            "https://example.invalid/slow.onnx",
            dest3,
            expected_sha,
            timeout=3.0,
        )
    assert not dest3.exists()
    assert list(dest3.parent.glob("*.part")) == []


def test_rapidocr_and_onnxtools_compose_include_lifecycle_ids_and_healthcheck_timeout():
    repo_root = Path(__file__).resolve().parents[4]
    for plugin in ("rapidocr", "onnxtools"):
        text = (
            repo_root / "plugins" / "inference" / plugin / "docker-compose.yml"
        ).read_text(encoding="utf-8")
        assert "GPU_LIFECYCLE_REGISTRY_ID" in text
        assert "GPU_LIFECYCLE_RESOURCE_ID" in text
        assert '"--max-time", "5"' in text
