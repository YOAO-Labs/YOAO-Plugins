"""Managed uv_venv weight-plan boundaries for LibreYOLO, without upstream downloads."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from libreyolo_native import LIBRE_RUNTIME
from yoao.contracts.protocol_v2 import PROTOCOL_VERSION
from yoao.contracts.protocol_v2.lifecycle import (
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
)

from yoao_libreyolo_plugin import assets as assets_mod
from yoao_libreyolo_plugin import cli, provider as provider_mod

REGISTRY = "12345678-1234-4234-8234-123456789abc"
TOKEN = "libreyolo-uv-test-token-" + "x" * 48
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _make_uv_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    payload: bytes = b"fake-yolov9t-weights",
    device: str = "cpu",
    with_token: bool = False,
):
    import uvicorn

    for key in tuple(os.environ):
        if key.startswith(("YOAO_PLUGIN_", "GPU_LIFECYCLE_")) or key == "ROUTE_REGISTRY_ID":
            monkeypatch.delenv(key)

    env = {
        "YOAO_PLUGIN_REGISTRY_ID": REGISTRY,
        "ROUTE_REGISTRY_ID": REGISTRY,
        "YOAO_PLUGIN_ID": "libreyolo",
        "YOAO_PLUGIN_VERSION": importlib.metadata.version("yoao-libreyolo-plugin"),
        "YOAO_PLUGIN_EXECUTION_MODE": "uv_venv",
        "YOAO_PLUGIN_HOST": "127.0.0.1",
        "YOAO_PLUGIN_INSTALLATION_ID": "24975bc2-74b7-491d-8011-02553472cb5b",
        "YOAO_PLUGIN_DATA_DIR": str(tmp_path),
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": "a" * 64,
    }
    if with_token:
        token = tmp_path / "token"
        token.write_text(TOKEN)
        env["YOAO_PLUGIN_TOKEN_FILE"] = str(token)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    digest = hashlib.sha256(payload).hexdigest()
    fake_assets = {
        size: {
            "framework": "libreyolo",
            "base_model": f"libreyolo9{size}",
            "filename": f"LibreYOLO9{size}.pt",
            "size_bytes": len(payload),
            "sha256": digest,
        }
        for size in ("t", "s", "m", "c")
    }
    monkeypatch.setattr(cli, "assets", lambda: fake_assets)
    monkeypatch.setattr(assets_mod, "assets", lambda: fake_assets)

    versions = {key: LIBRE_RUNTIME[key] for key in ("libreyolo", "torch", "torchvision")}
    installed_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda key: versions[key] if key in versions else installed_version(key),
    )

    captured = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.append(app))
    args = SimpleNamespace(
        device=device,
        host="127.0.0.1",
        port=8000,
        local=False,
        asset_dir=tmp_path / "unused-assets",
    )
    cli.serve(args)
    return captured[0], fake_assets


def test_explicit_credential_secures_supervised_loopback(tmp_path, monkeypatch):
    app, _ = _make_uv_app(tmp_path, monkeypatch, with_token=True)
    with TestClient(app) as client:
        assert client.get("/setup").status_code == 403
        assert client.get("/setup", headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert client.get("/setup", headers=AUTH).status_code == 200
        # Routing controller is armed fail-closed until YOAO opens traffic.
        assert client.post("/warmup", headers=AUTH, json={"model_id": "detect"}).status_code == 503


def test_empty_uv_install_starts_and_advertises_all_sizes_before_weights_download(tmp_path, monkeypatch):
    app, _ = _make_uv_app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        challenge = "ab" * 32
        resp = client.get(
            "/health",
            headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
            params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge},
        )
        assert resp.status_code == 200
        assert resp.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
        health = resp.json()
        assert health["compute"]["configured_device"] == "cpu"
        assert health["compute"]["cpu_fallback_supported"] is False
        assert health["pool_topology"] == {"models": {"cap": 1}}

        setup = client.get("/setup").json()
        assert setup["protocol_version"] == PROTOCOL_VERSION
        manifest = json.loads((Path(__file__).resolve().parents[1] / "manifest.json").read_bytes())
        assert setup["plugin_identity"] == {key: manifest[key] for key in ("plugin_id", "version")}
        assert setup["registry_id"] == REGISTRY
        assert setup["managed_model_compatibility"] == []
        assert setup["terminal_lifecycle"] == {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
        assert "managed_lifecycle" not in setup
        sizes = [v["value"] for v in setup["models"][0]["supported_variants"][1]["variants"]]
        assert sizes == ["t", "s", "m", "c"]

        # Weight not downloaded yet -> 422
        assert client.post("/warmup", json={"model_id": "detect"}).status_code == 422
        assert not (tmp_path / "models").exists()


def test_prepared_uv_weight_is_atomically_verified_and_rejects_tampering_or_symlinks(tmp_path, monkeypatch):
    payload = b"valid-libreyolo9t-bytes"
    app, _ = _make_uv_app(tmp_path, monkeypatch, payload=payload)

    loaded_bytes: list[bytes] = []
    snapshot_paths: list[Path] = []

    class FakeNative:
        def __init__(self, path, expected, *, device="cpu", pretrained_size=None):
            p = Path(path)
            snapshot_paths.append(p)
            loaded_bytes.append(p.read_bytes())
            self.names = {0: "person"}
            self._device = device
            self.execution_facts = {"precision": "fp32", "half": False, "amp": False, "tf32": None}

        def close(self):
            pass

    monkeypatch.setattr(provider_mod, "LibreDetectionModel", FakeNative)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    weight = models_dir / "LibreYOLO9t.pt"

    with TestClient(app) as client:
        # Wrong content -> 422
        weight.write_bytes(b"corrupted-bytes-of-same")
        assert client.post("/warmup", json={"model_id": "detect"}).status_code == 422
        assert not loaded_bytes

        # Symlink -> 422
        real = tmp_path / "real.pt"
        real.write_bytes(payload)
        weight.unlink()
        weight.symlink_to(real)
        assert client.post("/warmup", json={"model_id": "detect"}).status_code == 422
        assert not loaded_bytes

        # Valid regular file -> 200 and snapshot cleaned up after load
        weight.unlink()
        weight.write_bytes(payload)
        resp = client.post("/warmup", json={"model_id": "detect"})
        assert resp.status_code == 200, resp.text
        assert resp.json()["ok"] is True
        assert loaded_bytes == [payload]
        assert len(snapshot_paths) == 1
        assert snapshot_paths[0] != weight
        assert not snapshot_paths[0].exists()


@pytest.mark.parametrize(
    "env_override",
    [
        {"YOAO_PLUGIN_REGISTRY_ID": ""},
        {"YOAO_PLUGIN_ASSET_MANIFEST_SHA256": "bad"},
        {"YOAO_PLUGIN_ID": "other"},
        {"YOAO_PLUGIN_OCI_ARTIFACT": "ghcr.io/x/y@sha256:" + "0" * 64},
        {"YOAO_PLUGIN_IMAGE_ID": "sha256:" + "0" * 64},
        {"YOAO_PLUGIN_QUALIFICATION_FILE": "/tmp/q.json"},
    ],
)
def test_uv_plan_rejects_invalid_bindings(tmp_path, monkeypatch, env_override):
    import uvicorn

    for key in tuple(os.environ):
        if key.startswith(("YOAO_PLUGIN_", "GPU_LIFECYCLE_")) or key == "ROUTE_REGISTRY_ID":
            monkeypatch.delenv(key)
    for key, value in {
        "YOAO_PLUGIN_REGISTRY_ID": REGISTRY,
        "YOAO_PLUGIN_ID": "libreyolo",
        "YOAO_PLUGIN_VERSION": importlib.metadata.version("yoao-libreyolo-plugin"),
        "YOAO_PLUGIN_EXECUTION_MODE": "uv_venv",
        "YOAO_PLUGIN_DATA_DIR": str(tmp_path),
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": "a" * 64,
        **env_override,
    }.items():
        if value:
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)

    versions = {key: LIBRE_RUNTIME[key] for key in ("libreyolo", "torch", "torchvision")}
    installed_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda key: versions[key] if key in versions else installed_version(key),
    )
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    args = SimpleNamespace(device="cpu", host="127.0.0.1", port=8000, local=False, asset_dir=tmp_path)
    with pytest.raises(ValueError, match="uv weight plan"):
        cli.serve(args)


def test_uv_cuda_provider_verifies_model_release_with_snapshot(tmp_path, monkeypatch):
    payload = b"cuda-weight-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    item = {
        "framework": "libreyolo",
        "base_model": "libreyolo9t",
        "filename": "LibreYOLO9t.pt",
        "size_bytes": len(payload),
        "sha256": digest,
    }
    monkeypatch.setattr(assets_mod, "assets", lambda: {"t": item})
    weight = tmp_path / "LibreYOLO9t.pt"
    weight.write_bytes(payload)

    events: list[str] = []

    class FakeNative:
        def __init__(self, path, expected, *, device="cpu", pretrained_size=None):
            assert Path(path).read_bytes() == payload
            self.names = {0: "car"}
            self._device = device
            events.append("init")

        def close(self):
            events.append("close")

    def fake_verify_model(key, build, cleanup):
        assert key == digest
        m = build()
        assert m is not None
        del m
        cleanup()

    monkeypatch.setattr(provider_mod, "LibreDetectionModel", FakeNative)
    monkeypatch.setattr(provider_mod, "_strict_free_gpu_memory", lambda: events.append("free"))

    prov = provider_mod.Provider(uv_gpu=SimpleNamespace(verify_model=fake_verify_model))
    loaded = prov.load("t", "cuda:0", {"path": str(weight), "asset": item, "on_demand": True})
    assert loaded.classes == ["car"]
    assert events == ["init", "close", "free", "init"]
