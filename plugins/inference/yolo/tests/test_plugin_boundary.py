"""Exercise native plugin authentication and irreversible CPU drain in a fresh process."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import pytest


def _plugin_env(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text("plugin-credential-" + "x" * 48)
    registry = "12345678-1234-4234-8234-123456789abc"
    env = os.environ.copy()
    env.update(
        YOAO_PLUGIN_TOKEN_FILE=str(token_file),
        YOAO_PLUGIN_DATA_DIR=str(tmp_path / "data"),
        YOAO_PLUGIN_DEVICE="cpu",
        YOAO_PLUGIN_ID="yolo",
        YOAO_PLUGIN_VERSION="0.1.0",
        YOAO_PLUGIN_REGISTRY_ID=registry,
        ROUTE_REGISTRY_ID=registry,
        CUDA_VISIBLE_DEVICES="-1",
        NVIDIA_VISIBLE_DEVICES="none",
    )
    for name in (
        "YOAO_PLUGIN_GPU_RESOURCE_ID",
        "YOAO_PLUGIN_GPU_UUID",
        "YOAO_PLUGIN_EXECUTION_MODE",
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256",
        "YOAO_PLUGIN_OCI_ARTIFACT",
        "YOAO_PLUGIN_IMAGE_ID",
        "YOAO_PLUGIN_MANAGED_MODEL_COMPATIBILITY",
        "YOAO_PLUGIN_QUALIFICATION_FILE",
        "YOAO_PLUGIN_QUALIFICATION_SHA256",
        "AAP_PLUGIN_TOKEN_FILE",
        "AAP_PLUGIN_DATA_DIR",
        "AAP_PLUGIN_DEVICE",
        "AAP_PLUGIN_ID",
        "AAP_PLUGIN_VERSION",
        "AAP_PLUGIN_REGISTRY_ID",
        "AAP_ROUTE_REGISTRY_ID",
        "AAP_PLUGIN_GPU_RESOURCE_ID",
        "AAP_PLUGIN_GPU_UUID",
        "AAP_PLUGIN_QUALIFICATION_FILE",
        "AAP_PLUGIN_QUALIFICATION_SHA256",
        # Sanctioned unprefixed backend env plus its retired AAP_-prefixed spelling:
        # the subprocess must not inherit either route-control or device authority.
        "ROUTE_CONTROL_TOKEN",
        "ROUTE_CONTROL_TOKEN_FILE",
        "GPU_PHYSICAL_DEVICE_TOKEN",
        "BACKEND_AUTH_DIR",
        "AAP_ROUTE_CONTROL_TOKEN",
        "AAP_ROUTE_CONTROL_TOKEN_FILE",
        "AAP_GPU_PHYSICAL_DEVICE_TOKEN",
        "AAP_BACKEND_AUTH_DIR",
        "AAP_BACKEND_AUTH_TOKEN",
        "YOLO_MANAGED_MODELS_TOKEN",
    ):
        env.pop(name, None)
    return env


def test_plugin_auth_managed_access_and_terminal_drain(tmp_path):
    env = _plugin_env(tmp_path)
    script = textwrap.dedent('''
        from pathlib import Path
        from fastapi.testclient import TestClient
        from yoao_inference_contract.plugin import PluginManifest, PluginModelCapability
        import os
        from yolo_plugin.catalog import catalog_sha256
        os.environ["YOAO_PLUGIN_ASSET_MANIFEST_SHA256"] = catalog_sha256()
        import main
        token = Path(os.environ["YOAO_PLUGIN_TOKEN_FILE"]).read_text()
        auth = {"Authorization": "Bearer " + token}
        with TestClient(main.app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["compute"]["configured_device"] == "cpu"
            assert client.get("/setup").status_code == 403
            assert client.get("/setup", headers={"Authorization": "Bearer wrong"}).status_code == 403
            setup = client.get("/setup", headers=auth)
            assert setup.status_code == 200
            assert setup.json()["plugin_identity"] == {"plugin_id": "yolo", "version": "0.1.0"}
            assert setup.json()["terminal_lifecycle"] == {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
            models = setup.json()["models"]
            cpu_manifest = PluginManifest.model_validate({
                "plugin_id": "yolo", "version": "0.1.0", "publisher": "test",
                "license": "NOASSERTION", "artifact": "example/yolo@sha256:" + "0" * 64,
                "sdk_compatibility": "0.1.0", "entrypoint": ["uvicorn"],
                "capabilities": ["inference"],
                "models": [{key: model[key] for key in PluginModelCapability.model_fields} for model in models],
                "pools": {"models": {"cap": 2}},
                "resource": {"device": "cpu", "memory_mb": 1024, "gpu_memory_mb": 0},
                "asset_manifest_sha256": catalog_sha256(), "allowed_asset_sources": [],
            })
            assert {model["id"] for model in models} == {
                "detect", "segment", "pose", "obb", "detect-world",
                "detect-yoloe", "segment-yoloe", "exemplar-yoloe", "track",
            }
            for model in models:
                assert model["resource_profile"]["device"] == cpu_manifest.resource.device
                for axis in model["supported_variants"]:
                    for variant in axis["variants"]:
                        if "vram_gb" in variant:
                            assert variant["vram_gb"] == cpu_manifest.resource.gpu_memory_mb
            assert health.json()["gpu_info"] is None
            assert health.json()["pool_topology"] == setup.json()["pool_topology"]
            assert set(health.json()["residency"]["pools"]) == set(setup.json()["pool_topology"])
            assert "managed_lifecycle" not in setup.json()
            profile = client.get("/managed-evaluation/profile", headers=auth)
            assert profile.status_code == 200, profile.text
            body = {"registry_id": os.environ["YOAO_PLUGIN_REGISTRY_ID"], "boot_id": health.json()["residency"]["boot_id"], "operation_id": "stop-1"}
            assert client.post("/lifecycle/terminal-drain", json=body).status_code == 403
            response = client.post("/lifecycle/terminal-drain", json=body, headers=auth)
            assert response.status_code == 200, response.text
            assert response.json()["unloaded"] is True
            assert client.post("/lifecycle/terminal-drain", json=body, headers=auth).json() == response.json()
            assert client.post("/warmup", json={"task": "detect", "variants": {"series": "yolo11", "size": "n"}}, headers=auth).status_code == 503
        os.environ["YOAO_PLUGIN_ASSET_MANIFEST_SHA256"] = "0" * 64
        try:
            with TestClient(main.app):
                raise AssertionError("mismatched catalog was accepted")
        except RuntimeError as exc:
            assert "asset manifest" in str(exc)
    ''')
    subprocess.run([sys.executable, "-c", script], env=env, check=True, timeout=90)


def test_uv_plan_starts_empty_and_uses_only_newly_verified_local_weights(tmp_path):
    env = _plugin_env(tmp_path)
    env.update(
        YOAO_PLUGIN_EXECUTION_MODE="uv_venv",
        YOAO_PLUGIN_ASSET_MANIFEST_SHA256="a" * 64,
        YOAO_PLUGIN_MANAGED_MODEL_COMPATIBILITY=json.dumps(
            [{"framework": "ultralytics", "format": None, "runtime_device": "cpu"}]
        ),
        YOLO_STRICT_OFFLINE="0",
        YOLO_MODEL_POOL_CAP="5",
        OMP_NUM_THREADS="1",
    )
    script = textwrap.dedent('''
        import hashlib
        import json
        import os
        from pathlib import Path
        import shutil
        import sys
        from fastapi.testclient import TestClient
        from PIL import Image

        root = Path(os.environ["YOAO_PLUGIN_DATA_DIR"])
        models = root / "models"
        token = Path(os.environ["YOAO_PLUGIN_TOKEN_FILE"]).read_text()
        auth = {"Authorization": "Bearer " + token}
        # Give the test its own installed catalog, never change a released digest.
        package = shutil.copytree("yolo_plugin", root.parent / "yolo_plugin")
        sys.path.insert(0, str(root.parent))

        def offline(event, args):
            if event == "socket.connect":
                raise AssertionError("network access during offline inference")

        sys.addaudithook(offline)
        import main
        with TestClient(main.app, headers=auth) as client:
            health = client.get("/health").json()
            setup = client.get("/setup").json()
            assert health["ready"] and not health["loaded"]
            assert health["compute"]["cpu_fallback_supported"] is False
            assert health["pool_topology"] == setup["pool_topology"] == {"models": {"cap": 2}}
            assert setup["managed_model_compatibility"] == json.loads(
                os.environ["YOAO_PLUGIN_MANAGED_MODEL_COMPATIBILITY"]
            )
            assert setup["runtime_info"]["device"] == "cpu"
            assert [entry["id"] for entry in setup["models"]] == ["detect", "segment"]
            for entry in setup["models"]:
                assert entry["resource_profile"]["device"] == "cpu"
                assert entry["variant_combinations"] == [["yolov8", "n"], ["yolo11", "n"]]
                assert entry["default_variants"] == {"series": "yolo11", "size": "n"}
            assert not models.exists()

            def warmup(task, series, size="n"):
                return client.post("/warmup", json={
                    "task": task, "variants": {"series": series, "size": size},
                })

            assert warmup("detect", "yolo11", "s").status_code == 422
            assert warmup("detect", "yolo-world", "s").status_code == 422
            assert warmup("pose", "yolo11").status_code == 422

            # Generate local, untrained checkpoints, without acquiring any official weights.
            import torch
            from ultralytics import YOLO
            from class_names import COCO80
            torch.set_num_threads(1)
            torch.manual_seed(1)
            catalog = package / "pretrained-assets.json"
            payload = json.loads(catalog.read_bytes())
            image = root / "sample.png"
            Image.new("RGB", (64, 64)).save(image)
            selections = []
            for item in payload["assets"]:
                series, task = item["model_family"], item["task"]
                if series not in ("yolov8", "yolo11") or item["model_size"] != "n":
                    continue
                source = root / item["filename"]
                model = YOLO(str(source.with_suffix(".yaml").name))
                model.model.names = dict(enumerate(COCO80))
                model.save(str(source))
                item["size_bytes"] = source.stat().st_size
                item["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
                selections.append((task, series, source, item["sha256"]))
            catalog.write_text(json.dumps(payload))

            for task, series, source, expected_sha in selections:
                target = models / source.name
                (root / "checkpoints" / source.name).write_bytes(b"legacy")
                assert warmup(task, series).status_code == 503
                models.mkdir(exist_ok=True)
                target.symlink_to(source)
                assert warmup(task, series).status_code == 503
                target.unlink()
                target.write_bytes(b"truncated")
                assert warmup(task, series).status_code == 503
                with target.open("wb") as handle:
                    handle.truncate(source.stat().st_size)
                assert warmup(task, series).status_code == 503
                source.replace(target)
                result = warmup(task, series)
                assert result.status_code == 200, result.text
                assert not result.json()["cache_hit"]
                reply = client.post("/predict", json={
                    "tasks": [{"id": 1, "file_path": str(image)}],
                    "context": {
                        "model_id": task, "task": task,
                        "model_variants": {"series": series, "size": "n"},
                    },
                })
                assert reply.status_code == 200, reply.text
                assert reply.json()["results"][0]["cache_hit"]
                if task == "detect":
                    metadata = client.get("/models/metadata").json()["models"]
                    assert {m["model_variants"]["series"] for m in metadata} == {"yolov8", "yolo11"}
                    assert any(m["artifact_sha256"] == expected_sha for m in metadata)
            assert len(selections) == 4
        with TestClient(main.app, headers=auth) as restarted:
            reboot = restarted.get("/health").json()
            assert not reboot["loaded"]
            assert reboot["residency"]["boot_id"] != health["residency"]["boot_id"]
            result = restarted.post("/warmup", json={
                "task": "segment", "variants": {"series": "yolo11", "size": "n"},
            })
            assert result.status_code == 200 and not result.json()["cache_hit"]
    ''')
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env, check=True, timeout=90,
    )


def test_qualification_weight_inventory_uses_actual_contained_bytes(tmp_path, monkeypatch):
    import main
    from yolo_plugin.qualification_inventory import prepare_inventory

    root = tmp_path / "plugin"
    root.mkdir()
    weight = root / "weights.pt"
    weight.write_bytes(b"actual weight")
    monkeypatch.setenv("YOAO_PLUGIN_DATA_DIR", str(root))
    monkeypatch.delenv("AAP_PLUGIN_DATA_DIR", raising=False)
    monkeypatch.delenv("AAP_PLUGIN_QUALIFICATION_WEIGHTS_JSON", raising=False)
    prepare_inventory(root, ["weights.pt"])
    assert main._plugin_qualification_weights(required=True) == [
        {"sha256": hashlib.sha256(b"actual weight").hexdigest(), "size_bytes": len(b"actual weight")}
    ]
    weight.write_bytes(b"modified")
    with pytest.raises(ValueError, match="differ from selected inventory"):
        main._plugin_qualification_weights(required=True)


def test_qualification_inventory_rejects_paths_outside_data(tmp_path):
    from yolo_plugin.qualification_inventory import prepare_inventory

    root = tmp_path / "plugin"
    root.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside")
    (root / "link.pt").symlink_to(outside)
    with pytest.raises(ValueError, match="inside the plugin data directory"):
        prepare_inventory(root, ["link.pt"])
    with pytest.raises(ValueError, match="canonical relative"):
        prepare_inventory(root, ["../outside.pt"])
