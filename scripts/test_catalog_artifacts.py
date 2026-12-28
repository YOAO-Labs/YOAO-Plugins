"""Tests for official YOAO-Plugins catalog index, target matrices, and lockfile digests."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit
import zipfile

import pytest
from yoao_plugin_sdk.manifest import validate_manifest_dict

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = ROOT / "scripts" / "validate-catalog.py"
UV_PACKAGER_PATH = ROOT / "scripts" / "build-uv-packages.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_validator():
    return _load_module("validate_catalog", VALIDATOR_PATH)


def _load_uv_packager():
    return _load_module("build_uv_packages", UV_PACKAGER_PATH)


def test_catalog_index_and_all_manifests_are_valid_and_in_sync() -> None:
    validator = _load_validator()
    index = validator.build_catalog_index(ROOT)
    assert index["schema_version"] == 1
    by_id = {item["plugin_id"]: item for item in index["plugins"]}

    assert len(index["plugins"]) == 13
    for entry in index["plugins"]:
        assert entry.get("manifest_file") == "manifest.json"
        assert "uv_manifest_file" not in entry
        icon_rel = entry.get("icon")
        icon_sha = entry.get("icon_sha256")
        assert isinstance(icon_rel, str) and icon_rel.endswith((".png", ".webp", ".svg")), (
            f"{entry['plugin_id']} missing valid icon declaration"
        )
        assert isinstance(icon_sha, str) and re.fullmatch(r"[0-9a-f]{64}", icon_sha), (
            f"{entry['plugin_id']} missing valid icon_sha256"
        )
        plugin_dir = ROOT / entry["repo_path"]
        manifest_doc = json.loads((plugin_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_doc.get("icon") == icon_rel
        icon_path = plugin_dir / icon_rel
        assert icon_path.is_file() and not icon_path.is_symlink()
        icon_bytes = icon_path.read_bytes()
        assert 1 <= len(icon_bytes) <= 65536
        assert hashlib.sha256(icon_bytes).hexdigest() == icon_sha

    for inference_id in ("ultralytics-yolo", "rapidocr", "sam3", "grounded-sam2", "onnxtools", "libreyolo"):
        assert inference_id in by_id, f"missing {inference_id} in catalog index"
        assert by_id[inference_id]["extension_point"] == "inference"
        assert by_id[inference_id]["protocol_version"] == "yoao-inference/v2"

    for required in ("rapidocr", "ultralytics-yolo", "libreyolo", "yoao.trainer.ultralytics-yolo"):
        assert required in by_id, f"missing {required} in catalog index"
        entry = by_id[required]
        assert entry.get("target_artifacts"), f"{required} missing target_artifacts"
        assert entry.get("lockfile") and entry.get("lockfile_sha256")
    assert by_id["yoao.trainer.libreyolo"].get("lockfile") and by_id["yoao.trainer.libreyolo"].get("lockfile_sha256")

    rapidocr = by_id["rapidocr"]
    assert len(rapidocr["weights"]) == 13
    assert all(w["license"] == "Apache-2.0" and w["auth_scope"] == "public" for w in rapidocr["weights"])
    assert {Path(w["path"]).name for w in rapidocr["weights"] if w["redistributable"]} == {
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
    }
    assert {t["execution_mode"] for t in rapidocr["target_artifacts"]} == {"uv_venv"}

    yolo = by_id["ultralytics-yolo"]
    assert len(yolo["weights"]) >= 2
    assert all(
        w["redistributable"] is False and w["auth_scope"] == "license:agpl-3.0" for w in yolo["weights"]
    )
    assert {t["execution_mode"] for t in yolo["target_artifacts"]} == {"uv_venv"}

    libreyolo = by_id["libreyolo"]
    assert len(libreyolo["weights"]) == 4
    assert all(
        w["license"] == "MIT" and w["redistributable"] is False and w["auth_scope"] == "public"
        for w in libreyolo["weights"]
    )
    assert {t["execution_mode"] for t in libreyolo["target_artifacts"]} == {"uv_venv"}

    assert len(by_id["yoao.trainer.ultralytics-yolo"]["entrypoint_digest"]) == 64
    assert {t["execution_mode"] for t in by_id["yoao.trainer.ultralytics-yolo"]["target_artifacts"]} == {"uv_venv"}
    assert len(by_id["yoao.trainer.libreyolo"]["entrypoint_digest"]) == 64
    assert "target_artifacts" not in by_id["yoao.trainer.libreyolo"]
    assert "ghcr.io/yoao-labs/" not in json.dumps(index)

    assert (ROOT / "catalog-index.json").is_file()
    on_disk = json.loads((ROOT / "catalog-index.json").read_text(encoding="utf-8"))
    assert on_disk == index


def test_inference_and_trainer_dockerfiles_stamp_valid_v1_manifest_and_icon_labels() -> None:
    inference_dockerfiles = sorted(
        p
        for p in (ROOT / "plugins" / "inference").glob("*/Dockerfile*")
        if p.name in {"Dockerfile", "Dockerfile.cpu"}
    )
    trainer_dockerfiles = sorted(
        p for p in (ROOT / "plugins" / "trainer").glob("*/Dockerfile")
    )
    assert len(inference_dockerfiles) == 6
    assert len(trainer_dockerfiles) == 2

    for df in [*inference_dockerfiles, *trainer_dockerfiles]:
        plugin_dir = df.parent
        text = df.read_text(encoding="utf-8")
        match = re.search(r"^LABEL\s+io\.yoao\.plugin\.manifest='([^']+)'\s*$", text, re.MULTILINE)
        assert match is not None, f"{df} missing io.yoao.plugin.manifest label"
        embedded = json.loads(match.group(1))
        parsed = validate_manifest_dict(embedded)
        assert parsed.manifest_schema == "yoao-extension-manifest/v1"
        if df in inference_dockerfiles:
            assert parsed.extension_point == "inference"
            assert parsed.extension["execution_mode"] == "container"
        else:
            assert parsed.extension_point == "trainer"

        disk_manifest = json.loads((plugin_dir / "manifest.json").read_text(encoding="utf-8"))
        assert parsed.icon is not None and parsed.icon == disk_manifest["icon"]

        icon_match = re.search(r"^LABEL\s+io\.yoao\.plugin\.icon='([^']+)'\s*$", text, re.MULTILINE)
        assert icon_match is not None, f"{df} missing io.yoao.plugin.icon label"
        raw_icon_b64 = icon_match.group(1)
        assert len(raw_icon_b64) <= 90_000
        decoded = base64.b64decode(raw_icon_b64.encode("ascii"), validate=True)
        expected_bytes = (plugin_dir / parsed.icon).read_bytes()
        assert decoded == expected_bytes


def test_build_uv_packages_packs_declared_icon_and_rejects_invalid_icons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packager = _load_uv_packager()
    validator = _load_validator()

    plugin_dir = tmp_path / "plugins" / "inference" / "ultralytics-yolo"
    plugin_dir.mkdir(parents=True)
    icon_bytes = b"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'/>"
    (plugin_dir / "icon.svg").write_bytes(icon_bytes)
    (plugin_dir / "pyproject.toml").write_text('[project]\nname = "yoao-ultralytics-yolo-plugin"\nversion = "0.1.0"\n')
    (plugin_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_schema": "yoao-extension-manifest/v1",
                "extension_point": "inference",
                "plugin_id": "ultralytics-yolo",
                "version": "0.1.0",
                "publisher": "YOAO Official",
                "license": "MIT",
                "protocol_version": "yoao-inference/v2",
                "capabilities": ["inference", "detection"],
                "icon": "icon.svg",
                "extension": {
                    "execution_mode": "container",
                    "models": [
                        {
                            "id": "detect",
                            "task": "detect",
                            "is_interactive": False,
                            "supported_prompts": ["none"],
                            "supported_inputs": ["full_image"],
                            "supported_geometric_outputs": ["bbox"],
                        }
                    ],
                    "pools": {"models": {"cap": 1}},
                    "compute": {"device": "cpu", "gpu_memory_mb": 0},
                },
            }
        ),
        encoding="utf-8",
    )
    (plugin_dir / "catalog-artifacts.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "weights": [
                    {
                        "id": "yolov8n",
                        "path": "models/yolov8n.pt",
                        "size_bytes": 123,
                        "sha256": "a" * 64,
                        "license": "AGPL-3.0-only",
                        "redistributable": False,
                        "auth_scope": "license:agpl-3.0",
                        "source_url": "https://example.com/yolov8n.pt",
                    }
                ],
                "target_artifacts": [
                    {
                        "os": "linux",
                        "arch": "amd64",
                        "device": "cpu",
                        "execution_mode": "uv_venv",
                        "python_version": "3.11",
                        "entrypoint": ["uvicorn", "main:app"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    publisher = tmp_path / "publisher"
    publisher.mkdir()
    wheel_path = publisher / "yoao_ultralytics_yolo_plugin-0.1.0-py3-none-any.whl"
    wheel_path.write_bytes(b"wheel-bytes")
    output = tmp_path / "output"
    (output / "release").mkdir(parents=True)

    monkeypatch.setattr(
        packager,
        "runtime_inputs",
        lambda *_args, **_kwargs: {
            "requirements.lock": b"./wheels/yoao_ultralytics_yolo_plugin-0.1.0-py3-none-any.whl\n",
            "wheels/yoao_ultralytics_yolo_plugin-0.1.0-py3-none-any.whl": b"wheel-bytes",
        },
    )

    checksums, summary = packager.build_plugin(
        plugin_dir, publisher, "catalog-2026.12.28", output
    )
    assert len(checksums) == 1
    assert summary["plugin_id"] == "ultralytics-yolo"
    archive = output / "release" / "ultralytics-yolo-0.1.0-linux-amd64-cpu.zip"
    assert packager.resolve_selected_plugins(["rapidocr, ultralytics-yolo"]) == ["rapidocr", "ultralytics-yolo"]
    assert packager.resolve_selected_plugins([]) == list(packager.PLUGINS)
    meta = packager.build_release_metadata("catalog-2026.12.28", "a" * 40, [summary])
    assert meta["title"] == "YOAO Plugins Catalog 2026.12.28"
    with zipfile.ZipFile(archive) as package:
        assert set(package.namelist()) == {
            "manifest.json",
            "icon.svg",
            "requirements.lock",
            "wheels/yoao_ultralytics_yolo_plugin-0.1.0-py3-none-any.whl",
        }
        packed_manifest = json.loads(package.read("manifest.json"))
        assert packed_manifest["icon"] == "icon.svg"
        assert package.read("icon.svg") == icon_bytes

    # Missing icon rejected
    with pytest.raises(ValueError, match="not found"):
        packager.load_plugin_icon(plugin_dir, "missing.png")
    with pytest.raises(ValueError, match="not found"):
        validator._verify_icon(plugin_dir, "missing.png", "test")

    # Symlink icon (file and intermediate directory) rejected
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    symlink_icon = plugin_dir / "link.png"
    symlink_icon.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        packager.load_plugin_icon(plugin_dir, "link.png")
    with pytest.raises(ValueError, match="symlink"):
        validator._verify_icon(plugin_dir, "link.png", "test")

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "nested.svg").write_bytes(icon_bytes)
    (plugin_dir / "symdir").symlink_to(outside_dir)
    with pytest.raises(ValueError, match="symlink"):
        packager.load_plugin_icon(plugin_dir, "symdir/nested.svg")
    with pytest.raises(ValueError, match="symlink"):
        validator._verify_icon(plugin_dir, "symdir/nested.svg", "test")

    # Empty and oversized icons rejected
    (plugin_dir / "empty.png").write_bytes(b"")
    (plugin_dir / "huge.png").write_bytes(b"x" * 65537)
    for bad_name in ("empty.png", "huge.png"):
        with pytest.raises(ValueError, match="outside 1..65536"):
            packager.load_plugin_icon(plugin_dir, bad_name)
        with pytest.raises(ValueError, match="outside 1..65536"):
            validator._verify_icon(plugin_dir, bad_name, "test")

    # Path traversal and invalid extension rejected
    for bad_path in ("../outside.png", "/abs.png", "icon.jpg", ".png"):
        with pytest.raises(ValueError):
            packager.load_plugin_icon(plugin_dir, bad_path)
        with pytest.raises(ValueError):
            validator._verify_icon(plugin_dir, bad_path, "test")


@pytest.mark.skipif("UV_RELEASE_DIR" not in os.environ, reason="requires built release archives")
def test_catalog_resolves_complete_portable_packages():
    release = Path(os.environ["UV_RELEASE_DIR"])
    first_party_pins = {}
    for line in (ROOT / "scripts/first-party-requirements.lock").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        spec, hash_opt = line.split(" --hash=sha256:", 1)
        pkg_name, pkg_ver = spec.split("==", 1)
        first_party_pins[pkg_name] = (pkg_ver, hash_opt)
    assert set(first_party_pins) == {"yoao-plugin-sdk", "yoao-sdk"}
    index = json.loads((ROOT / "catalog-index.json").read_bytes())
    packages = set()
    for plugin in index["plugins"]:
        if plugin["extension_point"] != "inference":
            continue
        for target in plugin.get("target_artifacts", []):
            if target["execution_mode"] != "uv_venv":
                continue
            url = urlsplit(target["package_url"])
            assert url.scheme == "https" and url.netloc == "github.com"
            assert re.match(
                r"^/YOAO-Labs/YOAO-Plugins/releases/download/(?:catalog|uv)-",
                url.path,
            )
            archive = release / Path(url.path).name
            if not archive.is_file():
                continue
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == target["package_sha256"]
            with zipfile.ZipFile(archive) as package:
                manifest = json.loads(package.read("manifest.json"))
                validate_manifest_dict(manifest)
                assert manifest["extension"]["execution_mode"] == "uv_venv"
                assert manifest["extension"]["lockfile"] == "requirements.lock"
                ext = manifest["extension"]
                lock = package.read("requirements.lock")
                lock_text = lock.decode()
                for pkg_name, (pkg_ver, pkg_sha) in first_party_pins.items():
                    assert f"{pkg_name}=={pkg_ver}" in lock_text
                    assert f"--hash=sha256:{pkg_sha}" in lock_text
                assert lock == (ROOT / plugin["repo_path"] / target["lockfile"]).read_bytes()
                assert (
                    hashlib.sha256(lock).hexdigest()
                    == ext["lockfile_sha256"]
                    == target["lockfile_sha256"]
                )
                assert manifest["manifest_schema"] == "yoao-extension-manifest/v1"
                assert manifest["extension_point"] == "inference"
                assert manifest["plugin_id"] == plugin["plugin_id"]
                assert manifest["version"] == plugin["version"]
                assert manifest["entrypoint"] == target["entrypoint"]
                assert ext["compute"]["device"] == target["device"]
                assert (ext["compute"]["gpu_memory_mb"] > 0) == (target["device"] == "cuda")
                (inner,) = ext["target_artifacts"]
                for key in ("os", "arch", "device", "execution_mode", "python_version"):
                    assert inner[key] == target[key]
                assert "package_url" not in inner and "package_sha256" not in inner
                assert b"../" not in lock and b"file:" not in lock
                wheels = {
                    line.split()[0][2:] for line in lock_text.splitlines() if line.startswith("./wheels/")
                }
                icon_rel = manifest.get("icon")
                assert icon_rel == plugin["icon"]
                expected_entries = {"requirements.lock", "manifest.json", icon_rel, *wheels}
                assert set(package.namelist()) == expected_entries
                assert package.read(icon_rel) == (ROOT / plugin["repo_path"] / icon_rel).read_bytes()
                assert all(name.endswith(".whl") for name in wheels)
                for name in wheels:
                    assert hashlib.sha256(package.read(name)).hexdigest().encode() in lock
                plan = ext["weight_plan"]
                assert plan["weights"] == plugin["weights"]
                assert "weights" not in ext
                assert {s["model_id"] for s in plan["selections"]} == {m["id"] for m in ext["models"]}
                assert {asset["path"] for s in plan["selections"] for asset in s["assets"]} == {
                    w["path"] for w in plugin["weights"]
                }
                if plugin["plugin_id"] == "rapidocr":
                    assert b"rapidocr==" not in lock
                    (runtime,) = [name for name in wheels if name.startswith("wheels/rapidocr-")]
                    with zipfile.ZipFile(io.BytesIO(package.read(runtime))) as wheel:
                        assert not any(name.endswith(".onnx") for name in wheel.namelist())
                        assert any(name.endswith("licenses/LICENSE") for name in wheel.namelist())
                    assert all(len(s["assets"]) == 3 for s in plan["selections"])
                    assert (b"onnxruntime-gpu==" in lock) == (target["device"] == "cuda")
                    for dep in (b"nvidia-cuda-runtime-cu12", b"nvidia-cufft-cu12", b"nvidia-curand-cu12"):
                        assert (dep + b"==" in lock) == (target["device"] == "cuda")
                    assert (b"onnxruntime==" in lock) == (target["device"] == "cpu")
                elif plugin["plugin_id"] == "libreyolo":
                    assert any(name.startswith("wheels/yoao_libreyolo_native-") for name in wheels)
                    assert ext["managed_model_compatibility"] == []
                    assert "managed_models" not in manifest["capabilities"]
                    assert len(plan["selections"]) == 4
                    assert all(len(s["assets"]) == 1 for s in plan["selections"])
                else:
                    assert len(plan["selections"]) == 4
                    assert all(len(s["assets"]) == 1 for s in plan["selections"])
            packages.add(archive)
    assert packages == set(release.glob("*.zip"))
    assert packages
