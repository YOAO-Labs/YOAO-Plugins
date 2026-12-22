#!/usr/bin/env python3
"""Build portable inference archives and a catalog overlay from one committed revision."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from urllib.request import urlopen
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLUGINS = ("rapidocr", "yolo")
RELEASES = "https://github.com/YOAO-Labs/YOAO-Plugins/releases/download"
WHEEL_PREFIX = "../../../.artifacts/python/first-party/"


def encoded(document):
    return (json.dumps(document, indent=2, ensure_ascii=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch_verified(url, sha):
    with urlopen(url, timeout=120) as response:
        data = response.read()
    if digest(data) != sha:
        raise ValueError(f"Publisher input digest mismatch: {url}")
    return data


def rapidocr_runtime(package, weights):
    # Upstream bundles three ONNX files, including an unselected classifier.
    if package["version"] != "3.9.0":
        raise ValueError("Review RapidOCR registry and license coverage before upgrading")
    (wheel,) = package["wheels"]
    sha = wheel["hash"].removeprefix("sha256:")
    upstream = fetch_verified(wheel["url"], sha)
    with zipfile.ZipFile(io.BytesIO(upstream)) as archive:
        registry = yaml.safe_load(archive.read("rapidocr/default_models.yaml"))
        pins = {
            (item["model_dir"], item["SHA256"])
            for version in registry["onnxruntime"].values()
            for component in version.values()
            for item in component.values()
        }
        if any((w["source_url"], w["sha256"]) not in pins for w in weights):
            raise ValueError("RapidOCR weight not covered by the locked default model registry")
        files = {
            name: archive.read(name)
            for name in archive.namelist()
            if not name.startswith("rapidocr/models/") and not name.endswith("/RECORD")
        }
    info = "rapidocr-3.9.0.dist-info"
    files[f"{info}/licenses/LICENSE"] = fetch_verified(
        "https://raw.githubusercontent.com/RapidAI/RapidOCR/v3.9.0/LICENSE",
        "3e0af25fdd06aa9586ae97adb00ea927ebe5a3805ac77d2d3a81ce5f55693333",
    )
    files[f"{info}/NOTICE"] = (
        f"YOAO removed bundled models from RapidOCR 3.9.0 (upstream wheel SHA-256: {sha}).\n"
        "Model attribution: PaddleOCR. https://rapidai.github.io/RapidOCRDocs/main/en/model_licenses/\n"
    ).encode()
    output = io.BytesIO()
    records = []
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(zipfile.ZipInfo(name), data)
            encoded_sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            records.append(f"{name},sha256={encoded_sha},{len(data)}\n")
        records.append(f"{info}/RECORD,,\n")
        archive.writestr(zipfile.ZipInfo(f"{info}/RECORD"), "".join(records))
    return output.getvalue()


def runtime_inputs(plugin, device, wheel, first_party, ocr_runtime, sdk_wheel):
    # Both installers run uv pip install -r requirements.lock in the unpacked directory.
    command = [
        "uv",
        "export",
        "--offline",
        "--frozen",
        "--no-dev",
        "--no-emit-project",
        "--no-header",
        "--no-annotate",
    ]
    if plugin.name == "rapidocr":
        command.extend(["--extra", device])
    exported = subprocess.check_output(command, cwd=plugin, text=True)
    plugin_wheel = wheel.read_bytes()
    files = {f"wheels/{wheel.name}": plugin_wheel}
    lock = f"./wheels/{wheel.name} --hash=sha256:{digest(plugin_wheel)}\n"
    for package in tomllib.loads((plugin / "uv.lock").read_text())["package"]:
        if package["name"] == "rapidocr":
            name = "wheels/rapidocr-3.9.0-1nomodels-py3-none-any.whl"
            files[name] = ocr_runtime
            pin = rf"(?m)^rapidocr==3\.9\.0\s+\\\s+--hash={re.escape(package['wheels'][0]['hash'])}$"
            exported, count = re.subn(pin, f"./{name} --hash=sha256:{digest(ocr_runtime)}", exported)
            if count != 1:
                raise ValueError("RapidOCR dependency does not match the locked wheel")
        # A global PyTorch index shadows unrelated PyPI pins under uv's first-index policy.
        registry = package["source"].get("registry")
        if registry and registry != "https://pypi.org/simple":
            lock += f"--find-links {registry.rstrip('/')}/{package['name']}/\n"
        path = package["source"].get("path")
        if not path or path not in exported:
            continue
        name = Path(path).name
        if path != WHEEL_PREFIX + name or not name.endswith(".whl"):
            raise ValueError(f"Unexpected local dependency: {path}")
        data = (first_party / name).read_bytes()
        if package["wheels"] != [{"filename": name, "hash": f"sha256:{digest(data)}"}]:
            raise ValueError(f"Wheel differs from {plugin.name}/uv.lock: {name}")
        if package["name"] == "yoao-plugin-sdk":
            # Only the standalone release uses the SDK built from the pinned source commit.
            if sdk_wheel.name != name or exported.count(digest(data)) != 1:
                raise ValueError("Unexpected Plugin-SDK wheel or exported hash")
            sdk = sdk_wheel.read_bytes()
            exported = exported.replace(digest(data), digest(sdk))
            data = sdk
        files[f"wheels/{name}"] = data
        exported = exported.replace(path, f"./wheels/{name}")
    if "../" in exported or "file:" in exported:
        raise ValueError(f"Non-portable dependency in {plugin.name} export")
    files["requirements.lock"] = (lock + exported).encode()
    return files


def bind_weight_plan(template, weights, publisher):
    extension = template["extension"]
    extension.pop("weights", None)
    selections = {}

    def add(model, variants, weight):
        key = model, tuple(sorted(variants.items()))
        selection = selections.setdefault(
            key, {"model_id": model, "variants": variants, "asset_free": False, "assets": []}
        )
        selection["assets"].append({k: weight[k] for k in ("path", "size_bytes", "sha256")})

    if template["plugin_id"] == "rapidocr":
        descriptor = json.loads((publisher / "rapidocr-pretrained-assets.json").read_bytes())
        assets = {f"models/{a['path']}": a for a in descriptor["assets"]}
        for weight in weights:
            asset = assets[weight["path"]]
            if (
                any(asset[k] != weight[k] for k in ("sha256", "size_bytes"))
                or asset["source"] != weight["source_url"]
            ):
                raise ValueError(f"Runtime and catalog disagree for {weight['path']}")
            for model in asset["models"]:
                add(model["model_id"], model["variants"], weight)
    else:
        template["capabilities"] = [c for c in template["capabilities"] if c not in ("pose", "obb")]
        extension["models"] = [m for m in extension["models"] if m["id"] in ("detect", "segment")]
        for model in extension["models"]:
            if model["id"] == "segment":
                model["supported_geometric_outputs"] = ["polygon"]
        for weight in weights:
            match = re.fullmatch(r"models/(yolov8|yolo11)(n)(-seg)?\.pt", weight["path"])
            if not match:
                raise ValueError(f"No published variant for {weight['path']}")
            series, size, seg = match.groups()
            add("segment" if seg else "detect", {"series": series, "size": size}, weight)
    plan = {"weights": weights, "selections": list(selections.values())}
    extension["weight_plan"] = plan
    extension["asset_manifest_sha256"] = digest(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    )


def package_manifest(template, target, lock_sha):
    device = target["device"]
    gpu_memory_mb = 0 if device == "cpu" else 2048
    internal = {key: value for key, value in target.items() if key not in ("package_url", "package_sha256")}
    internal.update(lockfile="requirements.lock", lockfile_sha256=lock_sha)
    extension = dict(
        template["extension"],
        execution_mode="uv_venv",
        compute={"device": device, "gpu_memory_mb": gpu_memory_mb},
        lockfile="requirements.lock",
        lockfile_sha256=lock_sha,
        target_artifacts=[internal],
        managed_model_compatibility=[
            dict(item, runtime_device=device)
            for item in template["extension"].get("managed_model_compatibility", [])
        ],
    )
    if target.get("python_version"):
        extension["python_version"] = target["python_version"]
    return dict(
        template,
        entrypoint=list(target["entrypoint"]),
        extension=extension,
    )


def build_plugin(plugin, publisher, first_party, revision, output, sdk_wheel):
    catalog = json.loads((plugin / "catalog-artifacts.json").read_bytes())
    template = json.loads((plugin / "manifest.json").read_bytes())
    version = tomllib.loads((plugin / "pyproject.toml").read_text())["project"]["version"]
    if template["plugin_id"] != plugin.name or template["version"] != version:
        raise ValueError(f"Inconsistent plugin identity: {plugin.name} {version}")
    targets = [t for t in catalog["target_artifacts"] if t["execution_mode"] == "uv_venv"]
    if not targets or not catalog.get("weights"):
        raise ValueError(f"Missing uv targets or weights: {plugin.name}")
    bind_weight_plan(template, catalog["weights"], publisher)
    ocr_runtime = None
    if plugin.name == "rapidocr":
        packages = tomllib.loads((plugin / "uv.lock").read_text())["package"]
        ocr_runtime = rapidocr_runtime(
            next(p for p in packages if p["name"] == "rapidocr"), catalog["weights"]
        )
    (wheel,) = publisher.glob(f"yoao_{plugin.name}_plugin-{version}-*.whl")
    overlay = output / "catalog" / "plugins" / "inference" / plugin.name
    profiles = {}
    for target in targets:
        device = target["device"]
        if device not in ("cpu", "cuda") or not target.get("entrypoint"):
            raise ValueError(f"Unsupported device or entrypoint: {plugin.name} {device}")
        profile = device if plugin.name == "rapidocr" else "runtime"
        lock_path = f"uv/{profile}/requirements.lock"
        if profile not in profiles:
            files = runtime_inputs(plugin, device, wheel, first_party, ocr_runtime, sdk_wheel)
            (overlay / lock_path).parent.mkdir(parents=True, exist_ok=True)
            (overlay / lock_path).write_bytes(files["requirements.lock"])
            profiles[profile] = files
        files = profiles[profile]
        lock_sha = digest(files["requirements.lock"])
        manifest = package_manifest(template, target, lock_sha)
        name = f"{plugin.name}-{version}-{target['os']}-{target['arch']}-{device}.zip"
        archive = output / "release" / name
        with zipfile.ZipFile(archive, "x") as package:
            package.writestr(zipfile.ZipInfo("manifest.json"), encoded(manifest))
            for path, data in sorted(files.items()):
                package.writestr(zipfile.ZipInfo(path), data)
        target.update(
            lockfile=lock_path,
            lockfile_sha256=lock_sha,
            package_url=f"{RELEASES}/uv-{revision}/{name}",
            package_sha256=digest(archive.read_bytes()),
        )
    (overlay / "catalog-artifacts.json").write_bytes(encoded(catalog))
    return [f"{t['package_sha256']}  {Path(t['package_url']).name}\n" for t in targets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Full source commit SHA")
    parser.add_argument("--wheels", type=Path, required=True, help="Staged first-party inference wheels")
    parser.add_argument("--sdk-wheel", type=Path, required=True, help="Pinned standalone Plugin-SDK wheel")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision requires a full commit SHA")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    release = output / "release"
    release.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        publisher = Path(tmp) / "publisher"
        source = Path(tmp) / "source"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/build-plugin-artifacts.py"),
                "--revision",
                args.revision,
                "--output",
                str(publisher),
                *[arg for slug in PLUGINS for arg in ("--plugin", slug)],
            ],
            check=True,
        )
        with tarfile.open(publisher / "plugin-source.tar") as archive:
            archive.extractall(source, filter="data")
        checksums = []
        for slug in PLUGINS:
            checksums.extend(
                build_plugin(
                    source / "plugins/inference" / slug, publisher, args.wheels, args.revision, output, args.sdk_wheel
                )
            )
        shutil.copytree(output / "catalog", source, dirs_exist_ok=True)
        subprocess.run([sys.executable, str(source / "scripts/validate-catalog.py"), "--write"], check=True)
        shutil.copyfile(source / "catalog-index.json", output / "catalog/catalog-index.json")
    (release / "SHA256SUMS").write_text("".join(checksums))


if __name__ == "__main__":
    main()
