#!/usr/bin/env python3
"""Build portable inference archives and a catalog overlay from one committed revision."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from urllib.request import urlopen
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLUGINS = ("rapidocr", "yolo", "libreyolo")
DISPLAY_LABELS = {
    "rapidocr": "RapidOCR",
    "yolo": "YOLO",
    "libreyolo": "LibreYOLO",
}
RELEASES = "https://github.com/YOAO-Labs/YOAO-Plugins/releases/download"
WHEEL_PREFIX = "../../../.artifacts/python/first-party/"
RELEASE_TAG_RE = re.compile(r"^(?:catalog|uv)-[A-Za-z0-9._-]+$")
ICON_EXTENSIONS = (".png", ".webp", ".svg")
MAX_ICON_BYTES = 65536


def load_plugin_icon(plugin_dir, icon_rel):
    """Validate and load an optional declared manifest icon without symlink traversal."""
    if icon_rel is None:
        return None
    if type(icon_rel) is not str:
        raise ValueError(f"Plugin icon must be a relative path string: {icon_rel!r}")
    if (
        not icon_rel
        or icon_rel != icon_rel.strip()
        or len(icon_rel) > 128
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in icon_rel)
    ):
        raise ValueError(f"Plugin icon path must be 1..128 printable characters: {icon_rel!r}")
    if (
        icon_rel.startswith("/")
        or icon_rel.startswith("~")
        or icon_rel.endswith("/")
        or "\\" in icon_rel
        or ":" in icon_rel
        or "?" in icon_rel
        or "#" in icon_rel
        or "//" in icon_rel
    ):
        raise ValueError(f"Plugin icon must be a canonical relative POSIX path: {icon_rel!r}")
    parts = icon_rel.split("/")
    if any(not part or part in {".", ".."} for part in parts):
        raise ValueError(f"Plugin icon must not contain empty, '.', or '..' segments: {icon_rel!r}")
    filename = parts[-1]
    lower_name = filename.lower()
    matched_ext = next((ext for ext in ICON_EXTENSIONS if lower_name.endswith(ext)), None)
    if matched_ext is None or len(filename) <= len(matched_ext):
        raise ValueError(f"Plugin icon must end with .png, .webp, or .svg: {icon_rel!r}")
    resolved_root = plugin_dir.resolve()
    cursor = plugin_dir
    for part in parts:
        cursor = cursor / part
        try:
            st = cursor.lstat()
        except OSError as exc:
            raise ValueError(f"Plugin icon not found inside plugin directory: {icon_rel}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Plugin icon path must not contain symlinks: {icon_rel}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Plugin icon must be a regular file: {icon_rel}")
    resolved_icon = cursor.resolve()
    if not resolved_icon.is_relative_to(resolved_root):
        raise ValueError(f"Plugin icon escapes plugin directory: {icon_rel}")
    if st.st_size < 1 or st.st_size > MAX_ICON_BYTES:
        raise ValueError(
            f"Plugin icon size {st.st_size} bytes outside 1..{MAX_ICON_BYTES}: {icon_rel}"
        )
    data = cursor.read_bytes()
    if not (1 <= len(data) <= MAX_ICON_BYTES):
        raise ValueError(
            f"Plugin icon size {len(data)} bytes outside 1..{MAX_ICON_BYTES}: {icon_rel}"
        )
    return icon_rel, data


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


def runtime_inputs(plugin, device, wheel, first_party, ocr_runtime, publisher):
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
        directory = package["source"].get("directory")
        if directory and plugin.name == "libreyolo" and directory == "native":
            dist_prefix = package["name"].replace("-", "_")
            (native_wheel,) = publisher.glob(f"{dist_prefix}-{package['version']}-*.whl")
            native_data = native_wheel.read_bytes()
            rel_wheel = f"wheels/{native_wheel.name}"
            files[rel_wheel] = native_data
            exported, count = re.subn(
                rf"(?m)^\./{re.escape(directory)}$",
                f"./{rel_wheel} --hash=sha256:{digest(native_data)}",
                exported,
            )
            if count != 1:
                raise ValueError(f"Unexpected directory dependency export for {package['name']}")
            continue
        path = package["source"].get("path")
        if not path or path not in exported:
            continue
        name = Path(path).name
        if path != WHEEL_PREFIX + name or not name.endswith(".whl"):
            raise ValueError(f"Unexpected local dependency: {path}")
        data = (first_party / name).read_bytes()
        if package["wheels"] != [{"filename": name, "hash": f"sha256:{digest(data)}"}]:
            raise ValueError(f"Wheel differs from {plugin.name}/uv.lock: {name}")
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
    elif template["plugin_id"] == "libreyolo":
        descriptor = json.loads((publisher / "libreyolo-pretrained-assets.json").read_bytes())
        assets = {f"models/{a['filename']}": a for a in descriptor["assets"]}
        template["capabilities"] = [c for c in template["capabilities"] if c != "managed_models"]
        extension["managed_model_compatibility"] = []
        for weight in weights:
            asset = assets.get(weight["path"])
            if (
                asset is None
                or any(asset[k] != weight[k] for k in ("sha256", "size_bytes", "source_url"))
            ):
                raise ValueError(f"Runtime and catalog disagree for {weight['path']}")
            add("detect", {"series": "yolov9", "size": asset["size"]}, weight)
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


def build_plugin(plugin, publisher, first_party, release_tag, output):
    catalog = json.loads((plugin / "catalog-artifacts.json").read_bytes())
    template = json.loads((plugin / "manifest.json").read_bytes())
    version = tomllib.loads((plugin / "pyproject.toml").read_text())["project"]["version"]
    if template["plugin_id"] != plugin.name or template["version"] != version:
        raise ValueError(f"Inconsistent plugin identity: {plugin.name} {version}")
    icon_entry = load_plugin_icon(plugin, template.get("icon"))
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
            files = runtime_inputs(plugin, device, wheel, first_party, ocr_runtime, publisher)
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
            if icon_entry is not None:
                icon_rel, icon_bytes = icon_entry
                if icon_rel == "manifest.json" or icon_rel in files:
                    raise ValueError(f"Plugin icon path collides with archive entry: {icon_rel}")
                package.writestr(zipfile.ZipInfo(icon_rel), icon_bytes)
            for path, data in sorted(files.items()):
                package.writestr(zipfile.ZipInfo(path), data)
        target.update(
            lockfile=lock_path,
            lockfile_sha256=lock_sha,
            package_url=f"{RELEASES}/{release_tag}/{name}",
            package_sha256=digest(archive.read_bytes()),
        )
    (overlay / "catalog-artifacts.json").write_bytes(encoded(catalog))
    checksums = [f"{t['package_sha256']}  {Path(t['package_url']).name}\n" for t in targets]
    summary = {
        "plugin_id": plugin.name,
        "label": DISPLAY_LABELS.get(plugin.name, template.get("display_name", plugin.name)),
        "version": version,
        "targets": [f"{t['os']}/{t['arch']}/{t['device']}" for t in targets],
    }
    return checksums, summary


def build_release_metadata(release_tag, revision, summaries):
    date_match = re.match(r"^(?:catalog|uv)-(\d{4})\.(\d{2})\.(\d{2})(?:-(\d+))?$", release_tag)
    if date_match:
        year, month, day, seq = date_match.groups()
        date_label = f"{year}.{month}.{day}" + (f" #{seq}" if seq else "")
    else:
        date_label = release_tag
    title = f"YOAO Plugins Catalog {date_label}"
    bullet_lines = [
        f"- **{item['label']}** `{item['version']}` ({', '.join(item['targets'])})"
        for item in summaries
    ]
    notes = (
        "Incremental official plugin package batch referenced by the top-level `catalog-index.json`.\n\n"
        "### Updated plugins in this batch\n\n"
        + "\n".join(bullet_lines)
        + f"\n\n- **Source revision**: `{revision}`\n"
        + "- **Integrity**: Verify archives with `sha256sum -c SHA256SUMS`.\n\n"
        + "> Unchanged plugins in `catalog-index.json` remain pinned to their existing published Release URLs.\n"
        + "> Model weights are never bundled; they are fetched on demand and verified by SHA-256 before loading.\n"
    )
    return {
        "tag": release_tag,
        "revision": revision,
        "title": title,
        "notes": notes,
        "plugins": summaries,
    }


def resolve_selected_plugins(raw_plugins):
    if not raw_plugins:
        return list(PLUGINS)
    selected = []
    for item in raw_plugins:
        for slug in item.split(","):
            cleaned = slug.strip()
            if not cleaned:
                continue
            if cleaned not in PLUGINS:
                raise ValueError(f"Unsupported plugin slug: {cleaned!r} (valid: {', '.join(PLUGINS)})")
            if cleaned not in selected:
                selected.append(cleaned)
    if not selected:
        raise ValueError("At least one plugin slug must be selected")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Full source commit SHA")
    parser.add_argument(
        "--release-tag",
        default="",
        help="GitHub Release tag (must start with catalog- or uv-; defaults to catalog-YYYY.MM.DD)",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Optional plugin slug(s) to package incrementally (comma-separated or repeatable; omit for all)",
    )
    parser.add_argument("--wheels", type=Path, required=True, help="Staged first-party inference wheels")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision requires a full commit SHA")
    try:
        selected_plugins = resolve_selected_plugins(args.plugin)
    except ValueError as exc:
        parser.error(str(exc))
    release_tag = args.release_tag or f"catalog-{datetime.now(timezone.utc).strftime('%Y.%m.%d')}"
    if not RELEASE_TAG_RE.fullmatch(release_tag):
        parser.error("--release-tag must match ^(?:catalog|uv)-[A-Za-z0-9._-]+$")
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
                *[arg for slug in selected_plugins for arg in ("--plugin", slug)],
            ],
            check=True,
        )
        with tarfile.open(publisher / "plugin-source.tar") as archive:
            archive.extractall(source, filter="data")
        checksums = []
        summaries = []
        for slug in selected_plugins:
            plugin_checksums, summary = build_plugin(
                source / "plugins/inference" / slug, publisher, args.wheels, release_tag, output
            )
            checksums.extend(plugin_checksums)
            summaries.append(summary)
        shutil.copytree(output / "catalog", source, dirs_exist_ok=True)
        subprocess.run([sys.executable, str(source / "scripts/validate-catalog.py"), "--write"], check=True)
        shutil.copyfile(source / "catalog-index.json", output / "catalog/catalog-index.json")
    (release / "SHA256SUMS").write_text("".join(sorted(checksums)))
    metadata = build_release_metadata(release_tag, args.revision, summaries)
    (output / "release-metadata.json").write_bytes(encoded(metadata))


if __name__ == "__main__":
    main()
