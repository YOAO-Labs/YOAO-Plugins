"""Pinned asset selection and verification for the RapidOCR plugin image."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import catalog
import pretrained_manifest
from download_models import MANIFEST


def _known_assets() -> dict[str, str]:
    return {
        f"{version}/{component}/{url.rsplit('/', 1)[-1]}": digest
        for version, component, url, digest in MANIFEST
    }


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class OnDemandAssets:
    """Resolve advertised variants independently of which files have arrived."""

    def __init__(self, data_dir: Path) -> None:
        self.models_dir = data_dir.resolve() / "models"
        assets = pretrained_manifest.descriptor()["assets"]
        self._pins = {
            self.models_dir / asset["path"]: (asset["size_bytes"], asset["sha256"])
            for asset in assets
        }
        self._axes = {
            model["model_id"]: model["variants"].keys()
            for asset in assets
            for model in asset["models"]
        }
        self._verified: dict[Path, tuple[int, ...]] = {}
        self._lock = threading.Lock()

    def resolve(
        self, model_id: str, variants: dict[str, str] | None
    ) -> catalog.ResolvedEngine:
        resolved = catalog.resolve(model_id, variants, models_dir=self.models_dir)
        if variants and not variants.keys() <= self._axes[model_id]:
            raise ValueError(f"Unsupported RapidOCR variant axis for {model_id}")
        for filename in (resolved.det_path, resolved.cls_path, resolved.rec_path):
            path = Path(filename)
            try:
                with self._lock:
                    self._verify(path)
            except OSError as exc:
                raise ValueError(f"RapidOCR model asset unavailable: {path.name}") from exc
        return resolved

    def _checked_pin(self, path: Path, info: os.stat_result) -> tuple[int, str]:
        size, digest = self._pins[path]
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_size != size
            or path.resolve(strict=True) != path
        ):
            raise ValueError(f"Invalid RapidOCR model asset: {path.name}")
        return size, digest

    def _verify(self, path: Path) -> None:
        info = path.stat()
        _, digest = self._checked_pin(path, info)
        # Recheck a replacement even on a pool hit; never cache a missing or failed file.
        identity = (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns)
        if self._verified.get(path) == identity:
            return
        if _digest(path) != digest or path.stat().st_ctime_ns != info.st_ctime_ns:
            raise ValueError(f"RapidOCR model digest mismatch: {path.name}")
        self._verified[path] = identity

    @contextmanager
    def snapshot(self, resolved: catalog.ResolvedEngine) -> Iterator[catalog.ResolvedEngine]:
        """Keep the same verified ONNX files through qualification and construction."""
        with TemporaryDirectory(prefix="rapidocr-") as directory:
            root = Path(directory)
            yield replace(
                resolved,
                det_path=self._snapshot_file(Path(resolved.det_path), root),
                cls_path=self._snapshot_file(Path(resolved.cls_path), root),
                rec_path=self._snapshot_file(Path(resolved.rec_path), root),
            )

    def _snapshot_file(self, path: Path, root: Path) -> str:
        target = root / path.name
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as source, target.open("xb") as snapshot:
                size, expected = self._checked_pin(path, os.fstat(fd))
                digest = hashlib.sha256()
                while chunk := source.read(1024 * 1024):
                    if snapshot.tell() + len(chunk) > size:
                        raise ValueError(f"RapidOCR model changed while reading: {path.name}")
                    digest.update(chunk)
                    snapshot.write(chunk)
                if digest.hexdigest() != expected:
                    raise ValueError(f"RapidOCR model digest mismatch: {path.name}")
                os.fchmod(snapshot.fileno(), 0o400)
        except OSError as exc:
            raise ValueError(f"RapidOCR model asset unavailable: {path.name}") from exc
        return str(target)


def verify_assets_inventory(
    data_dir: Path, expected_manifest_sha256: str
) -> tuple[list[dict[str, str | int]], frozenset[str]]:
    """Verify the approved manifest and return measured weights plus approved relative paths."""
    raw_manifest = (data_dir / "assets.json").read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != expected_manifest_sha256:
        raise RuntimeError(
            "RapidOCR asset manifest digest differs from the installation"
        )
    manifest = json.loads(raw_manifest)
    if not isinstance(manifest, dict) or set(manifest) != {"files"}:
        raise ValueError("Invalid RapidOCR asset manifest")
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise ValueError("RapidOCR asset manifest must select at least one file")
    known = _known_assets()
    seen: set[str] = set()
    weights: list[dict[str, str | int]] = []
    root = (data_dir / "models").resolve()
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "license", "license_source"}:
            raise ValueError("Invalid RapidOCR asset entry")
        if not all(isinstance(entry[key], str) and entry[key].strip() for key in ("license", "license_source")):
            raise ValueError("RapidOCR asset license and source are required")
        relative = entry["path"]
        if (
            not isinstance(relative, str)
            or relative in seen
            or known.get(relative) != entry["sha256"]
        ):
            raise ValueError("RapidOCR asset is duplicated or not pinned")
        seen.add(relative)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or _digest(path) != entry["sha256"]:
            raise ValueError("RapidOCR asset digest differs from the pinned model")
        weights.append({"sha256": entry["sha256"], "size_bytes": path.stat().st_size})
    present = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.onnx")
        if path.is_file()
    }
    if present != seen:
        raise ValueError(
            "RapidOCR model directory contains unapproved or missing assets"
        )
    return weights, frozenset(seen)


def verify_assets(
    data_dir: Path, expected_manifest_sha256: str
) -> list[dict[str, str | int]]:
    """Verify the approved manifest and return measured selected model identities."""
    weights, _ = verify_assets_inventory(data_dir, expected_manifest_sha256)
    return weights


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble a RapidOCR plugin manifest")
    parser.add_argument(
        "--artifact", required=True, help="Digest-pinned local OCI image"
    )
    parser.add_argument("--publisher", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--sdk-compatibility", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--memory-mb", type=int, required=True)
    parser.add_argument("--gpu-memory-mb", type=int, default=0)
    parser.add_argument(
        "--asset",
        action="append",
        required=True,
        help="Approved model path relative to models/",
    )
    parser.add_argument(
        "--asset-license",
        action="append",
        required=True,
        metavar="PATH=LICENSE=SOURCE",
        help="Per-asset license and supporting source; repeat for every selected asset",
    )
    parser.add_argument(
        "--asset-manifest", type=Path, required=True, help="Output assets.json"
    )
    parser.add_argument("--asset-origin", action="append", default=[])
    args = parser.parse_args()
    if os.environ.get("RAPIDOCR_POOL_CAP", "3") != "3":
        parser.error("Plugin manifests require the default RAPIDOCR_POOL_CAP=3")
    if (
        args.memory_mb <= 0
        or args.gpu_memory_mb < 0
        or (args.device == "cuda") != (args.gpu_memory_mb > 0)
    ):
        parser.error(
            "CPU requires zero GPU memory; CUDA requires a positive GPU memory budget"
        )
    known = _known_assets()
    if len(args.asset) != len(set(args.asset)) or any(
        path not in known for path in args.asset
    ):
        parser.error("Asset paths must be unique pinned RapidOCR model paths")
    licenses = {}
    for item in args.asset_license:
        parts = item.split("=", 2)
        if len(parts) != 3 or not all(part.strip() for part in parts) or parts[0] in licenses:
            parser.error("Each asset license must be a unique PATH=LICENSE=SOURCE")
        licenses[parts[0]] = parts[1:]
    if set(licenses) != set(args.asset):
        parser.error("Provide exactly one license and source for each selected asset")
    assets = {
        "files": [
            {"path": path, "sha256": known[path], "license": licenses[path][0],
             "license_source": licenses[path][1]}
            for path in sorted(args.asset)
        ]
    }
    encoded = (
        json.dumps(assets, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    args.asset_manifest.write_bytes(encoded)
    keys = (
        "id",
        "task",
        "is_interactive",
        "supported_prompts",
        "supported_inputs",
        "supported_geometric_outputs",
    )
    manifest = {
        "plugin_id": "rapidocr",
        "version": pretrained_manifest.PLUGIN_VERSION,
        "publisher": args.publisher,
        "license": args.license,
        "artifact": args.artifact,
        "sdk_compatibility": args.sdk_compatibility,
        "entrypoint": [
            "python3",
            "-m",
            "uvicorn",
            "main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8005",
            "--workers",
            "1",
        ],
        "capabilities": ["inference", "detection"],
        "models": [
            {key: item[key] for key in keys}
            for item in catalog.model_entries(installed_assets=frozenset(args.asset))
        ],
        "pools": {"engines": {"cap": 3}},
        "resource": {
            "device": args.device,
            "memory_mb": args.memory_mb,
            "gpu_memory_mb": args.gpu_memory_mb,
        },
        "asset_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "managed_model_compatibility": [],
        "allowed_asset_sources": args.asset_origin,
    }
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
