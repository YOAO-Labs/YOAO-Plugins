#!/usr/bin/env python3
"""Validate official YOAO-Plugins catalog manifests, target matrices, lockfile digests, and index."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
from pathlib import Path
from typing import Any

from yoao_plugin_sdk.manifest import (
    CatalogTargetArtifactV1,
    CatalogWeightAssetV1,
    load_catalog_artifacts_file,
    load_manifest_file,
)
from yoao_plugin_sdk.trainer import trainer_entrypoint_digest

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "catalog-index.json"
PLUGIN_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("inference", "inference"),
    ("trainer", "trainer"),
    ("format-adapter", "format_adapter"),
    ("theme", "theme"),
)
ICON_EXTENSIONS: tuple[str, ...] = (".png", ".webp", ".svg")
MAX_ICON_BYTES = 65536


def _verify_icon(plugin_dir: Path, icon_rel: str, label: str) -> Path:
    if (
        not icon_rel
        or icon_rel != icon_rel.strip()
        or len(icon_rel) > 128
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in icon_rel)
        or icon_rel.startswith("/")
        or icon_rel.startswith("~")
        or icon_rel.endswith("/")
        or "\\" in icon_rel
        or ":" in icon_rel
        or "?" in icon_rel
        or "#" in icon_rel
        or "//" in icon_rel
    ):
        raise ValueError(f"{label}: icon must be a canonical relative POSIX path: {icon_rel!r}")
    parts = icon_rel.split("/")
    if any(not part or part in {".", ".."} for part in parts):
        raise ValueError(f"{label}: icon contains invalid path segment: {icon_rel!r}")
    filename = parts[-1]
    lower_name = filename.lower()
    matched_ext = next((ext for ext in ICON_EXTENSIONS if lower_name.endswith(ext)), None)
    if matched_ext is None or len(filename) <= len(matched_ext):
        raise ValueError(f"{label}: icon must end with .png, .webp, or .svg: {icon_rel!r}")
    resolved_root = plugin_dir.resolve()
    cursor = plugin_dir
    for part in parts:
        cursor = cursor / part
        try:
            st = cursor.lstat()
        except OSError as exc:
            raise ValueError(f"{label}: icon not found inside plugin directory: {icon_rel}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"{label}: icon path must not contain symlinks: {icon_rel}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label}: icon must be a regular file: {icon_rel}")
    resolved_icon = cursor.resolve()
    if not resolved_icon.is_relative_to(resolved_root):
        raise ValueError(f"{label}: icon escapes plugin directory: {icon_rel}")
    if st.st_size < 1 or st.st_size > MAX_ICON_BYTES:
        raise ValueError(
            f"{label}: icon size {st.st_size} bytes outside 1..{MAX_ICON_BYTES}: {icon_rel}"
        )
    return resolved_icon


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_lockfile(plugin_dir: Path, lockfile: str | None, expected_sha: str | None, label: str) -> None:
    if lockfile is None and expected_sha is None:
        return
    if not lockfile or not expected_sha:
        raise ValueError(f"{label}: lockfile and lockfile_sha256 must be provided together")
    target = (plugin_dir / lockfile).resolve()
    if not target.is_relative_to(plugin_dir.resolve()) or not target.is_file():
        raise ValueError(f"{label}: lockfile not found inside plugin directory: {lockfile}")
    actual = _sha256_file(target)
    if actual != expected_sha:
        raise ValueError(
            f"{label}: lockfile {lockfile} sha256 mismatch (expected {expected_sha}, actual {actual})"
        )


def build_catalog_index(repo_root: Path = ROOT) -> dict[str, Any]:
    plugins_dir = repo_root / "plugins"
    entries: list[dict[str, Any]] = []

    for dir_kind, extension_point in PLUGIN_CATEGORIES:
        category_dir = plugins_dir / dir_kind
        if not category_dir.is_dir():
            continue
        for plugin_dir in sorted(p for p in category_dir.iterdir() if p.is_dir()):
            slug = plugin_dir.name
            rel_path = f"plugins/{dir_kind}/{slug}"
            manifest_path = plugin_dir / "manifest.json"
            catalog_artifacts_path = plugin_dir / "catalog-artifacts.json"

            if not manifest_path.is_file():
                raise ValueError(f"{rel_path}: missing required manifest.json")

            manifest = load_manifest_file(manifest_path)
            if manifest.extension_point != extension_point:
                raise ValueError(
                    f"{rel_path}/manifest.json: extension_point {manifest.extension_point!r} != {extension_point!r}"
                )

            entry: dict[str, Any] = {
                "slug": slug,
                "extension_point": extension_point,
                "repo_path": rel_path,
                "plugin_id": manifest.plugin_id,
                "version": manifest.version,
                "license": manifest.license,
                "protocol_version": manifest.protocol_version,
                "manifest_file": "manifest.json",
            }
            if manifest.icon is not None:
                icon_path = _verify_icon(plugin_dir, manifest.icon, f"{rel_path}/manifest.json")
                entry["icon"] = manifest.icon
                entry["icon_sha256"] = _sha256_file(icon_path)
            if extension_point == "trainer" and manifest.entrypoint:
                entry["entrypoint_digest"] = trainer_entrypoint_digest(manifest.entrypoint)

            ext = manifest.extension
            lockfile = ext.get("lockfile")
            lockfile_sha = ext.get("lockfile_sha256")
            _verify_lockfile(plugin_dir, lockfile, lockfile_sha, f"{rel_path}/manifest.json")
            if lockfile:
                entry["lockfile"] = lockfile
                entry["lockfile_sha256"] = lockfile_sha
            if isinstance(ext.get("python_version"), str):
                entry["python_version"] = ext["python_version"]

            raw_targets = ext.get("target_artifacts")
            if isinstance(raw_targets, list) and raw_targets:
                parsed_targets = [
                    CatalogTargetArtifactV1.model_validate(item) for item in raw_targets
                ]
                for idx, target in enumerate(parsed_targets):
                    _verify_lockfile(
                        plugin_dir,
                        target.lockfile or lockfile,
                        target.lockfile_sha256 or lockfile_sha,
                        f"{rel_path}/manifest.json target_artifacts[{idx}]",
                    )
                entry["target_artifacts"] = [
                    t.model_dump(mode="json", exclude_none=True) for t in parsed_targets
                ]

            raw_weights = ext.get("weights")
            if isinstance(raw_weights, list) and raw_weights:
                parsed_weights = [
                    CatalogWeightAssetV1.model_validate(item) for item in raw_weights
                ]
                entry["weights"] = [
                    w.model_dump(mode="json", exclude_none=True) for w in parsed_weights
                ]

            if catalog_artifacts_path.is_file():
                cat = load_catalog_artifacts_file(catalog_artifacts_path)
                _verify_lockfile(
                    plugin_dir,
                    cat.lockfile,
                    cat.lockfile_sha256,
                    f"{rel_path}/catalog-artifacts.json",
                )
                for idx, target in enumerate(cat.target_artifacts):
                    _verify_lockfile(
                        plugin_dir,
                        target.lockfile or cat.lockfile,
                        target.lockfile_sha256 or cat.lockfile_sha256,
                        f"{rel_path}/catalog-artifacts.json target_artifacts[{idx}]",
                    )
                entry["catalog_artifacts_file"] = "catalog-artifacts.json"
                if cat.python_version:
                    entry["python_version"] = cat.python_version
                if cat.lockfile:
                    entry["lockfile"] = cat.lockfile
                    entry["lockfile_sha256"] = cat.lockfile_sha256
                if cat.entrypoint:
                    entry["entrypoint"] = list(cat.entrypoint)
                entry["target_artifacts"] = [
                    t.model_dump(mode="json", exclude_none=True) for t in cat.target_artifacts
                ]
                entry["weights"] = [
                    w.model_dump(mode="json", exclude_none=True) for w in cat.weights
                ]

            entries.append(entry)

    return {
        "schema_version": 1,
        "repository": "YOAO-Labs/YOAO-Plugins",
        "plugins": entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Write catalog-index.json")
    group.add_argument("--check", action="store_true", help="Verify catalog-index.json is up to date")
    args = parser.parse_args(argv)

    index_doc = build_catalog_index(ROOT)
    rendered = json.dumps(index_doc, indent=2, ensure_ascii=False) + "\n"

    if args.write:
        INDEX_PATH.write_text(rendered, encoding="utf-8")
        print(f"Wrote {INDEX_PATH} ({len(index_doc['plugins'])} plugins)")
        return 0

    if args.check:
        if not INDEX_PATH.is_file():
            print(f"Missing {INDEX_PATH}; run with --write", file=sys.stderr)
            return 1
        current = INDEX_PATH.read_text(encoding="utf-8")
        if current != rendered:
            print(f"{INDEX_PATH} is out of date; run scripts/validate-catalog.py --write", file=sys.stderr)
            return 1
        print(f"OK: {INDEX_PATH} matches {len(index_doc['plugins'])} validated plugins")
        return 0

    print(f"Validated {len(index_doc['plugins'])} plugins cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
