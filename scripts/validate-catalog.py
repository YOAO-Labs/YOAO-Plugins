#!/usr/bin/env python3
"""Validate official YOAO-Plugins catalog manifests, target matrices, lockfile digests, and index."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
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
    ("notification-channel", "notification_channel"),
    ("theme", "theme"),
)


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
            uv_manifest_path = plugin_dir / "yoao-plugin.json"
            pyproject_path = plugin_dir / "pyproject.toml"

            entry: dict[str, Any] = {
                "slug": slug,
                "extension_point": extension_point,
                "repo_path": rel_path,
            }

            if manifest_path.is_file():
                manifest = load_manifest_file(manifest_path)
                if manifest.extension_point != extension_point:
                    raise ValueError(
                        f"{rel_path}/manifest.json: extension_point {manifest.extension_point!r} != {extension_point!r}"
                    )
                entry["plugin_id"] = manifest.plugin_id
                entry["version"] = manifest.version
                entry["license"] = manifest.license
                entry["protocol_version"] = manifest.protocol_version
                entry["manifest_file"] = "manifest.json"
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
            elif pyproject_path.is_file():
                parsed_toml = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
                project = parsed_toml.get("project", {})
                entry["plugin_id"] = slug
                entry["version"] = str(project.get("version") or "0.1.0")
                entry["license"] = (
                    "AGPL-3.0-only"
                    if (plugin_dir / "AGPL-3.0.txt").is_file()
                    else (
                        project["license"]
                        if isinstance(project.get("license"), str)
                        else "MIT"
                    )
                )
                entry["protocol_version"] = "yoao-inference/v2"
                if isinstance(project.get("requires-python"), str):
                    entry["python_version"] = project["requires-python"]
            else:
                raise ValueError(f"{rel_path}: missing manifest.json and pyproject.toml")

            if catalog_artifacts_path.is_file():
                cat = load_catalog_artifacts_file(catalog_artifacts_path)
                if cat.plugin_id != entry["plugin_id"]:
                    raise ValueError(
                        f"{rel_path}/catalog-artifacts.json: plugin_id {cat.plugin_id!r} != {entry['plugin_id']!r}"
                    )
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

            if uv_manifest_path.is_file():
                uv_raw = json.loads(uv_manifest_path.read_text(encoding="utf-8"))
                uv_lock_sha = uv_raw.get("lockfile_sha256")
                uv_lock_name = "uv.lock" if (plugin_dir / "uv.lock").is_file() else "requirements.lock"
                _verify_lockfile(plugin_dir, uv_lock_name, uv_lock_sha, f"{rel_path}/yoao-plugin.json")
                for idx, item in enumerate(uv_raw.get("target_artifacts") or ()):
                    parsed_t = CatalogTargetArtifactV1.model_validate(item)
                    _verify_lockfile(
                        plugin_dir,
                        parsed_t.lockfile or uv_lock_name,
                        parsed_t.lockfile_sha256 or uv_lock_sha,
                        f"{rel_path}/yoao-plugin.json target_artifacts[{idx}]",
                    )
                for item in uv_raw.get("weights") or ():
                    CatalogWeightAssetV1.model_validate(item)
                entry["uv_manifest_file"] = "yoao-plugin.json"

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
