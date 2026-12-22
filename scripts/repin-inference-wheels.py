#!/usr/bin/env python3
"""Pin a locally built SDK pair and regenerate dependent inference lock digests."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / ".github/actions/stage-inference-wheels/manifest.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pair(raw):
    doc = json.loads(raw)
    files = {file.get("name"): file for file in doc["files"]}
    if doc.get("schema_version") != 1 or len(doc["files"]) != 2 or set(files) != {"yoao-sdk", "yoao-plugin-sdk"}:
        raise ValueError("expected a unified platform and plugin SDK release")
    return files


def replace_once(data, old, new, path):
    if data.count(old.encode()) != 1:
        raise ValueError(f"expected exactly one existing pin for {old} in {path}")
    return data.replace(old.encode(), new.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", type=Path, required=True, help="YOAO checkout")
    parser.add_argument("--wheels", type=Path, required=True, help="output of Plugin-SDK/scripts/build-inference-wheels.py")
    args = parser.parse_args()
    platform = args.platform.resolve(strict=True)
    wheels = args.wheels.resolve(strict=True)
    old_raw = PIN.read_bytes()
    new_raw = (wheels / "manifest.json").read_bytes()
    old, new = pair(old_raw), pair(new_raw)
    for name, item in new.items():
        for field in ("source_repository", "version", "file"):
            if item[field] != old[name][field]:
                raise ValueError(f"unexpected {name} {field}; version changes require a coordinated release")
        if not re.fullmatch(r"[0-9a-f]{40}", item["source_revision"]):
            raise ValueError(f"invalid {name} source revision")
        if sha((wheels / item["file"]).read_bytes()) != item["sha256"]:
            raise ValueError(f"{name} wheel digest mismatch")

    # Import from a fresh installation, not a checkout or pre-existing site-packages.
    run = [
        "uv", "run", "--no-project", "--isolated", "--python", "3.11",
        "--with", f"{wheels / new['yoao-sdk']['file']}[protocol]",
        "--with", f"{wheels / new['yoao-plugin-sdk']['file']}[inference-runtime]",
        "python", "-I",
    ]
    subprocess.run(run + ["-c", (
        "from yoao_plugin_sdk.inference.runtime import direct_plugin_setup_fields, plugin_manifest_identity; "
        "from yoao_plugin_sdk.inference.runtime.plugin_service import install_plugin_boundary; "
        "from yoao_inference_contract.plugin import InferenceExtensionV1, parse_inference_manifest; "
        "from yoao_plugin_sdk.manifest import InferenceExtensionV1 as PluginExtension; "
        "import sys; "
        "sys.exit(0 if all(m.model_fields['execution_mode'].is_required() "
        "for m in (InferenceExtensionV1, PluginExtension)) else 'SDK pair allows implicit execution modes')"
    )], check=True)
    changes = {PIN: new_raw}
    fetcher = platform / "scripts/ci/fetch-python-artifacts.py"
    changes[fetcher] = replace_once(fetcher.read_bytes(), sha(old_raw), sha(new_raw), fetcher)
    for path in (platform / "packages/python-sdk/uv.lock", platform / "packages/requirements-plugin-runtime.txt"):
        changes[path] = replace_once(path.read_bytes(), old["yoao-plugin-sdk"]["sha256"], new["yoao-plugin-sdk"]["sha256"], path)
    changes[ROOT / "scripts/first-party-requirements.lock"] = "".join(
        f"{name}=={new[name]['version']} --hash=sha256:{new[name]['sha256']}\n" for name in sorted(new)
    ).encode()
    for path in sorted((ROOT / "plugins/inference").glob("*/uv.lock")):
        lock = path.read_bytes()
        for name in new:
            lock = replace_once(lock, old[name]["sha256"], new[name]["sha256"], path)
        changes[path] = lock
        catalog = path.with_name("catalog-artifacts.json")
        if catalog.is_file():
            doc = json.loads(catalog.read_bytes())
            for entry in (doc, *doc["target_artifacts"]):
                if entry.get("lockfile") == path.name:
                    entry["lockfile_sha256"] = sha(lock)
            changes[catalog] = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode()
    for path, data in changes.items():
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
    subprocess.run(run + [str(ROOT / "scripts/validate-catalog.py"), "--write"], check=True)
    print(f"Pinned SDK manifest SHA256: {sha(new_raw)}")


if __name__ == "__main__":
    main()
