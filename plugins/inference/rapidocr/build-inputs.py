#!/usr/bin/env python3
"""Build a standalone wheel and verified, checkout-independent image context."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

PLUGIN = Path(__file__).resolve().parent
ROOT = PLUGIN.parents[2]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="new directory for independent image inputs")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
wheels = out / "wheels"
wheels.mkdir()
for name in ("first-party-requirements.lock", "sdk_wheels.py"):
    shutil.copyfile(ROOT / "scripts" / name, out / name)
for project in (PLUGIN, PLUGIN / "vendor/rapidocr"):
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(wheels), str(project)], check=True)
descriptor = subprocess.check_output([sys.executable, str(PLUGIN / "pretrained_manifest.py")])
(out / "pretrained-models.json").write_bytes(descriptor)
for name in ("Dockerfile", "Dockerfile.cpu", "requirements-build.txt", "requirements-cpu.txt", "requirements-runtime.txt"):
    shutil.copyfile(PLUGIN / name, out / name)
shutil.copyfile(PLUGIN / "scripts/validate_managed_lifecycle.py", out / "validate_managed_lifecycle.py")
print(f"Standalone image inputs: {out}")
