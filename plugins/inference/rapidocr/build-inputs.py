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
parser.add_argument("--manifest", required=True, help="contract manifest path or URL")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=False)
wheels = out / "wheels"
wheels.mkdir()
subprocess.run(
    [
        "bash", str(ROOT / "scripts/prepare-inference-wheels.sh"),
        "--manifest", args.manifest, str(wheels),
    ],
    check=True,
)
shutil.copyfile(ROOT / "scripts/first-party-requirements.lock", out / "first-party-requirements.lock")
subprocess.run(["uv", "build", "--wheel", "--out-dir", str(wheels), str(PLUGIN)], check=True)
descriptor = subprocess.check_output([sys.executable, str(PLUGIN / "pretrained_manifest.py")])
(out / "pretrained-models.json").write_bytes(descriptor)
for name in ("Dockerfile", "Dockerfile.cpu", "requirements-build.txt", "requirements-cpu.txt", "requirements-runtime.txt"):
    shutil.copyfile(PLUGIN / name, out / name)
shutil.copyfile(PLUGIN / "scripts/validate_managed_lifecycle.py", out / "validate_managed_lifecycle.py")
print(f"Standalone image inputs: {out}")
