import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from setuptools import build_meta
from torch.utils.cpp_extension import CUDA_HOME


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    root = Path(__file__).resolve().parent
    source = root / "grounded-sam-2" / "grounding_dino"
    patch = root.parent / "groundingdino-canonical-imports.patch"
    output = Path(wheel_directory).resolve()
    with tempfile.TemporaryDirectory() as stage:
        shutil.copytree(source / "groundingdino", Path(stage) / "groundingdino")
        for name in ("setup.py", "LICENSE"):
            shutil.copyfile(source / name, Path(stage) / name)
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p2", "-i", patch],
            cwd=stage,
            check=True,
        )
        if CUDA_HOME and os.getenv("SAM2_BUILD_CUDA", "1") == "1":
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0;7.5;8.0;8.6")
        cwd = Path.cwd()
        try:
            os.chdir(stage)
            return build_meta.build_wheel(str(output), config_settings, metadata_directory)
        finally:
            os.chdir(cwd)
