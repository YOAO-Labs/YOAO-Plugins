"""Build the pinned Supervision source for the single cv2 provider in this image."""

from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    pip = [sys.executable, "-m", "pip"]
    subprocess.run(
        [*pip, "download", "--no-deps", "--no-build-isolation", "--no-binary=:all:",
         "--require-hashes", "-r", Path(__file__).with_name("requirements-supervision.txt")],
        cwd=work, check=True,
    )
    (source,) = work.glob("supervision-*.tar.gz")
    with tarfile.open(source) as archive:
        archive.extractall(work, filter="data")
    (project,) = work.glob("supervision-*/pyproject.toml")
    config = project.read_text(encoding="utf-8")
    for original, replacement in (
        ('"opencv-python>=4.5.5.64"', '"opencv-contrib-python-headless>=4.5.5.64"'),
        ('version = "0.26.1"', 'version = "0.26.1+headless"'),
    ):
        if config.count(original) != 1:
            raise ValueError(f"Unexpected Supervision build input: {original}")
        config = config.replace(original, replacement)
    project.write_text(config, encoding="utf-8")
    subprocess.run(
        [*pip, "install", "--no-deps", "--no-index", "--no-build-isolation", project.parent],
        check=True,
    )
