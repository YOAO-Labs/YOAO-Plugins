"""Small import shim and loopback default for RapidOCR source tests."""

from __future__ import annotations

import os
import sys
import types
from enum import Enum

os.environ.setdefault("YOAO_PLUGIN_HOST", "127.0.0.1")
os.environ.setdefault("YOAO_PLUGIN_INSTALLATION_ID", "eac28383-24e4-4509-9aeb-218efc569af9")
os.environ.setdefault("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")

try:
    import rapidocr as _rapidocr  # noqa: F401
except ImportError:
    fake_rapidocr = types.ModuleType("rapidocr")

    class _OCRVersion(str, Enum):
        PPOCRV5 = "PP-OCRv5"
        PPOCRV6 = "PP-OCRv6"

    class _UnavailableRapidOCR:
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("real RapidOCR is unavailable in this source-test env")

    fake_rapidocr.OCRVersion = _OCRVersion
    fake_rapidocr.RapidOCR = _UnavailableRapidOCR
    sys.modules["rapidocr"] = fake_rapidocr
