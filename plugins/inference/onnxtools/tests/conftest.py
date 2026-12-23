"""Loopback default for backend source tests without a plugin token file."""

import os

os.environ.setdefault("YOAO_PLUGIN_HOST", "127.0.0.1")
os.environ.setdefault("YOAO_PLUGIN_INSTALLATION_ID", "eac28383-24e4-4509-9aeb-218efc569af9")
os.environ.setdefault("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")
