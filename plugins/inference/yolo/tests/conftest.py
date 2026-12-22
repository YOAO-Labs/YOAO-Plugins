"""Loopback default for backend source tests without a plugin token file."""

import os

os.environ.setdefault("YOAO_PLUGIN_HOST", "127.0.0.1")
