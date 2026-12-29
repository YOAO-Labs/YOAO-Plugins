"""Check a native service's installed wheel from outside its checkout, without loading weights."""

import json
import os
from pathlib import Path
import secrets
import sys
import tempfile

from fastapi.testclient import TestClient
from yoao.contracts.inference.plugin import PluginModelCapability
from yoao.contracts.protocol_v2.lifecycle import GPU_HEALTH_CHALLENGE_HEADER, GPU_HEALTH_CHALLENGE_QUERY_PARAM


def check(manifest: dict, root: Path) -> None:
    token = secrets.token_hex(32)
    token_file = root / "token"
    token_file.write_text(token)
    os.environ.update(
        YOAO_PLUGIN_TOKEN_FILE=str(token_file),
        YOAO_PLUGIN_ID="untrusted",
        YOAO_PLUGIN_VERSION="99.99.99",
        RAPIDOCR_DEVICE="cpu",
        YOLO_DEVICE="cpu",
        YOLO_CHECKPOINTS_DIR=str(root / "checkpoints"),
        YOLO_CONFIG_DIR=str(root / "config"),
    )
    if manifest["plugin_id"] == "grounded-sam2":
        os.environ["YOAO_PLUGIN_DEVICE"] = "cpu"
    import main

    with TestClient(main.app) as client:
        challenge = secrets.token_hex(32)
        response = client.get(
            "/health",
            headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
            params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge},
        )
        assert response.status_code == 200, response.text
        assert response.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
        health = response.json()
        assert health["ready"]
        assert client.get("/setup").status_code == 403
        assert client.post("/predict", headers={"Authorization": "Bearer invalid"}).status_code == 403
        response = client.get("/setup", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200, response.text
        setup = response.json()
        assert setup["plugin_identity"] == {key: manifest[key] for key in ("plugin_id", "version")}
        assert not {"registry_id", "gpu_resource_id", "physical_gpu_uuid", "terminal_lifecycle"} & setup.keys()
        assert setup["pool_topology"] == health["pool_topology"] == manifest["extension"]["pools"]
        assert set(health["residency"]["pools"]) == set(setup["pool_topology"])
        assert health["residency"]["boot_id"] and health["residency"]["control_epoch"] is None
        device = setup["runtime_info"]["device"]
        assert device == health["compute"]["configured_device"].partition(":")[0]
        assert isinstance(health["compute"]["cpu_fallback_supported"], bool)
        assert setup["runtime_info"]["runtime_versions"]["python"]
        assert setup["models"]
        for model in setup["models"]:
            PluginModelCapability.model_validate({k: model[k] for k in PluginModelCapability.model_fields})
            assert model["resource_profile"]["device"] == ("cpu" if device == "cpu" else "gpu")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(json.loads(Path(sys.argv[1]).read_bytes()), Path(directory))
