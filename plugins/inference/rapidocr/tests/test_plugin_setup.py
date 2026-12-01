from __future__ import annotations

import asyncio
from fastapi import Response
import main


def test_plugin_setup_does_not_accept_first_party_lifecycle_flag(monkeypatch):
    monkeypatch.setattr(main, "MANAGED_LIFECYCLE_VERIFIED", True)
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", "/private/token")
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", "12345678-1234-4234-8234-123456789abc")
    monkeypatch.setenv("ROUTE_REGISTRY_ID", "12345678-1234-4234-8234-123456789abc")
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cpu")
    monkeypatch.setenv("YOAO_PLUGIN_ID", "rapidocr")
    monkeypatch.setenv("YOAO_PLUGIN_VERSION", "0.1.0")
    # Even if RAPIDOCR_DEVICE=gpu is set, plugin DevicePolicy must win and advertise cpu.
    monkeypatch.setenv("RAPIDOCR_DEVICE", "gpu")
    monkeypatch.delenv("YOAO_PLUGIN_GPU_RESOURCE_ID", raising=False)
    monkeypatch.delenv("YOAO_PLUGIN_GPU_UUID", raising=False)
    monkeypatch.setattr(
        main.app.state,
        "runtime",
        main.AppRuntime(state=main.AppState.STARTING),
        raising=False,
    )

    setup = main.setup()

    assert "managed_lifecycle" not in setup
    assert {entry["id"] for entry in setup["models"]} == {
        "ocr-det",
        "ocr-rec",
        "ocr-e2e",
    }
    assert all(
        entry["resource_profile"]["device"] == "cpu" for entry in setup["models"]
    )

    policy = main.DevicePolicy.resolve()
    assert policy.configured_device == "cpu"
    assert policy.strict_cuda is False
    assert policy.resource_profile_device == "cpu"
    factory = main.RapidOCREngineFactory(
        configured_device=policy.configured_device,
        strict_cuda=policy.strict_cuda,
    )
    assert factory.configured_device() == "cpu"
    assert factory.use_cuda is False


def test_health_returns_503_after_lifespan_shutdown(monkeypatch):
    monkeypatch.delenv("YOAO_PLUGIN_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AAP_PLUGIN_TOKEN_FILE", raising=False)
    monkeypatch.setenv("RAPIDOCR_DEVICE", "cpu")
    monkeypatch.setenv("RAPIDOCR_IDLE_UNLOAD_SECONDS", "0")

    async def scenario():
        async with main.lifespan(main.app):
            ok_resp = Response()
            ok_payload = await main.health(ok_resp)
            assert ok_resp.status_code == 200
            assert ok_payload["ready"] is True
            assert ok_payload["ok"] is True
            assert ok_payload["compute"]["configured_device"] == "cpu"

        stopped_resp = Response()
        stopped_payload = await main.health(stopped_resp)
        assert stopped_resp.status_code == 503
        assert stopped_payload["ready"] is False
        assert stopped_payload["ok"] is False
        assert stopped_payload["runtime_state"] == "stopped"

    asyncio.run(scenario())
