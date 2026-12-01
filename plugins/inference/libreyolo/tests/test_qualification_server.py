from types import SimpleNamespace

import pytest

from yoao_libreyolo_plugin import qualification_server


def test_local_server_uses_injected_provider_and_loopback(tmp_path, monkeypatch):
    token, keyring = tmp_path / "token", tmp_path / "keyring"
    token.write_text("local-token-" * 4)
    keyring.write_text("keys")
    args = SimpleNamespace(device="cuda:0", gpu_uuid="GPU-123", asset_dir=tmp_path,
                           token_file=token, keyring_file=keyring, registry="registry",
                           resource="resource", port=12345)
    monkeypatch.setattr(qualification_server, "verify_device", lambda device, uuid: uuid)
    monkeypatch.setattr(qualification_server, "assets", lambda: {"t": {"filename": "weights.pt"}})
    monkeypatch.setattr(qualification_server, "verify", lambda path, item: path)
    monkeypatch.setattr(qualification_server, "load_verify_keyring", lambda data: {"local": data})
    routes = {}
    class App:
        def get(self, path):
            def register(fn):
                routes[path] = fn
                return fn
            return register
    app = App()
    provider = object()
    captured = {}
    def create(actual_provider, config):
        captured.update(provider=actual_provider, config=config)
        return app
    def serve(actual_app, **kwargs):
        captured.update(app=actual_app, serve=kwargs)
    monkeypatch.setattr(qualification_server, "create_detection_app", create)
    monkeypatch.setattr(qualification_server.uvicorn, "run", serve)
    qualification_server.run(args, provider_factory=lambda: provider)
    assert captured["provider"] is provider
    assert captured["app"] is app
    assert captured["serve"] == {"host": "127.0.0.1", "port": 12345, "log_level": "warning"}
    assert captured["config"].physical_gpu_uuid == "GPU-123"
    assert captured["config"].expected_registry_id == "registry"
    assert captured["config"].expected_gpu_resource_id == "resource"
    assert captured["config"].default_model == "t"
    assert set(routes) == {"/_local/gpu-memory", "/_local/gpu-exclusivity"}


def test_qualification_server_enforces_startup_guards(tmp_path, monkeypatch):
    import pytest

    token, keyring = tmp_path / "token", tmp_path / "keyring"
    token.write_text("local-token-" * 4)
    keyring.write_text("keys")
    base = dict(
        device="cuda:0",
        gpu_uuid="GPU-123",
        asset_dir=tmp_path,
        token_file=token,
        keyring_file=keyring,
        registry="registry",
        resource="resource",
        port=12345,
    )
    monkeypatch.setattr(qualification_server, "verify_device", lambda device, uuid: uuid)
    monkeypatch.setattr(qualification_server, "load_verify_keyring", lambda data: {"local": data})

    # Non-CUDA device rejected
    with pytest.raises(ValueError, match="CUDA"):
        qualification_server.run(SimpleNamespace(**{**base, "device": "cpu"}))

    # Missing registry/resource rejected
    with pytest.raises(ValueError, match="registry"):
        qualification_server.run(SimpleNamespace(**{**base, "registry": ""}))

    # Short token rejected
    short_tok = tmp_path / "short-token"
    short_tok.write_text("too-short")
    with pytest.raises(ValueError, match="32"):
        qualification_server.run(SimpleNamespace(**{**base, "token_file": short_tok}))

    # Empty keyring rejected
    monkeypatch.setattr(qualification_server, "load_verify_keyring", lambda data: {})
    with pytest.raises(ValueError, match="verification key"):
        qualification_server.run(SimpleNamespace(**base))


@pytest.mark.asyncio
async def test_gpu_evidence_cancel_drain_sends_drain_cancel_on_race():
    import asyncio
    import httpx
    from yoao_libreyolo_plugin import gpu_evidence

    paths_called = []

    async def handler(request: httpx.Request) -> httpx.Response:
        paths_called.append(request.url.path)
        if request.url.path == "/predict":
            await asyncio.sleep(5)
            return httpx.Response(200, json={})
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "residency": {"active_requests": 1},
                    "pool": {"borrowers": 1, "builders": 0},
                },
            )
        if request.url.path == "/drain":
            # Simulate cancel race where native execution already exited before /drain
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "generation": "1",
                    "draining": True,
                    "active_requests": 0,
                    "ready_to_unload": True,
                    "residency": {
                        "state": "draining",
                        "gpu_loaded": True,
                        "active_requests": 0,
                        "builders": 0,
                        "borrowers": 0,
                        "draining": True,
                        "evictable": False,
                        "generation": "1",
                        "pools": {},
                        "boot_id": "boot-1",
                        "lifecycle_gate": "enforce",
                        "control_epoch": "1",
                        "identity": {
                            "backend_registry_id": "reg-1",
                            "gpu_resource_id": "gpu-1",
                        },
                    },
                },
            )
        if request.url.path == "/drain/cancel":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    step = {
        "kind": "cancel_drain",
        "predict_headers": {},
        "predict_body": {},
        "drain_headers": {"X-Drain": "1"},
        "drain_body": {},
        "cancel_drain_headers": {"X-Cancel": "1"},
        "cancel_drain_body": {"reason": "cleanup"},
    }
    async with httpx.AsyncClient(base_url="http://test", transport=transport) as client:
        with pytest.raises(RuntimeError, match="did not observe"):
            await gpu_evidence.cancel_drain(
                step, base_url="http://test", token="t" * 32, client=client
            )
    assert "/drain" in paths_called
    assert "/drain/cancel" in paths_called
