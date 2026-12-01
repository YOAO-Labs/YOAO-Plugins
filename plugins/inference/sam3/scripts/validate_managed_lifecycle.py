"""Run the SAM3 managed-lifecycle deployment gate on a real GPU.

The script creates ephemeral validation authority and drives the real loopback
HTTP routing boundary. Run only in an isolated deployment image with approved
checkpoints and a separately authorized GPU.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw
from yoao_plugin_sdk.inference.runtime import (
    artifact_evidence,
    build_managed_lifecycle_evidence,
    exercise_lifecycle_fault_matrix,
)
from yoao_plugin_sdk.inference.runtime.qualification_http import bind_operator_routes, http_client
from yoao_lifecycle_contract import REQUIRED_CONTRACT_CHECKS, memory_cycle_evidence
from yoao_protocol_v2.lifecycle import (
    AdmissionScope,
    AdmissionTokenClaims,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    encode_ed25519_public_key,
    sign_admission_token,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


CONTROL_SCOPES = {
    AdmissionScope.DRAIN,
    AdmissionScope.UNLOAD,
    AdmissionScope.RESUME,
    AdmissionScope.MODE,
    AdmissionScope.RESET,
}
REGISTRY_ID = os.getenv("VALIDATION_REGISTRY_ID", "sam3-validation")
RESOURCE_ID = os.getenv("VALIDATION_GPU_RESOURCE_ID", "local-validation-gpu")
SHA256_LENGTH = 64


def _required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def _approved_artifact(
    path: Path,
    *,
    kind: str,
    approval_ref: str,
    expected_sha_env: str | None = None,
) -> dict[str, Any]:
    evidence = artifact_evidence(path, kind=kind, approval_ref=approval_ref)
    if expected_sha_env is not None:
        expected = _required_env(expected_sha_env)
        if len(expected) != SHA256_LENGTH or any(
            char not in "0123456789abcdef" for char in expected
        ):
            raise RuntimeError(f"{expected_sha_env} must be a lowercase SHA-256")
        if evidence["sha256"] != expected:
            raise RuntimeError(f"{path.name} does not match the approved SHA-256")
    return evidence


def _gpu_metadata(target_uuid: str | None) -> dict[str, Any]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [
        [part.strip() for part in line.split(",")]
        for line in output.splitlines()
        if line.strip()
    ]
    if target_uuid is not None:
        matching = [row for row in rows if row[0] == target_uuid]
        if len(matching) != 1:
            raise RuntimeError(f"GPU UUID {target_uuid!r} is not visible")
        row = matching[0]
    elif len(rows) == 1:
        row = rows[0]
    else:
        raise RuntimeError(
            "VALIDATION_GPU_UUID is required when multiple GPUs are visible"
        )
    return {
        "uuid": row[0],
        "total_memory_mb": int(row[1]),
        "driver_version": row[2],
        "visible_device_count": len(rows),
    }


def _gpu_memory_mb(target_uuid: str | None) -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [line.split(",", 1) for line in output.splitlines() if line.strip()]
    if target_uuid:
        for gpu_uuid, used in rows:
            if gpu_uuid.strip() == target_uuid:
                return int(used.strip())
        raise RuntimeError(f"GPU UUID {target_uuid!r} is not visible")
    if len(rows) != 1:
        raise RuntimeError(
            "VALIDATION_GPU_UUID is required when multiple GPUs are visible"
        )
    return int(rows[0][1].strip())


def _gpu_total_memory_mb(target_uuid: str | None) -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [line.split(",", 1) for line in output.splitlines() if line.strip()]
    if target_uuid:
        for gpu_uuid, total in rows:
            if gpu_uuid.strip() == target_uuid:
                return int(total.strip())
        raise RuntimeError(f"GPU UUID {target_uuid!r} is not visible")
    if len(rows) != 1:
        raise RuntimeError(
            "VALIDATION_GPU_UUID is required when multiple GPUs are visible"
        )
    return int(rows[0][1].strip())


def _gpu_compute_processes(target_uuid: str | None) -> list[dict[str, int | str]]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    processes: list[dict[str, int | str]] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        gpu_uuid, pid, used = (part.strip() for part in line.split(",", 2))
        if target_uuid is None or gpu_uuid == target_uuid:
            processes.append(
                {"gpu_uuid": gpu_uuid, "pid": int(pid), "used_memory_mb": int(used)}
            )
    return processes


def _gpu_memory_samples(target_uuid: str | None, *, count: int = 5) -> list[int]:
    samples: list[int] = []
    for _ in range(count):
        samples.append(_gpu_memory_mb(target_uuid))
        time.sleep(0.5)
    return samples


def _torch_memory_mb(torch_module: Any) -> dict[str, int]:
    torch_module.cuda.synchronize()
    allocated = torch_module.cuda.memory_allocated()
    reserved = torch_module.cuda.memory_reserved()
    return {
        "allocated_mb": int(allocated / 1024**2),
        "reserved_mb": int(reserved / 1024**2),
        "allocated_bytes": allocated,
        "reserved_bytes": reserved,
    }


def _initialize_context_baseline(
    torch_module: Any,
    target_uuid: str | None,
) -> dict[str, Any]:
    marker = torch_module.empty(1, device="cuda")
    torch_module.cuda.synchronize()
    del marker
    gc.collect()
    torch_module.clear_autocast_cache()
    torch_module.cuda.empty_cache()
    torch_module.cuda.ipc_collect()
    torch_memory = _torch_memory_mb(torch_module)
    if torch_memory["allocated_bytes"] or torch_memory["reserved_bytes"]:
        raise AssertionError(
            f"context-only probe retained PyTorch memory: {torch_memory}"
        )
    samples = _gpu_memory_samples(target_uuid)
    return {
        "samples_mb": samples,
        "torch": torch_memory,
        "compute_processes": _gpu_compute_processes(target_uuid),
    }


def _assert_pool_domain_empty(snapshot: dict[str, Any]) -> None:
    for pool_id, pool in snapshot["pools"].items():
        assert pool["current_size"] == 0, pool_id
        assert pool["builders"] == 0, pool_id
        assert pool["reserved_build_slots"] == 0, pool_id
        assert pool["borrowers"] == 0, pool_id
        assert pool["waiters"] == 0, pool_id
        assert pool["cleanup_in_progress"] is False, pool_id
        assert pool["cleanup_failed"] is False, pool_id
        assert pool["gpu_resident"] is False, pool_id


def _assert_unloaded_cycle(
    *,
    residency: dict[str, Any],
    samples: list[int],
    torch_memory: dict[str, int],
    pool_snapshot: dict[str, Any],
) -> None:
    assert residency["state"] == "unloaded"
    assert residency["gpu_loaded"] is False
    # `evictable` describes a resident allocation that can be selected as a
    # victim. An already-unloaded generation is therefore intentionally false.
    assert residency["evictable"] is False
    assert residency["active_requests"] == 0
    assert residency["builders"] == 0
    assert residency["borrowers"] == 0
    assert all(pool["resident"] is False for pool in residency["pools"].values())
    _assert_pool_domain_empty(pool_snapshot)
    if max(samples) - min(samples) > 64:
        raise AssertionError(f"unloaded GPU memory did not stabilize: {samples}")
    tolerance_bytes = 64 * 1024**2
    if (
        torch_memory["allocated_bytes"] > tolerance_bytes
        or torch_memory["reserved_bytes"] > tolerance_bytes
    ):
        raise AssertionError(
            f"managed unload left PyTorch-owned GPU memory: {torch_memory}"
        )


def _assert_repeated_memory_recovery(memory: dict[str, Any]) -> None:
    context = memory["context_baseline"]["samples_mb"]
    first = memory["cycle_1_unloaded_mb"]
    second = memory["cycle_2_unloaded_mb"]
    if abs(median(first) - median(second)) > 64:
        raise AssertionError(
            "unloaded GPU baseline drifted between generations: "
            f"cycle_1={first}, cycle_2={second}"
        )
    context_median = median(context)
    slack_mb = max(512, int(memory["gpu_total_mb"] * 0.02))
    for cycle in (1, 2):
        loaded = memory[f"cycle_{cycle}_loaded_mb"]
        unloaded = memory[f"cycle_{cycle}_unloaded_mb"]
        unloaded_median = median(unloaded)
        if unloaded_median > context_median + slack_mb:
            raise AssertionError(
                f"cycle {cycle} did not return to the CUDA context baseline: "
                f"context={context}, unloaded={unloaded}, slack_mb={slack_mb}"
            )
        working_set = loaded - context_median
        recovered = loaded - unloaded_median
        if working_set <= 0 or recovered / working_set < 0.90:
            raise AssertionError(
                f"cycle {cycle} recovered less than 90% of its model working set: "
                f"context={context_median}, loaded={loaded}, unloaded={unloaded}"
            )


def _make_inputs(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    image_path = root / "image.png"
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((48, 64, 176, 192), fill="red")
    draw.ellipse((120, 40, 220, 140), fill="blue")
    image.save(image_path)

    video_path = root / "video.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        4.0,
        (256, 256),
    )
    if not writer.isOpened():
        raise RuntimeError("failed to create validation video")
    try:
        for index in range(4):
            frame = np.full((256, 256, 3), 255, dtype=np.uint8)
            x = 36 + index * 12
            cv2.rectangle(frame, (x, 72), (x + 112, 184), (0, 0, 255), -1)
            writer.write(frame)
    finally:
        writer.release()
    return image_path, video_path


def _native_binding() -> tuple[str, str, str, str]:
    registry = _required_env("VALIDATION_REGISTRY_ID")
    resource = _required_env("VALIDATION_GPU_RESOURCE_ID")
    plugin_id = _required_env("YOAO_PLUGIN_ID")
    plugin_version = _required_env("YOAO_PLUGIN_VERSION")
    artifact = _required_env("YOAO_PLUGIN_OCI_ARTIFACT")
    manifest = _required_env("YOAO_PLUGIN_ASSET_MANIFEST_SHA256")
    image_id = _required_env("VALIDATION_IMAGE_ID")
    if (
        re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", artifact) is None
        or re.fullmatch(r"[0-9a-f]{64}", manifest) is None
        or re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is None
    ):
        raise RuntimeError("qualification requires immutable image and manifest identities")
    from sam3_plugin.catalog import catalog_sha256

    if manifest != catalog_sha256():
        raise RuntimeError("qualification asset manifest differs from the installed catalog")
    if (
        _required_env("YOAO_PLUGIN_REGISTRY_ID") != registry
        or _required_env("ROUTE_REGISTRY_ID") != registry
        or _required_env("YOAO_PLUGIN_GPU_RESOURCE_ID") != resource
        or _required_env("YOAO_PLUGIN_DEVICE") != "cuda:0"
        or _required_env("YOAO_PLUGIN_GPU_UUID") != _required_env("VALIDATION_GPU_UUID")
        or _required_env("YOAO_PLUGIN_IMAGE_ID") != image_id
    ):
        raise RuntimeError("qualification and plugin deployment identities differ")
    _required_env("YOAO_PLUGIN_TOKEN_FILE")
    _required_env("YOAO_PLUGIN_DATA_DIR")
    _required_env("CUDA_VERSION")
    if os.environ.get("YOAO_PLUGIN_QUALIFICATION_FILE") or os.environ.get("YOAO_PLUGIN_QUALIFICATION_SHA256"):
        raise RuntimeError("qualification cannot reuse an existing report")
    return registry, resource, plugin_id, plugin_version


async def _run() -> dict[str, Any]:
    global REGISTRY_ID, RESOURCE_ID
    REGISTRY_ID, RESOURCE_ID, native_plugin_id, plugin_version = _native_binding()
    git_commit = _required_env("VALIDATION_GIT_COMMIT")
    image_id = _required_env("VALIDATION_IMAGE_ID")
    model_approval_ref = _required_env("VALIDATION_MODEL_APPROVAL_REF")
    fixture_approval_ref = _required_env("VALIDATION_FIXTURE_APPROVAL_REF")
    private_root = tempfile.TemporaryDirectory(prefix="sam3-qualification-authority-")
    private_path = Path(private_root.name)
    private_key = Ed25519PrivateKey.generate()
    keyring_file = private_path / "gpu-keyring.json"
    keyring_file.write_text(json.dumps({"validation": encode_ed25519_public_key(private_key.public_key())}))
    keyring_file.chmod(0o600)
    route_secret = secrets.token_urlsafe(48)
    route_file = private_path / "route-token"
    route_file.write_text(route_secret)
    route_file.chmod(0o600)
    os.environ["YOAO_PLUGIN_GPU_KEYRING_FILE"] = str(keyring_file)
    os.environ["ROUTE_CONTROL_TOKEN_FILE"] = str(route_file)
    os.environ["SAM3_IDLE_UNLOAD_SECONDS"] = "0"
    os.environ["SAM3_MODEL_POOL_BUILD_TIMEOUT"] = "300"

    sys.path.insert(0, "/app")
    import main  # noqa: PLC0415

    validation_root = Path(tempfile.mkdtemp(prefix="sam3_lifecycle_validation_"))
    lifespan_cm = main.lifespan(main.app)

    try:
        image_path, video_path = _make_inputs(validation_root)
        gpu = _gpu_metadata(_required_env("VALIDATION_GPU_UUID"))
        target_uuid = gpu["uuid"]
        memory: dict[str, Any] = {}
        contract_checks = {name: False for name in REQUIRED_CONTRACT_CHECKS}
        await lifespan_cm.__aenter__()
        runtime = main.app.state.runtime
        assert runtime.gpu_lifecycle is not None
        assert runtime.pool_domain is not None
        boot_id = runtime.gpu_lifecycle.boot_id
        selected_weights = main._qualification_weights(required=True)  # noqa: SLF001
        checkpoint_dir = Path(main.checkpoint_dir())
        approved_weights = [
            _approved_artifact(checkpoint_dir / "sam3.pt", kind="weight", approval_ref=model_approval_ref, expected_sha_env="VALIDATION_SAM3_SHA256"),
            _approved_artifact(checkpoint_dir / "sam3.1_multiplex.pt", kind="weight", approval_ref=model_approval_ref, expected_sha_env="VALIDATION_MULTIPLEX_SHA256"),
        ]
        if {(item["sha256"], item["size_bytes"]) for item in approved_weights} != {
            (item["sha256"], item["size_bytes"]) for item in selected_weights
        }:
            raise RuntimeError("Qualification weights do not match the native installation")
        # Temporary authority exists only in this isolated qualification process.
        runtime.gpu_lifecycle._evictable_verified = True  # noqa: SLF001
        runtime.plugin_lifecycle_verified = True
    except BaseException:
        try:
            await lifespan_cm.__aexit__(None, None, None)
        finally:
            shutil.rmtree(validation_root, ignore_errors=True)
            private_root.cleanup()
        raise

    def token(
        scope: AdmissionScope,
        *,
        generation: str | None = None,
        control_epoch: str = "2",
        owner: str = "validation",
        operation: str = "validation",
        jti: str | None = None,
    ) -> str:
        control = scope in CONTROL_SCOPES
        claims = AdmissionTokenClaims(
            backend_registry_id=REGISTRY_ID,
            gpu_resource_id=RESOURCE_ID,
            boot_id=boot_id,
            generation=generation,
            control_epoch=control_epoch,
            scope=scope,
            jti=jti or f"validation-{scope.value}-{uuid.uuid4().hex}",
            exp=int(time.time()) + 1800,
            owner=owner if control else None,
            operation=operation if control else None,
        )
        return sign_admission_token(
            claims,
            private_key=private_key,
            kid="validation",
        )

    def headers(scope: AdmissionScope, generation: str) -> dict[str, str]:
        return {
            GPU_GENERATION_HEADER: generation,
            GPU_ADMISSION_TOKEN_HEADER: token(scope, generation=generation),
        }

    async def checked_post(
        client: httpx.AsyncClient,
        path: str,
        *,
        json_body: dict[str, Any],
        request_headers: dict[str, str],
    ) -> dict[str, Any]:
        response = await client.post(path, json=json_body, headers=request_headers)
        if response.status_code >= 400:
            raise RuntimeError(
                f"{path} returned {response.status_code}: {response.text[:1000]}"
            )
        return response.json()

    try:
        async with http_client(main.app) as client:
            await bind_operator_routes(client, registry_id=REGISTRY_ID, route_secret=route_secret)
            reset = await checked_post(
                client,
                "/lifecycle/reset",
                json_body={"control_epoch": "1"},
                request_headers={
                    GPU_ADMISSION_TOKEN_HEADER: token(
                        AdmissionScope.RESET,
                        control_epoch="1",
                        operation="reset-1",
                    )
                },
            )
            assert reset["residency"]["gpu_loaded"] is False
            memory["cold_card_baseline_mb"] = _gpu_memory_mb(target_uuid)
            cold_processes = _gpu_compute_processes(target_uuid)
            if cold_processes:
                raise RuntimeError(
                    "validation GPU is not isolated before CUDA initialization: "
                    f"{cold_processes}"
                )
            memory["gpu_total_mb"] = _gpu_total_memory_mb(target_uuid)
            memory["context_baseline"] = _initialize_context_baseline(
                main.torch,
                target_uuid,
            )
            if len(memory["context_baseline"]["compute_processes"]) != 1:
                raise RuntimeError(
                    "validation process is not the sole compute process on the target GPU: "
                    f"{memory['context_baseline']['compute_processes']}"
                )

            mode = await checked_post(
                client,
                "/lifecycle/mode",
                json_body={"gate": "enforce", "control_epoch": "2"},
                request_headers={
                    GPU_ADMISSION_TOKEN_HEADER: token(
                        AdmissionScope.MODE,
                        control_epoch="2",
                        operation="mode-2",
                    )
                },
            )
            assert mode["gate"] == "enforce"
            setup = (await client.get("/setup")).json()
            if "managed_lifecycle" not in setup:
                raise AssertionError("managed lifecycle capability was not advertised")
            contract_checks["managed_lifecycle_advertised"] = True

            await checked_post(
                client,
                "/predict",
                json_body={
                    "task": {"file_path": str(image_path)},
                    "context": {
                        "type": "point",
                        "points": [[0.5, 0.5]],
                        "labels": [1],
                    },
                },
                request_headers=headers(AdmissionScope.PREDICT, "1"),
            )
            contract_checks["real_inference"] = True
            await checked_post(
                client,
                "/predict",
                json_body={
                    "task": {"file_path": str(video_path)},
                    "context": {
                        "type": "video_tracker",
                        "model_key": "sam3_video",
                        "from_frame": 0,
                        "to_frame": 3,
                        "direction": "forward",
                        "text": "red square",
                        "output_geometry": "bbox",
                    },
                },
                request_headers=headers(AdmissionScope.PREDICT, "1"),
            )
            await checked_post(
                client,
                "/predict",
                json_body={
                    "task": {"file_path": str(video_path)},
                    "context": {
                        "type": "video_tracker",
                        "model_key": "sam3_video_interactive",
                        "from_frame": 0,
                        "to_frame": 3,
                        "direction": "forward",
                        "output_geometry": "bbox",
                        "seeds": [
                            {
                                "obj_id": 1,
                                "bbox": {"x": 0.14, "y": 0.28, "w": 0.44, "h": 0.44},
                            }
                        ],
                    },
                },
                request_headers=headers(AdmissionScope.PREDICT, "1"),
            )
            pvs_model = next(
                model for model in setup["models"]
                if model["id"] == "sam3-video-interactive-tracker"
            )
            if pvs_model["tracker_context_mode"] == "session":
                pvs_job = f"qualification-pvs-{uuid.uuid4().hex}"
                pvs_token = None
                for action, first_frame, last_frame in (
                    ("start", 0, 1), ("continue", 2, 3), ("close", 0, 3)
                ):
                    control = {
                        "action": action, "job_id": pvs_job, "direction": "forward",
                    }
                    context = {
                        "type": "video_tracker",
                        "model_key": "sam3_video_interactive",
                        "from_frame": first_frame,
                        "to_frame": last_frame,
                        "direction": "forward",
                        "output_geometry": "bbox",
                        "tracker_context": control,
                    }
                    if action == "start":
                        control.update(span_start_frame=0, span_end_frame=3)
                        context["seeds"] = [{
                            "obj_id": 1,
                            "bbox": {"x": 0.14, "y": 0.28, "w": 0.44, "h": 0.44},
                        }]
                    else:
                        control["token"] = pvs_token
                    session_reply = await checked_post(
                        client, "/predict",
                        json_body={"task": {"file_path": str(video_path)}, "context": context},
                        request_headers=headers(AdmissionScope.PREDICT, "1"),
                    )
                    metadata = session_reply["meta"]["tracker_context"]
                    if action == "close":
                        assert metadata["closed"] is True
                    else:
                        assert [
                            (row["frame_index"], row["instance_id"])
                            for row in session_reply["result"]
                        ] == [(first_frame, "1"), (last_frame, "1")]
                        if pvs_token is not None:
                            assert metadata["token"] == pvs_token
                        pvs_token = metadata["token"]

            health = (await client.get("/health")).json()
            residency = health["residency"]
            assert residency["gpu_loaded"] is True
            assert residency["evictable"] is True
            assert all(
                residency["pools"][pool_id]["resident"] is True
                for pool_id in ("image", "multiplex_video", "pvs_video")
            )
            assert health["video_pool"]["active_sessions"] == 0
            effective_device = health["compute"]["effective_device"]
            if not effective_device or not effective_device.startswith("cuda"):
                raise AssertionError(
                    f"SAM3 did not remain on CUDA: {health['compute']}"
                )
            contract_checks["provider_or_device_gpu"] = True
            memory["cycle_1_loaded_mb"] = _gpu_memory_mb(target_uuid)

            drain_owner = "cycle-1"
            await checked_post(
                client,
                "/drain",
                json_body={"generation": "2"},
                request_headers={
                    GPU_GENERATION_HEADER: "2",
                    GPU_ADMISSION_TOKEN_HEADER: token(
                        AdmissionScope.DRAIN,
                        generation="2",
                        operation=drain_owner,
                    ),
                },
            )
            unloaded = await checked_post(
                client,
                "/unload",
                json_body={"generation": "2"},
                request_headers={
                    GPU_GENERATION_HEADER: "2",
                    GPU_ADMISSION_TOKEN_HEADER: token(
                        AdmissionScope.UNLOAD,
                        generation="2",
                        operation=drain_owner,
                    ),
                },
            )
            assert unloaded["unloaded_count"] == 3
            assert unloaded["residency"]["gpu_loaded"] is False
            memory["cycle_1_unloaded_mb"] = _gpu_memory_samples(target_uuid)
            memory["cycle_1_torch_unloaded_mb"] = _torch_memory_mb(main.torch)
            cycle_1_pool = await runtime.pool_domain.snapshot()
            _assert_unloaded_cycle(
                residency=unloaded["residency"],
                samples=memory["cycle_1_unloaded_mb"],
                torch_memory=memory["cycle_1_torch_unloaded_mb"],
                pool_snapshot=cycle_1_pool,
            )

            for task in (None, "tracker", "interactive"):
                body = {} if task is None else {"task": task}
                await checked_post(
                    client,
                    "/warmup",
                    json_body=body,
                    request_headers=headers(AdmissionScope.WARMUP, "3"),
                )
            health = (await client.get("/health")).json()
            assert health["residency"]["gpu_loaded"] is True
            assert health["residency"]["evictable"] is True
            assert all(
                health["residency"]["pools"][pool_id]["resident"] is True
                for pool_id in ("image", "multiplex_video", "pvs_video")
            )
            memory["cycle_2_loaded_mb"] = _gpu_memory_mb(target_uuid)

            drain_owner = "cycle-2"
            contract_checks.update(
                await exercise_lifecycle_fault_matrix(
                    client=client,
                    lifecycle=runtime.gpu_lifecycle,
                    token=token,
                    workload_scope=AdmissionScope.WARMUP,
                    drain_scope=AdmissionScope.DRAIN,
                    unload_scope=AdmissionScope.UNLOAD,
                    workload_path="/warmup",
                    workload_body={},
                    current_generation="3",
                    stale_generation="1",
                    next_generation="4",
                    drain_owner=drain_owner,
                )
            )
            unloaded = await checked_post(
                client,
                "/unload",
                json_body={"generation": "4"},
                request_headers={
                    GPU_GENERATION_HEADER: "4",
                    GPU_ADMISSION_TOKEN_HEADER: token(
                        AdmissionScope.UNLOAD,
                        generation="4",
                        operation=drain_owner,
                    ),
                },
            )
            assert unloaded["unloaded_count"] == 3
            final_health = (await client.get("/health")).json()
            assert final_health["residency"]["gpu_loaded"] is False
            assert final_health["cache"]["size"] == 0
            assert final_health["video_pool"]["active_sessions"] == 0
            memory["cycle_2_unloaded_mb"] = _gpu_memory_samples(target_uuid)
            memory["cycle_2_torch_unloaded_mb"] = _torch_memory_mb(main.torch)
            cycle_2_pool = await runtime.pool_domain.snapshot()
            _assert_unloaded_cycle(
                residency=final_health["residency"],
                samples=memory["cycle_2_unloaded_mb"],
                torch_memory=memory["cycle_2_torch_unloaded_mb"],
                pool_snapshot=cycle_2_pool,
            )
            contract_checks["full_cleanup"] = True

        _assert_repeated_memory_recovery(memory)

        leftovers = [
            str(path)
            for pattern in ("sam3vid_*", "sam3pvs_*", "sam3vid_src_*")
            for path in Path("/tmp").glob(pattern)
            if path != validation_root
        ]
        if leftovers:
            raise RuntimeError(f"temporary video artifacts remain: {leftovers}")

        from sam3_plugin.runtime_config import checkpoint_dir as resolve_checkpoint_dir

        checkpoint_dir = Path(resolve_checkpoint_dir())
        artifacts = [
            _approved_artifact(
                checkpoint_dir / "sam3.pt",
                kind="weight",
                approval_ref=model_approval_ref,
                expected_sha_env="VALIDATION_SAM3_SHA256",
            ),
            _approved_artifact(
                checkpoint_dir / "sam3.1_multiplex.pt",
                kind="weight",
                approval_ref=model_approval_ref,
                expected_sha_env="VALIDATION_MULTIPLEX_SHA256",
            ),
            _approved_artifact(
                image_path,
                kind="fixture",
                approval_ref=fixture_approval_ref,
            ),
            _approved_artifact(
                video_path,
                kind="fixture",
                approval_ref=fixture_approval_ref,
            ),
        ]
        gpu["runtime_version"] = runtime.plugin_cuda_runtime
        pool_topology = {
            pool_id: {"cap": int(snapshot["cap"])}
            for pool_id, snapshot in cycle_2_pool["pools"].items()
        }
        runtime_versions = {
            **main._plugin_runtime_versions(runtime.plugin_cuda_runtime),  # noqa: SLF001
            "plugin_id": native_plugin_id,
            "plugin_version": plugin_version,
            "artifact": _required_env("YOAO_PLUGIN_OCI_ARTIFACT"),
            "asset_manifest_sha256": _required_env("YOAO_PLUGIN_ASSET_MANIFEST_SHA256"),
            "registry_id": REGISTRY_ID,
            "gpu_resource_id": RESOURCE_ID,
            "driver_version": gpu["driver_version"],
        }
        pool_topology = {
            "registry_id": REGISTRY_ID,
            "gpu_resource_id": RESOURCE_ID,
            "pools": pool_topology,
        }
        cycles = [
            memory_cycle_evidence(
                cycle=1,
                generation="2",
                context_samples_mb=memory["context_baseline"]["samples_mb"],
                loaded_samples_mb=[memory["cycle_1_loaded_mb"]],
                unloaded_samples_mb=memory["cycle_1_unloaded_mb"],
            ),
            memory_cycle_evidence(
                cycle=2,
                generation="4",
                context_samples_mb=memory["context_baseline"]["samples_mb"],
                loaded_samples_mb=[memory["cycle_2_loaded_mb"]],
                unloaded_samples_mb=memory["cycle_2_unloaded_mb"],
            ),
        ]
        return build_managed_lifecycle_evidence(
            backend_name=native_plugin_id,
            deployment={
                "git_commit": git_commit,
                "image_id": image_id,
                "runtime_versions": runtime_versions,
                "pool_topology": pool_topology,
            },
            artifacts=artifacts,
            gpu=gpu,
            cycles=cycles,
            contract_checks=contract_checks,
            final_residency=final_health["residency"],
            runtime_ephemera_clean=True,
        )
    finally:
        try:
            await lifespan_cm.__aexit__(None, None, None)
        finally:
            shutil.rmtree(validation_root)
            private_root.cleanup()


def _failed_evidence(exc: Exception) -> dict[str, Any]:
    return build_managed_lifecycle_evidence(
        backend_name="sam3-backend",
        deployment={
            "git_commit": os.getenv("VALIDATION_GIT_COMMIT") or None,
            "image_id": os.getenv("VALIDATION_IMAGE_ID") or None,
            "runtime_versions": {"python": platform.python_version()},
            "pool_topology": {},
        },
        artifacts=[],
        gpu={
            "uuid": os.getenv("VALIDATION_GPU_UUID") or None,
            "total_memory_mb": None,
            "driver_version": None,
            "runtime_version": None,
            "visible_device_count": None,
        },
        cycles=[],
        contract_checks={name: False for name in REQUIRED_CONTRACT_CHECKS},
        final_residency=None,
        runtime_ephemera_clean=False,
        blockers=[
            {
                "code": "validation_exception",
                "message": f"validation failed with {type(exc).__name__}",
            }
        ],
    )


def main() -> None:
    try:
        with redirect_stdout(sys.stderr):
            evidence = asyncio.run(_run())
    except Exception as exc:  # noqa: BLE001 - emit fail-closed evidence before exit
        print(f"managed lifecycle validation failed: {exc}", file=sys.stderr)
        print(json.dumps(_failed_evidence(exc), ensure_ascii=False, sort_keys=True))
        raise SystemExit(1) from exc
    print(json.dumps(evidence, ensure_ascii=True, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
