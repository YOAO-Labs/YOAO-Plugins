"""Cancellation-safe thin pool adapter for ONNXTools' three lazy inference handles."""

from __future__ import annotations

import asyncio
import gc
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from yoao_plugin_sdk.inference.runtime import (
    BuildArtifact,
    ManagedBuildTimeout,
    ManagedLruPool,
    ManagedPoolBusyError,
    PoolPhase,
)
from yoao_plugin_sdk.inference.runtime.uv_qualification import UvGpuQualification

HANDLE_ORDER = ("pipeline", "detector", "va")
HANDLE_SESSION_COUNTS = {"pipeline": 2, "detector": 1, "va": 1}
GPU_PROVIDERS = frozenset({"CUDAExecutionProvider", "TensorrtExecutionProvider"})
CPU_PROVIDERS = frozenset({"CPUExecutionProvider"})

HandlePoolBusyError = ManagedPoolBusyError
HandleBuildTimeout = ManagedBuildTimeout


class HandleDeviceError(RuntimeError):
    """A constructed handle does not satisfy the configured device policy."""


@dataclass(frozen=True, slots=True)
class HandleLease:
    name: str
    handle: Any
    cache_hit: bool
    handle_load_ms: int | None


ProviderInspector = Callable[[str, Any], list[list[str]] | None]


def _classify_provider_groups(
    inspected: list[list[str]] | None,
) -> tuple[bool | None, str | None, str | None, list[list[str]], bool]:
    known_groups: list[list[str]] = []
    handle_unknown = inspected is None
    if inspected is not None:
        for providers in inspected:
            if providers:
                known_groups.append(providers)
            else:
                handle_unknown = True
    has_gpu = any(
        provider in GPU_PROVIDERS
        for providers in known_groups
        for provider in providers
    )
    has_non_cpu = any(
        provider not in CPU_PROVIDERS
        for providers in known_groups
        for provider in providers
    )
    if has_gpu:
        resident: bool | None = True
    elif handle_unknown or has_non_cpu or not known_groups:
        resident = None
    else:
        resident = False
    primaries = [providers[0] for providers in known_groups]
    provider = (
        primaries[0]
        if not handle_unknown and primaries and len(set(primaries)) == 1
        else None
    )
    device = "cuda" if resident is True else "cpu" if resident is False else None
    return resident, device, provider, known_groups, handle_unknown


class HandlePool:
    """Thin domain adapter over SDK ManagedLruPool for ONNXTools' fixed handles."""

    def __init__(
        self,
        factories: Mapping[str, Callable[[], Any]],
        inspect_providers: ProviderInspector,
        *,
        build_timeout: float = 30.0,
        validate_handle: Callable[[str, Any], str | None] | None = None,
        strict_cleanup: Callable[[], None] | None = None,
        uv_gpu: UvGpuQualification | None = None,
    ) -> None:
        if set(factories) != set(HANDLE_ORDER):
            raise ValueError(f"factories must define exactly {HANDLE_ORDER!r}")
        if build_timeout <= 0:
            raise ValueError("build_timeout must be positive")

        self._factories = dict(factories)
        self._inspect_providers = inspect_providers
        self._validate_handle = validate_handle
        self._uv_gpu = uv_gpu
        self._strict_cleanup = strict_cleanup or self._sync_cuda
        self._pool: ManagedLruPool[str, Any] = ManagedLruPool(
            len(HANDLE_ORDER),
            self._build,
            self._key_str,
            self._strict_cleanup,
            device_of=self._device_of,
            provider_of=self._provider_of,
            preflight=self._validate_name,
            snapshot_extra=self._snapshot_extra,
            build_timeout=build_timeout,
            pool_name="handle pool",
            logger_name="onnxtools-backend.handle-pool",
        )

    @staticmethod
    def _key_str(name: str) -> str:
        return f"onnxtools/{name}"

    def _validate_name(self, name: str) -> None:
        if name not in self._factories:
            raise ValueError(f"unknown handle {name!r}")

    def _sync_cuda(self) -> None:
        if self._uv_gpu is not None:
            self._uv_gpu.probe.used_bytes()

    def _build(self, name: str) -> BuildArtifact[Any]:
        if self._uv_gpu is not None:
            self._uv_gpu.verify_model(name, lambda: self._create_handle(name))
        return BuildArtifact(self._create_handle(name))

    def _create_handle(self, name: str) -> Any:
        handle = self._factories[name]()
        if self._validate_handle is not None:
            error = self._validate_handle(name, handle)
            if error is not None:
                handle = None
                gc.collect()
                self._strict_cleanup()
                raise HandleDeviceError(error)
        return handle

    def _device_of(self, handle: Any) -> str | None:
        return getattr(handle, "device", None)

    def _provider_of(self, _handle: Any) -> str | None:
        return None

    def _snapshot_extra(
        self,
        entries: list[tuple[str, Any, tuple[Any, ...]]],
    ) -> Mapping[str, Any]:
        entry_map = {name: resource for name, resource, _ in entries}
        cleaning = self._pool.phase is PoolPhase.CLEANING
        quarantined = self._pool.phase is PoolPhase.QUARANTINED
        provider_groups: list[list[str]] = []
        provider_unknown = False
        per_handle: dict[str, dict[str, Any]] = {}
        per_pool: dict[str, dict[str, Any]] = {}

        for name in HANDLE_ORDER:
            resource = entry_map.get(name)
            is_building = self._pool.build_stage(name) is not None
            if resource is None:
                resident: bool | None = (
                    None if (is_building or cleaning or quarantined) else False
                )
                per_handle[name] = {
                    "resident": resident,
                    "device": None,
                    "provider": None,
                }
                per_pool[name] = {
                    "cap": 1,
                    "current_size": 0,
                    "builders": int(is_building),
                    "borrowers": 0,
                    "waiters": 0,
                    "cleanup_in_progress": cleaning,
                    "cleanup_failed": quarantined,
                    "gpu_resident": resident,
                    "device": None,
                    "provider": None,
                }
                continue

            inspected = self._inspect_providers(name, resource)
            handle_resident, handle_device, handle_provider, known_groups, unknown = (
                _classify_provider_groups(inspected)
            )
            provider_groups.extend(known_groups)
            provider_unknown = provider_unknown or unknown
            per_handle[name] = {
                "resident": handle_resident,
                "device": handle_device,
                "provider": handle_provider,
            }
            per_pool[name] = {
                "cap": 1,
                "current_size": 1,
                "builders": int(is_building),
                "borrowers": 0,
                "waiters": 0,
                "cleanup_in_progress": cleaning,
                "cleanup_failed": quarantined,
                "gpu_resident": handle_resident,
                "device": handle_device,
                "provider": handle_provider,
            }

        handle_values = [item["resident"] for item in per_handle.values()]
        if True in handle_values:
            gpu_resident: bool | None = True
        elif None in handle_values:
            gpu_resident = None
        else:
            gpu_resident = False

        primary_providers = [providers[0] for providers in provider_groups]
        effective_provider = (
            primary_providers[0]
            if not provider_unknown
            and primary_providers
            and len(set(primary_providers)) == 1
            else None
        )
        if not entry_map:
            device = None
        elif gpu_resident is True:
            device = "cuda"
        elif gpu_resident is False:
            device = "cpu"
        else:
            device = None

        return {
            "gpu_resident": gpu_resident,
            "device": device,
            "provider": effective_provider,
            "session_count": len(provider_groups),
            "handles": per_handle,
            "pools": per_pool,
        }

    @property
    def cap(self) -> int:
        return self._pool.cap

    @property
    def build_timeout(self) -> float:
        return self._pool._build_timeout  # noqa: SLF001

    @build_timeout.setter
    def build_timeout(self, value: float) -> None:
        self._pool._build_timeout = value  # noqa: SLF001

    @asynccontextmanager
    async def borrow(self, name: str) -> AsyncIterator[HandleLease]:
        """Borrow one handle and serialize access to its mutable upstream object."""

        self._validate_name(name)
        async with self._pool.borrow(name) as lease:
            yield HandleLease(
                name=name,
                handle=lease.resource,
                cache_hit=lease.cache_hit,
                handle_load_ms=lease.load_ms,
            )

    async def warmup(self, name: str) -> tuple[bool, int | None]:
        """Ensure a handle is resident without borrowing it for inference."""

        self._validate_name(name)
        cache_hit, load_ms, _evicted = await self._pool.warmup(name)
        return cache_hit, load_ms

    async def builder_for(self, name: str) -> asyncio.Task[Any] | None:
        self._validate_name(name)
        return await self._pool.builder_for(name)

    def builder_for_now(self, name: str) -> asyncio.Task[Any] | None:
        self._validate_name(name)
        return self._pool.builder_for_now(name)

    async def unload_all(
        self,
        *,
        reason: str = "idle",
        idle_before: float | None = None,
        force_cleanup: bool = False,
    ) -> int:
        return await self._pool.unload_all(
            reason=reason,
            idle_before=idle_before,
            force_cleanup=force_cleanup,
        )

    async def unload_idle(self, *, idle_before: float) -> int:
        return await self._pool.unload_idle(idle_before=idle_before)

    async def shutdown(self) -> None:
        await self._pool.shutdown()

    async def snapshot(self) -> dict[str, Any]:
        snap = await self._pool.snapshot()
        order_index = {f"onnxtools/{name}": i for i, name in enumerate(HANDLE_ORDER)}
        snap["loaded_keys"] = sorted(
            snap["loaded_keys"],
            key=lambda item: order_index.get(item["key"], len(HANDLE_ORDER)),
        )
        borrowers_by_key = {
            item["key"].removeprefix("onnxtools/"): item["borrowers"]
            for item in snap["loaded_keys"]
        }
        for name, pool_snap in snap["pools"].items():
            pool_snap["borrowers"] = borrowers_by_key.get(name, 0)
        return snap


__all__ = [
    "CPU_PROVIDERS",
    "GPU_PROVIDERS",
    "HANDLE_ORDER",
    "HANDLE_SESSION_COUNTS",
    "HandleBuildTimeout",
    "HandleDeviceError",
    "HandleLease",
    "HandlePool",
    "HandlePoolBusyError",
]
