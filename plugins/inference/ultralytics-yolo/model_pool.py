"""Thin YOLO adapter over ``yoao_plugin_sdk.inference.runtime.ManagedLruPool``."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from yoao_plugin_sdk.inference.runtime import (
    BuildArtifact,
    ManagedBuildTimeout,
    ManagedLruPool,
    ManagedPoolBusyError,
    run_blocking_until_complete,
)

from observability import (
    record_pool_evict,
    record_pool_idle_unload,
    record_pool_load,
    update_pool_size,
)

if TYPE_CHECKING:
    from ultralytics import YOLO

ModelKey = tuple[str, str, str]
EvictReason = Literal["lru", "manual", "idle_timeout"]
PoolBusyError = ManagedPoolBusyError
ModelBuildTimeout = ManagedBuildTimeout


@dataclass(frozen=True, slots=True)
class ModelLease:
    """Model handle whose lifetime is bounded by ``ModelPool.borrow``."""

    key: ModelKey
    model: "YOLO"
    cache_hit: bool
    model_load_ms: int | None


@dataclass(frozen=True, slots=True)
class _BuildRequest:
    key: ModelKey
    # Only the caller that starts a cold build supplies its verified input.
    load: Callable[[], "YOLO"] | None = field(default=None, compare=False, repr=False)


class ModelPool:
    """LRU pool for YOLO models backed by SDK ``ManagedLruPool``."""

    def __init__(
        self,
        cap: int,
        build_model: Callable[[str, str, str], "YOLO"],
        free_gpu_memory: Callable[[], None],
        *,
        build_timeout: float = 30.0,
        prepare: Callable[[str, str, str], Callable[[], "YOLO"]] | None = None,
    ) -> None:
        self._build_model = build_model
        self._prepare = prepare
        self._class_names: dict[ModelKey, list[dict[str, Any]]] = {}
        self._pending_class_names: dict[ModelKey, list[dict[str, Any]]] = {}
        self._pool: ManagedLruPool[_BuildRequest, Any] = ManagedLruPool(
            cap=cap,
            build_resource=self._build_resource,
            strict_cleanup=free_gpu_memory,
            build_timeout=build_timeout,
            key_to_str=self._key_str,
            device_of=lambda model: getattr(model, "device", None),
            pool_name="model pool",
            on_load=self._on_load,
            on_evict=self._on_evict,
            on_idle_unload=self._on_idle_unload,
            on_size_change=update_pool_size,
        )

    @property
    def cap(self) -> int:
        return self._pool.cap

    @property
    def _build_timeout(self) -> float:
        return self._pool._build_timeout  # noqa: SLF001

    @_build_timeout.setter
    def _build_timeout(self, value: float) -> None:
        self._pool._build_timeout = value  # noqa: SLF001

    def __len__(self) -> int:
        return len(self._pool)

    def has(self, key: ModelKey) -> bool:
        return self._pool.is_loaded(_BuildRequest(key))

    async def _request(self, key: ModelKey) -> _BuildRequest:
        request = _BuildRequest(key)
        if (
            self._prepare is None
            or self._pool.is_loaded(request)
            or self._pool.builder_for_now(request) is not None
        ):
            return request
        # The SDK quarantines a pool after a failed native build. An absent weight
        # is not a build failure and must not evict a resident model or taint the pool.
        load = await run_blocking_until_complete(self._prepare, *key)
        return _BuildRequest(key, load)

    def class_names(
        self, task: str, series: str | None = None, size: str | None = None
    ) -> list[dict[str, Any]] | None:
        """Return the class table cached after the first successful task build."""

        if series is not None and size is not None:
            return self._class_names.get((task, series, size))
        return next(
            (
                names
                for key, names in self._class_names.items()
                if key[0] == task and not key[1].startswith("trained:")
            ),
            None,
        )

    @staticmethod
    def _key_str(request: _BuildRequest) -> str:
        task, series, size = request.key
        return f"{series}/{size}/{task}"

    def _build_resource(self, request: _BuildRequest) -> BuildArtifact[Any]:
        key = request.key
        model = request.load() if request.load else self._build_model(*key)
        if key not in self._class_names:
            names = getattr(model, "names", None)
            if isinstance(names, dict) and names:
                self._pending_class_names[key] = [
                    {"index": int(index), "name": str(name)}
                    for index, name in sorted(
                        names.items(), key=lambda item: int(item[0])
                    )
                ]
        return BuildArtifact(resource=model)

    def _on_load(
        self, request: _BuildRequest, _load_ms: int, _evicted_key: str | None
    ) -> None:
        key = request.key
        pending = self._pending_class_names.pop(key, None)
        if pending is not None and key not in self._class_names:
            self._class_names[key] = pending
        task, series, size = key
        record_pool_load(task, series, size)

    @staticmethod
    def _on_evict(_key: ModelKey, reason: str) -> None:
        if reason == "lru":
            record_pool_evict()

    @staticmethod
    def _on_idle_unload(count: int) -> None:
        for _ in range(count):
            record_pool_idle_unload()

    @asynccontextmanager
    async def borrow(
        self,
        task: str,
        series: str,
        size: str,
    ) -> AsyncIterator[ModelLease]:
        """Borrow one model and serialize mutable ultralytics use per entry."""

        key = (task, series, size)
        async with self._pool.borrow(await self._request(key)) as lease:
            yield ModelLease(
                key=key,
                model=lease.resource,
                cache_hit=lease.cache_hit,
                model_load_ms=lease.load_ms,
            )

    async def warmup(
        self,
        task: str,
        series: str,
        size: str,
    ) -> tuple[bool, int | None, str | None]:
        """Ensure one model is resident without borrowing it for inference."""

        return await self._pool.warmup(await self._request((task, series, size)))

    async def builder_for(
        self,
        task: str,
        series: str,
        size: str,
    ) -> asyncio.Task[Any] | None:
        """Return the active builder task for ``key`` if one exists."""

        return await self._pool.builder_for(_BuildRequest((task, series, size)))

    def builder_for_now(
        self,
        task: str,
        series: str,
        size: str,
    ) -> asyncio.Task[Any] | None:
        """Return the active builder task without awaiting the pool lock."""

        return self._pool.builder_for_now(_BuildRequest((task, series, size)))

    async def unload_all(
        self,
        reason: str = "manual",
        *,
        force_cleanup: bool = False,
    ) -> int:
        return await self._pool.unload_all(reason=reason, force_cleanup=force_cleanup)

    async def unload_idle(self, *, idle_before: float) -> int:
        return await self._pool.unload_idle(idle_before=idle_before)

    async def shutdown(self) -> None:
        await self._pool.shutdown()

    async def snapshot(self) -> dict[str, Any]:
        return await self._pool.snapshot()


__all__ = [
    "ModelBuildTimeout",
    "ModelKey",
    "ModelLease",
    "ModelPool",
    "PoolBusyError",
]
