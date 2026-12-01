"""Cancellation-safe thin pool adapter for composite RapidOCR engines."""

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

from catalog import ResolvedEngine

GPU_PROVIDERS = frozenset({"CUDAExecutionProvider", "TensorrtExecutionProvider"})
CPU_PROVIDERS = frozenset({"CPUExecutionProvider"})
COMPONENTS = ("det", "cls", "rec")

EnginePoolBusyError = ManagedPoolBusyError
EngineBuildTimeout = ManagedBuildTimeout


class EngineDeviceError(RuntimeError):
    """A constructed engine does not satisfy the configured device policy."""


@dataclass(frozen=True, slots=True)
class EngineLease:
    key: str
    engine: Any
    cache_hit: bool
    engine_load_ms: int | None


@dataclass(frozen=True, slots=True)
class EngineBuildArtifact:
    """One built engine plus conservative cleanup truth from its factory."""

    engine: Any
    cleanup_uncertain: bool = False


class _EngineKey:
    """Pool key carrying ResolvedEngine while hashing/comparing strictly by pool_key."""

    __slots__ = ("pool_key", "resolved")

    def __init__(self, resolved: ResolvedEngine) -> None:
        self.pool_key = resolved.pool_key
        self.resolved = resolved

    def __hash__(self) -> int:
        return hash(self.pool_key)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _EngineKey):
            return self.pool_key == other.pool_key
        return False

    def __repr__(self) -> str:
        return repr(self.pool_key)


ProviderInspector = Callable[[Any], dict[str, list[str] | None] | None]


class EnginePool:
    """Thin domain adapter over SDK ManagedLruPool for composite 3-session RapidOCR engines."""

    def __init__(
        self,
        cap: int,
        build_engine: Callable[[ResolvedEngine], Any],
        inspect_providers: ProviderInspector,
        *,
        preflight_engine: Callable[[ResolvedEngine], None] | None = None,
        build_timeout: float = 30.0,
        validate_engine: Callable[[Any], str | None] | None = None,
        strict_cleanup: Callable[[], None] | None = None,
    ) -> None:
        if cap <= 0:
            raise ValueError("cap must be positive")
        if build_timeout <= 0:
            raise ValueError("build_timeout must be positive")

        self._build_engine = build_engine
        self._inspect_providers = inspect_providers
        self._validate_engine = validate_engine
        self._preflight_engine = preflight_engine
        self._strict_cleanup = strict_cleanup or (lambda: None)
        self._pool: ManagedLruPool[_EngineKey, Any] = ManagedLruPool(
            cap,
            self._build,
            lambda key: key.pool_key,
            self._strict_cleanup,
            device_of=lambda _engine: None,
            provider_of=lambda _engine: None,
            preflight=(
                (lambda key: self._preflight_engine(key.resolved))
                if self._preflight_engine is not None
                else None
            ),
            snapshot_extra=self._snapshot_extra,
            build_timeout=build_timeout,
            pool_name="engine pool",
            logger_name="yoao-rapidocr-plugin.engine-pool",
        )

    def _build(self, key: _EngineKey) -> BuildArtifact[Any]:
        built = self._build_engine(key.resolved)
        cleanup_uncertain = False
        if isinstance(built, EngineBuildArtifact):
            engine = built.engine
            cleanup_uncertain = built.cleanup_uncertain
        else:
            engine = built
        built = None
        if self._validate_engine is not None:
            if cleanup_uncertain:
                engine = None
                gc.collect()
                self._strict_cleanup()
                raise EngineDeviceError("engine construction has uncertain cleanup")
            error = self._validate_engine(engine)
            if error is not None:
                engine = None
                gc.collect()
                self._strict_cleanup()
                raise EngineDeviceError(error)
        return BuildArtifact(engine, cleanup_uncertain=cleanup_uncertain)

    def _snapshot_extra(
        self,
        entries: list[tuple[_EngineKey, Any, tuple[Any, ...]]],
    ) -> Mapping[str, Any]:
        provider_groups: list[list[str]] = []
        provider_unknown = False
        per_engine: dict[str, dict[str, Any]] = {}
        for key, engine, _attachments in entries:
            inspected = self._inspect_providers(engine)
            component_chains: dict[str, list[str] | None] = {}
            engine_unknown = inspected is None
            if inspected is None:
                inspected = {}
            for component in COMPONENTS:
                providers = inspected.get(component)
                chain = list(providers) if providers else None
                component_chains[component] = chain
                if chain is None:
                    engine_unknown = True
                else:
                    provider_groups.append(chain)

            known_groups = [
                chain for chain in component_chains.values() if chain is not None
            ]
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
            elif (
                engine_unknown
                or has_non_cpu
                or len(known_groups) != len(COMPONENTS)
            ):
                resident = None
            else:
                resident = False
            primaries = [providers[0] for providers in known_groups]
            provider = (
                primaries[0]
                if not engine_unknown
                and len(primaries) == len(COMPONENTS)
                and len(set(primaries)) == 1
                else None
            )
            provider_unknown = (
                provider_unknown or engine_unknown or (has_non_cpu and not has_gpu)
            )
            per_engine[key.pool_key] = {
                "resident": resident,
                "device": (
                    "cuda"
                    if resident is True
                    else "cpu"
                    if resident is False
                    else None
                ),
                "provider": provider,
                "sessions": component_chains,
            }

        resident_values = [item["resident"] for item in per_engine.values()]
        uncertain = bool(
            self._pool.phase in {PoolPhase.CLEANING, PoolPhase.QUARANTINED}
            or self._pool._builders  # noqa: SLF001 - exact active builder check under lock
        )
        if True in resident_values:
            gpu_resident: bool | None = True
        elif uncertain or None in resident_values:
            gpu_resident = None
        else:
            gpu_resident = False

        primaries = [providers[0] for providers in provider_groups]
        effective_provider = (
            primaries[0]
            if not uncertain
            and not provider_unknown
            and primaries
            and len(primaries) == len(entries) * len(COMPONENTS)
            and len(set(primaries)) == 1
            else None
        )
        if not entries:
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
            "engines": per_engine,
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
    async def borrow(self, resolved: ResolvedEngine) -> AsyncIterator[EngineLease]:
        """Pin one engine while waiting for and holding its mutable-state lock."""

        key = _EngineKey(resolved)
        async with self._pool.borrow(key) as lease:
            yield EngineLease(
                key=resolved.pool_key,
                engine=lease.resource,
                cache_hit=lease.cache_hit,
                engine_load_ms=lease.load_ms,
            )

    async def warmup(
        self,
        resolved: ResolvedEngine,
    ) -> tuple[bool, int | None, str | None]:
        """Ensure one composite engine is resident without borrowing it."""

        return await self._pool.warmup(_EngineKey(resolved))

    async def builder_for(
        self,
        resolved: ResolvedEngine,
    ) -> asyncio.Task[Any] | None:
        return await self._pool.builder_for(_EngineKey(resolved))

    def builder_for_now(
        self,
        resolved: ResolvedEngine,
    ) -> asyncio.Task[Any] | None:
        return self._pool.builder_for_now(_EngineKey(resolved))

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
        return await self._pool.snapshot()


__all__ = [
    "COMPONENTS",
    "CPU_PROVIDERS",
    "EngineBuildArtifact",
    "EngineBuildTimeout",
    "EngineDeviceError",
    "EngineLease",
    "EnginePool",
    "EnginePoolBusyError",
    "GPU_PROVIDERS",
]
