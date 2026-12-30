"""GPU Coordinator for clean 0-MB VRAM handoff between Plinth Native, JoyCaption, LoRA training, and Experimental Training."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Callable, Optional

HEAVY_OWNERS = ("captioning", "training", "experimental")

OWNER_LABELS = {
    "training": "LoRA training",
    "captioning": "JoyCaption tagging",
    "experimental": "Experimental Training",
    "native": "image generation",
}


class GpuBusyError(RuntimeError):
    """Raised when the GPU is currently held by a mutually exclusive task."""

    def __init__(self, message: str, owner: str = "busy", detail: str = "") -> None:
        super().__init__(message)
        self.owner = owner
        self.detail = detail


class GpuCoordinator:
    """Tracks GPU ownership across idle, native, captioning, training, and experimental.

    Before a heavy task starts, automatically unloads the Plinth Native inference
    worker (when idle) so 100% of VRAM (0 MB held) is released. Blocks starting
    mutually exclusive GPU tasks (Generate, Upscale, Train, Captioning,
    Experimental Training) with a clear "GPU busy" error rather than queueing
    silently.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._owner: str = "idle"
        self._detail: str = ""
        self._updated_at: str = self._now()
        self._native_unloader: Optional[Callable[[], Any]] = None
        self._live_checkers: dict[str, Callable[[], bool]] = {}

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _label_for(owner: str) -> str:
        return OWNER_LABELS.get(owner, owner or "another task")

    def register_native_unloader(self, fn: Callable[[], Any]) -> None:
        with self._lock:
            self._native_unloader = fn

    def register_live_checker(self, owner: str, fn: Callable[[], bool]) -> None:
        """Register a callback that returns True while owner is actually running."""
        with self._lock:
            self._live_checkers[owner] = fn

    def _is_native_job_active_locked(self) -> bool:
        fn = self._live_checkers.get("native_busy")
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:
            return False

    def _sync_live_owners_locked(self) -> None:
        if self._owner in self._live_checkers and self._owner != "native_busy":
            try:
                still_running = bool(self._live_checkers[self._owner]())
            except Exception:
                still_running = False
            if not still_running:
                self._owner = "idle"
                self._detail = ""
                self._updated_at = self._now()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self._sync_live_owners_locked()
            return {
                "owner": self._owner,
                "detail": self._detail,
                "updated_at": self._updated_at,
            }

    def check_native_allowed(self, task_label: str = "Plinth Native generation") -> None:
        """Raise GpuBusyError if a heavy task currently owns the GPU."""
        with self._lock:
            self._sync_live_owners_locked()
            if self._owner in HEAVY_OWNERS:
                label = self._label_for(self._owner)
                suffix = f" ({self._detail})" if self._detail else ""
                raise GpuBusyError(
                    f"GPU busy: cannot start {task_label} while {label}{suffix} is using the GPU. "
                    f"Wait for it to finish or stop it first.",
                    owner=self._owner,
                    detail=self._detail,
                )

    def acquire_native(self, detail: str = "") -> dict[str, Any]:
        with self._lock:
            self._sync_live_owners_locked()
            if self._owner in HEAVY_OWNERS:
                label = self._label_for(self._owner)
                suffix = f" ({self._detail})" if self._detail else ""
                raise GpuBusyError(
                    f"GPU busy: cannot start Plinth Native generation while {label}{suffix} is using the GPU. "
                    f"Wait for it to finish or stop it first.",
                    owner=self._owner,
                    detail=self._detail,
                )
            self._owner = "native"
            self._detail = detail
            self._updated_at = self._now()
            return self.get_status()

    def release_native(self) -> dict[str, Any]:
        with self._lock:
            if self._owner == "native":
                self._owner = "idle"
                self._detail = ""
                self._updated_at = self._now()
            return self.get_status()

    def acquire_for_heavy_task(self, owner: str, detail: str = "") -> dict[str, Any]:
        """Claim GPU for 'captioning', 'training', or 'experimental'.

        Raises GpuBusyError if another heavy task or an active Generate/Upscale
        job is currently running. Unloads idle Plinth Native first so 0 MB VRAM remains.
        """
        if owner not in HEAVY_OWNERS:
            raise ValueError(f"Unsupported heavy GPU owner: {owner}")
        unloader: Optional[Callable[[], Any]] = None
        with self._lock:
            self._sync_live_owners_locked()
            if self._owner in HEAVY_OWNERS:
                label = self._label_for(self._owner)
                suffix = f" ({self._detail})" if self._detail else ""
                raise GpuBusyError(
                    f"GPU busy: {label}{suffix} is currently using the GPU. "
                    f"Wait for it to finish or stop it first.",
                    owner=self._owner,
                    detail=self._detail,
                )
            if self._is_native_job_active_locked():
                raise GpuBusyError(
                    "GPU busy: a Generate or Upscale job is currently running. "
                    "Wait for it to finish first.",
                    owner="native",
                    detail=self._detail,
                )
            unloader = self._native_unloader
        # Call unloader outside lock to avoid deadlock if unloader calls release_native()
        if unloader is not None:
            try:
                unloader()
            except Exception:
                pass
        with self._lock:
            self._sync_live_owners_locked()
            if self._owner in HEAVY_OWNERS:
                label = self._label_for(self._owner)
                suffix = f" ({self._detail})" if self._detail else ""
                raise GpuBusyError(
                    f"GPU busy: {label}{suffix} is currently using the GPU. "
                    f"Wait for it to finish or stop it first.",
                    owner=self._owner,
                    detail=self._detail,
                )
            if self._is_native_job_active_locked():
                raise GpuBusyError(
                    "GPU busy: a Generate or Upscale job is currently running. "
                    "Wait for it to finish first.",
                    owner="native",
                    detail=self._detail,
                )
            self._owner = owner
            self._detail = detail
            self._updated_at = self._now()
            return {
                "owner": self._owner,
                "detail": self._detail,
                "updated_at": self._updated_at,
            }

    def release_heavy_task(self, owner: str) -> dict[str, Any]:
        with self._lock:
            if self._owner == owner:
                self._owner = "idle"
                self._detail = ""
                self._updated_at = self._now()
            return {
                "owner": self._owner,
                "detail": self._detail,
                "updated_at": self._updated_at,
            }

    def reset(self) -> None:
        """Reset state (primarily for tests)."""
        with self._lock:
            self._owner = "idle"
            self._detail = ""
            self._updated_at = self._now()


gpu_coordinator = GpuCoordinator()
