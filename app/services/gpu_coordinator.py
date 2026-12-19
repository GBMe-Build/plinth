"""GPU Coordinator for clean 0-MB VRAM handoff between Plinth Native, JoyCaption, and Kohya training."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Callable, Optional


class GpuBusyError(RuntimeError):
    """Raised when the GPU is currently held by a mutually exclusive task."""

    def __init__(self, message: str, owner: str, detail: str = "") -> None:
        super().__init__(message)
        self.owner = owner
        self.detail = detail


class GpuCoordinator:
    """Tracks GPU ownership across idle, native, captioning, and training.

    Before captioning or training starts, automatically unloads the Plinth Native
    inference worker so 100% of VRAM (0 MB held) is released. Blocks starting
    native generation while training or captioning is active.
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

    def register_native_unloader(self, fn: Callable[[], Any]) -> None:
        with self._lock:
            self._native_unloader = fn

    def register_live_checker(self, owner: str, fn: Callable[[], bool]) -> None:
        """Register a callback that returns True while owner ('training'/'captioning') is actually running."""
        with self._lock:
            self._live_checkers[owner] = fn

    def _sync_live_owners_locked(self) -> None:
        if self._owner in self._live_checkers:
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

    def acquire_native(self, detail: str = "") -> dict[str, Any]:
        with self._lock:
            self._sync_live_owners_locked()
            if self._owner in ("training", "captioning"):
                label = "Kohya training" if self._owner == "training" else "JoyCaption tagging"
                suffix = f" ({self._detail})" if self._detail else ""
                raise GpuBusyError(
                    f"Cannot start Plinth Native generation while {label}{suffix} is using the GPU. "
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
        """Claim GPU for 'captioning' or 'training', unloading Plinth Native first so 0 MB VRAM remains."""
        if owner not in ("captioning", "training"):
            raise ValueError(f"Unsupported heavy GPU owner: {owner}")
        unloader: Optional[Callable[[], Any]] = None
        with self._lock:
            unloader = self._native_unloader
        # Call unloader outside lock to avoid deadlock if unloader calls release_native()
        if unloader is not None:
            try:
                unloader()
            except Exception:
                pass
        with self._lock:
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
