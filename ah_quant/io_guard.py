"""
Cross-Process File Locking (`fcntl.flock`) & Atomic JSON Persistence (`os.replace`).

Eliminates two production concurrency hazards when `PaperTradingDaemon` and FastAPI
(`uvicorn` workers / threadpool) execute simultaneously:
1. Torn / truncated JSON reads (`JSONDecodeError` during non-atomic `open(..., "w")` / `write_text`).
2. Cross-process & multi-thread read-modify-write races and duplicate broker order submissions.
"""
from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar

T = TypeVar("T")


class _ProcessLockEntry:
    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.depth = 0
        self.fd: Optional[int] = None


_REGISTRY_GUARD = threading.Lock()
_LOCK_REGISTRY: Dict[str, _ProcessLockEntry] = {}


def _get_lock_entry(canonical_key: str) -> _ProcessLockEntry:
    with _REGISTRY_GUARD:
        entry = _LOCK_REGISTRY.get(canonical_key)
        if entry is None:
            entry = _ProcessLockEntry()
            _LOCK_REGISTRY[canonical_key] = entry
        return entry


class FileLock:
    """
    Re-entrant cross-thread (`threading.RLock`) and cross-process (`fcntl.flock`) exclusive mutex.
    Automatically released by the OS kernel if a holding process terminates unexpectedly.
    """

    def __init__(self, lock_path: Path | str, timeout: float = 60.0, poll_interval: float = 0.02):
        self.lock_path = Path(lock_path)
        self.timeout = max(0.0, float(timeout))
        self.poll_interval = max(0.005, float(poll_interval))
        self._key = str(self.lock_path.resolve())
        self._entry = _get_lock_entry(self._key)

    def acquire(self) -> None:
        deadline = time.monotonic() + self.timeout
        acquired_thread = self._entry.rlock.acquire(timeout=self.timeout if self.timeout > 0 else -1)
        if not acquired_thread:
            raise TimeoutError(f"Timed out waiting for thread lock on {self.lock_path}")

        if self._entry.depth > 0:
            self._entry.depth += 1
            return

        fd: Optional[int] = None
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for cross-process flock on {self.lock_path}")
                    time.sleep(min(self.poll_interval, max(0.005, deadline - time.monotonic())))
            self._entry.fd = fd
            self._entry.depth = 1
        except BaseException:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._entry.rlock.release()
            raise

    def release(self) -> None:
        if self._entry.depth <= 0:
            return
        self._entry.depth -= 1
        try:
            if self._entry.depth == 0 and self._entry.fd is not None:
                fd = self._entry.fd
                self._entry.fd = None
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
        finally:
            self._entry.rlock.release()

    def __enter__(self) -> "FileLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


def atomic_write_json(path: Path | str, payload: Any, indent: int = 2) -> None:
    """
    Serialize `payload` to UTF-8 JSON and atomically publish via same-directory
    `NamedTemporaryFile` + `flush` + `os.fsync` + `os.replace`.
    Concurrent readers always observe either the complete previous file or complete new file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent)

    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_name = tf.name
            tf.write(serialized)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_name, str(target))
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def read_json_safe(path: Path | str, default_factory: Callable[[], T]) -> T:
    """Read UTF-8 JSON file safely, returning `default_factory()` only if missing or corrupt."""
    target = Path(path)
    if not target.exists():
        return default_factory()
    try:
        raw = target.read_text(encoding="utf-8")
        if not raw.strip():
            return default_factory()
        return json.loads(raw)
    except Exception:
        return default_factory()
