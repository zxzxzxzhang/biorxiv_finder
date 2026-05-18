"""Simple file-based cache (no external deps)."""

from __future__ import annotations
import hashlib
import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import Optional, Any


# Bump this whenever the meaning of cached values changes (bug fixes that
# would make previously-cached values wrong). Old entries are then ignored
# transparently — no need for users to delete the cache dir.
#
# History:
#   v1: initial
#   v2: URL-encoding bug fix (server_of: entries from v1 are unreliable;
#       match: entries from v1 may say found=false when they should have
#       found a preprint)
CACHE_SCHEMA_VERSION = 2


class FileCache:
    """Tiny key→json file cache with TTL.

    Keys are arbitrary strings; values must be JSON-serializable.

    All keys are silently prefixed with the current CACHE_SCHEMA_VERSION,
    so a code change that bumps the version invalidates old entries.
    """

    def __init__(self, cache_dir: str | os.PathLike):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()

    def _versioned_key(self, key: str) -> str:
        return f"v{CACHE_SCHEMA_VERSION}:{key}"

    def _path(self, key: str) -> Path:
        vkey = self._versioned_key(key)
        h = hashlib.md5(vkey.encode("utf-8")).hexdigest()
        return self.dir / f"{h}.json"

    def get(self, key: str) -> Optional[Any]:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            with self._lock, p.open("r", encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None

        # Defense in depth: also verify schema version inside the payload.
        # (The hashed filename already segments by version, but if someone
        # rolled back the code with new cache files present, this catches it.)
        if obj.get("_schema") != CACHE_SCHEMA_VERSION:
            return None

        expires_at = obj.get("_expires_at", 0)
        if expires_at > 0 and time.time() > expires_at:
            try:
                p.unlink()
            except OSError:
                pass
            return None
        return obj.get("data")

    def set(self, key: str, data: Any, ttl_seconds: int = 86400 * 7) -> None:
        p = self._path(key)
        expires_at = time.time() + ttl_seconds if ttl_seconds > 0 else 0
        body = {
            "_key": key,
            "_schema": CACHE_SCHEMA_VERSION,
            "_created_at": time.time(),
            "_expires_at": expires_at,
            "data": data,
        }
        tmp = p.with_suffix(".tmp")
        try:
            with self._lock:
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump(body, f, ensure_ascii=False, default=str)
                tmp.replace(p)
        except OSError:
            # cache write failure shouldn't break the pipeline
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass


# Default cache TTLs
TTL_FOUND = 60 * 60 * 24 * 30    # 30 days
TTL_NOT_FOUND = 60 * 60 * 24 * 7  # 7 days
TTL_ERROR = 60 * 60 * 6           # 6 hours
