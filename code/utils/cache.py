"""
APEX Disk-Based LLM Response Cache.

key = sha256(model + system_prompt + user_prompt)
Store in .apex_cache/{key[:2]}/{key}.json
Two-level directory avoids too many files in one dir.
"""

import hashlib
import json
import os
from pathlib import Path


class Cache:
    """Disk-based cache for LLM responses to avoid duplicate API calls."""

    def __init__(self, cache_dir: str = ".apex_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0

    def _key_path(self, key: str) -> Path:
        """Two-level directory: first 2 chars as bucket."""
        bucket = key[:2]
        bucket_dir = self.cache_dir / bucket
        bucket_dir.mkdir(exist_ok=True)
        return bucket_dir / f"{key}.json"

    @staticmethod
    def make_key(model: str, system: str, prompt: str) -> str:
        """Generate SHA256 hash key from model + prompts."""
        raw = f"{model}||{system}||{prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        """Return cached response string, or None on miss."""
        path = self._key_path(key)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self._hits += 1
                return data.get("response")
            except (json.JSONDecodeError, KeyError):
                return None
        self._misses += 1
        return None

    def set(self, key: str, value: str) -> None:
        """Store response string in cache."""
        path = self._key_path(key)
        data = {"response": value}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @property
    def stats(self) -> dict:
        return {"hits": self._hits, "misses": self._misses}
