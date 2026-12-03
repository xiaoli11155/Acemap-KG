"""Minimal Acemap API client with on-disk caching.

Endpoints used:
  /work/search        ?keyword=&order=desc&page=&size=
  /author/search      ?keyword=&page=&size=
  /institution/search ?keyword=&page=&size=

Acemap returns 403 for the default `requests` User-Agent, so every request
sends an explicit program identifier.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import time

import requests

BASE = "https://acemap.info/api/v1"
USER_AGENT = "AI3602-FinalProject/1.0"
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache" / "acemap"
DATA_DIR = PROJECT_ROOT / "data"


class AcemapClient:
    def __init__(self, cache_dir: pathlib.Path = CACHE_DIR, timeout: int = 25, min_interval: float = 1.0):
        self.cache_dir = pathlib.Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.min_interval = min_interval
        self._last_call = 0.0

    def _request(self, endpoint: str, params: dict) -> dict:
        key = hashlib.sha1(json.dumps([endpoint, params], sort_keys=True).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        url = f"{BASE}{endpoint}"
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                wait = self.min_interval - (time.time() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
                resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=self.timeout)
                self._last_call = time.time()
                resp.raise_for_status()
                data = resp.json()
                cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                return data
            except Exception as exc:  # noqa: BLE001 - retry on any transport error
                last_error = exc
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Acemap request failed: {endpoint} {params}: {last_error}")

    def search_work(self, keyword: str, size: int = 20, page: int = 1, order: str = "desc") -> dict:
        return self._request("/work/search", {"keyword": keyword, "order": order, "page": page, "size": size})

    def search_author(self, keyword: str, size: int = 20, page: int = 1) -> dict:
        return self._request("/author/search", {"keyword": keyword, "page": page, "size": size})

    def search_institution(self, keyword: str, size: int = 20, page: int = 1) -> dict:
        return self._request("/institution/search", {"keyword": keyword, "page": page, "size": size})
