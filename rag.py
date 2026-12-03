"""Thin, cached client for the LiteratureExplorer endpoint (system under test).

Replaces the Ragas quickstart demo RAG. Every call is appended to a JSONL file
(raw responses, latency, status, attempts), so results can be re-checked
without calling the endpoint again and the ~1,000 request budget is protected.
API keys are read from the environment and never written to the cache.
"""

import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

RETRY_STATUS = {429, 502, 503, 504}  # wait and retry, never in a tight loop
CONTEXT_LIST_KEYS = (
    "retrievalResults", "contexts", "retrieved_contexts", "chunks",
    "results", "documents", "passages", "context", "sources",
)
TEXT_KEYS = ("text", "content", "chunk", "body", "page_content")


class BudgetExceeded(RuntimeError):
    pass


class EndpointClient:
    def __init__(
        self,
        cache_path: str = "data/raw_responses.jsonl",
        max_attempts: int = 3,
        backoff_s: float = 5.0,
        timeout_s: float = 90.0,
        budget: int = 950,
    ):
        self.base = os.environ["ENDPOINT_BASE_URL"].rstrip("/")
        self._key = os.environ["ENDPOINT_API_KEY"]
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s
        self.timeout_s = timeout_s
        self.budget = budget
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.attempts_used = 0
        self._load()

    # ---------- cache ----------
    @staticmethod
    def _is_final(rec: Dict[str, Any]) -> bool:
        """Timeouts and retryable statuses are NOT cached results; they get retried."""
        return rec.get("status") is not None and rec["status"] not in RETRY_STATUS

    def _load(self):
        if not self.cache_path.exists():
            return
        with self.cache_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                self.attempts_used += rec.get("attempts", 1)
                if self._is_final(rec):
                    self._cache[rec["key"]] = rec

    @staticmethod
    def _make_key(route: str, payload: Any, auth: str, raw_body: Optional[str], tag: str) -> str:
        blob = json.dumps([route, payload, auth, raw_body, tag], sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()

    # ---------- core call ----------
    def call(
        self,
        route: str,
        payload: Optional[dict] = None,
        *,
        auth: str = "valid",          # "valid" | "none" | "wrong"  (for error-handling tests)
        raw_body: Optional[str] = None,  # send this exact string (malformed JSON tests)
        tag: str = "",                # use e.g. "repeat-2" to get a fresh sample of the same query
    ) -> Dict[str, Any]:
        key = self._make_key(route, payload, auth, raw_body, tag)
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        headers = {"Content-Type": "application/json"}
        if auth == "valid":
            headers["Authorization"] = f"Bearer {self._key}"
        elif auth == "wrong":
            headers["Authorization"] = "Bearer invalid-key-for-testing"

        data = raw_body if raw_body is not None else json.dumps(payload)
        status, body, error, latency, attempts = None, None, None, None, 0

        for attempt in range(1, self.max_attempts + 1):
            with self._lock:
                if self.attempts_used >= self.budget:
                    raise BudgetExceeded(
                        f"Request budget of {self.budget} reached; refusing to call the endpoint."
                    )
                self.attempts_used += 1
            attempts = attempt
            t0 = time.perf_counter()
            try:
                r = requests.post(
                    f"{self.base}{route}", headers=headers, data=data.encode("utf-8"),
                    timeout=self.timeout_s,
                )
                latency = time.perf_counter() - t0
                status, error = r.status_code, None
                try:
                    body = r.json()
                except ValueError:
                    body = r.text
            except requests.RequestException as e:
                latency = time.perf_counter() - t0
                status, body, error = None, None, type(e).__name__  # no URL/headers in the log
            if status is not None and status not in RETRY_STATUS:
                break
            if attempt < self.max_attempts:
                time.sleep(self.backoff_s * attempt)  # 5 s, 10 s, ...

        rec = {
            "key": key,
            "route": route,
            "payload": payload,
            "raw_body": raw_body,
            "auth": auth,
            "tag": tag,
            "status": status,
            "latency_s": round(latency, 3) if latency is not None else None,
            "attempts": attempts,
            "error": error,
            "response": body,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if self._is_final(rec):
                self._cache[key] = rec
        return rec

    # ---------- the two routes ----------
    def context(self, query: str, tag: str = "") -> Dict[str, Any]:
        return self.call("/v1/context", {"query": query}, tag=tag)

    def chat(self, question: str, tag: str = "") -> Dict[str, Any]:
        return self.call(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": question}]},
            tag=tag,
        )

    def lookup(self, route: str, payload: dict, tag: str = "") -> Optional[Dict[str, Any]]:
        """Cached record only, no network call."""
        return self._cache.get(self._make_key(route, payload, "valid", None, tag))


# ---------- mapping raw JSON -> Ragas fields ----------
def extract_answer(rec: Optional[Dict[str, Any]]) -> Optional[str]:
    try:
        return rec["response"]["choices"][0]["message"]["content"]
    except (TypeError, KeyError, IndexError):
        return None


def _item_text(item: Any) -> Optional[str]:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for k in TEXT_KEYS:
            if k in item:
                return _item_text(item[k])  # handles {"content": {"text": "..."}}
    return None


def extract_contexts(rec: Optional[Dict[str, Any]]) -> Optional[List[str]]:
    """Best-effort extraction of chunk texts from a /v1/context response.

    The exact response schema was not documented, so this tries common shapes.
    Run `python evals.py probe "..."` and adapt here if it returns None.
    """
    if not rec or not isinstance(rec.get("response"), (dict, list)):
        return None
    raw = rec["response"]
    items = raw if isinstance(raw, list) else next(
        (raw[k] for k in CONTEXT_LIST_KEYS if isinstance(raw.get(k), list)), None
    )
    if items is None:
        return None
    texts = [t for t in (_item_text(i) for i in items) if t]
    return texts
