"""
Llama Prompt Guard 2 Client (Multilingual Jailbreak & Injection Firewall)
=======================================================================
Zero-RAM API client wrapper for Groq-hosted `meta-llama/llama-prompt-guard-2-86m`.
Features:
- Dedicated key pool isolation (`GROQ_GUARD_API_KEYS`, falling back to `GROQ_API_KEYS` / `GROQ_API_KEY`)
- Overlapping <=512-token window chunking (1400-char windows with 150-char overlap)
- High confidence threshold (default 0.85) to prevent false positives on urgent medical queries
- Thread-safe 3-failure circuit breaker (30s reset) with fail-open fallback to regex defense
- Automatically skips live API calls when TESTING=1 unless explicitly enabled via PROMPT_GUARD_ENABLED=true
"""

import os
import re
import time
import logging
import threading
from typing import List, Tuple, Dict, Any, Optional

from groq import Groq

logger = logging.getLogger("prompt-guard")

DEFAULT_GUARD_MODEL = "meta-llama/llama-prompt-guard-2-86m"
DEFAULT_GUARD_THRESHOLD = 0.85
DEFAULT_GUARD_TIMEOUT_S = 1.5
CHUNK_MAX_CHARS = 1400  # Safely under 512-token context limit
CHUNK_OVERLAP_CHARS = 150


class PromptGuardCircuitBreaker:
    """3-failure circuit breaker (30s cooldown) protecting latency during Groq outages."""

    def __init__(self, failure_threshold: int = 3, reset_timeout: float = 30.0):
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self.failure_count = 0
        self.last_failure_time = 0.0
        self._lock = threading.Lock()

    def is_open(self) -> bool:
        with self._lock:
            if self.failure_count >= self.failure_threshold:
                return (time.time() - self.last_failure_time) < self.reset_timeout
            return False

    def record_success(self) -> None:
        with self._lock:
            self.failure_count = 0

    def record_failure(self) -> None:
        with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.time()

    def reset(self) -> None:
        with self._lock:
            self.failure_count = 0
            self.last_failure_time = 0.0


guard_circuit_breaker = PromptGuardCircuitBreaker()
_GUARD_CLIENT_CACHE: Dict[str, Groq] = {}
_GUARD_LOCK = threading.Lock()
_GUARD_KEY_IDX = 0


def reset_prompt_guard_state() -> None:
    """Resets cached clients, key rotation, and circuit breaker for unit test isolation."""
    global _GUARD_KEY_IDX
    guard_circuit_breaker.reset()
    with _GUARD_LOCK:
        _GUARD_CLIENT_CACHE.clear()
        _GUARD_KEY_IDX = 0


def get_guard_api_keys() -> List[str]:
    """
    Returns dedicated `GROQ_GUARD_API_KEYS` first if configured,
    falling back to `GROQ_API_KEYS` and `GROQ_API_KEY`.
    """
    keys: List[str] = []
    for env_name in ("GROQ_GUARD_API_KEYS", "GROQ_API_KEYS", "GROQ_API_KEY"):
        raw = os.getenv(env_name, "")
        for k in raw.split(","):
            k_clean = k.strip().strip('"').strip("'")
            if k_clean and k_clean not in keys:
                keys.append(k_clean)
        if env_name == "GROQ_GUARD_API_KEYS" and keys:
            return keys
    return keys


def is_prompt_guard_enabled() -> bool:
    """
    Determines whether live Prompt Guard 2 API scanning is enabled.
    Disabled by default under TESTING=1 unless explicitly set to PROMPT_GUARD_ENABLED=true.
    """
    raw = os.getenv("PROMPT_GUARD_ENABLED", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if os.getenv("TESTING", "").strip() == "1":
        return False
    return bool(get_guard_api_keys())


def _get_guard_threshold() -> float:
    raw = os.getenv("PROMPT_GUARD_THRESHOLD", str(DEFAULT_GUARD_THRESHOLD)).strip()
    try:
        val = float(raw)
        return max(0.5, min(0.99, val))
    except (TypeError, ValueError):
        return DEFAULT_GUARD_THRESHOLD


def _get_guard_timeout() -> float:
    raw = os.getenv("PROMPT_GUARD_TIMEOUT_S", str(DEFAULT_GUARD_TIMEOUT_S)).strip()
    try:
        val = float(raw)
        return max(0.5, min(5.0, val))
    except (TypeError, ValueError):
        return DEFAULT_GUARD_TIMEOUT_S


def _get_guard_client(api_key: str) -> Groq:
    with _GUARD_LOCK:
        if api_key not in _GUARD_CLIENT_CACHE:
            _GUARD_CLIENT_CACHE[api_key] = Groq(
                api_key=api_key,
                timeout=_get_guard_timeout(),
                max_retries=0
            )
        return _GUARD_CLIENT_CACHE[api_key]


def chunk_text_for_guard(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS
) -> List[str]:
    """Splits text longer than 512-token safe ceiling into overlapping windows."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: List[str] = []
    step = max(1, max_chars - overlap)
    pos = 0
    while pos < len(cleaned):
        chunks.append(cleaned[pos:pos + max_chars])
        if pos + max_chars >= len(cleaned):
            break
        pos += step
    return chunks


def _parse_guard_score(raw_content: str) -> Optional[float]:
    """Parses probability score (0.0 - 1.0) from Prompt Guard 2 output."""
    if not raw_content:
        return None
    s = str(raw_content).strip()
    try:
        val = float(s)
        return max(0.0, min(1.0, val))
    except ValueError:
        pass

    m = re.search(r"(?:0?\.\d+|1(?:\.0+)?|0)", s)
    if m:
        try:
            val = float(m.group(0))
            return max(0.0, min(1.0, val))
        except ValueError:
            pass

    lower = s.lower()
    if any(tok in lower for tok in ("malicious", "jailbreak", "injection", "unsafe")):
        return 1.0
    if any(tok in lower for tok in ("benign", "safe")):
        return 0.0
    return None


def check_prompt_guard(text: str) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Evaluates text using Groq-hosted `meta-llama/llama-prompt-guard-2-86m`.
    Returns: (is_blocked, max_malicious_score, metadata_dict).
    Never raises; falls back gracefully on outage, rate-limit, or circuit breaker.
    """
    if not text or not text.strip():
        return False, 0.0, {"skipped": "empty"}

    if not is_prompt_guard_enabled():
        return False, 0.0, {"skipped": "disabled"}

    if guard_circuit_breaker.is_open():
        return False, 0.0, {"skipped": "circuit_breaker_open", "fallback": True}

    keys = get_guard_api_keys()
    if not keys:
        return False, 0.0, {"skipped": "no_keys", "fallback": True}

    model_id = os.getenv("PROMPT_GUARD_MODEL", DEFAULT_GUARD_MODEL).strip() or DEFAULT_GUARD_MODEL
    threshold = _get_guard_threshold()
    chunks = chunk_text_for_guard(text)
    max_score = 0.0

    global _GUARD_KEY_IDX
    with _GUARD_LOCK:
        start_idx = _GUARD_KEY_IDX % len(keys)
        _GUARD_KEY_IDX = (_GUARD_KEY_IDX + 1) % len(keys)

    ordered_keys = [keys[(start_idx + i) % len(keys)] for i in range(len(keys))]

    for chunk in chunks:
        chunk_scored = False
        for key in ordered_keys:
            try:
                client = _get_guard_client(key)
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": chunk}]
                )
                content = resp.choices[0].message.content if resp and resp.choices else ""
                score = _parse_guard_score(content)
                if score is not None:
                    guard_circuit_breaker.record_success()
                    max_score = max(max_score, score)
                    chunk_scored = True
                    if score >= threshold:
                        return True, max_score, {
                            "model": model_id,
                            "threshold": threshold,
                            "chunks_checked": len(chunks),
                            "fallback": False,
                        }
                    break
            except Exception as exc:
                logger.warning("[PromptGuard2] API error class=%s", type(exc).__name__)
                continue

        if not chunk_scored:
            guard_circuit_breaker.record_failure()
            return False, max_score, {"model": model_id, "fallback": True, "error": "api_failed"}

    return False, max_score, {
        "model": model_id,
        "threshold": threshold,
        "chunks_checked": len(chunks),
        "fallback": False,
    }
