"""HTTP utilities: throttling, retries, user-agent.

Uses stdlib (`urllib.request`) so there's no required external dep.
If `requests` is installed it can be used for slightly better ergonomics,
but stdlib is sufficient.
"""

from __future__ import annotations
import json
import os
import time
import threading
import logging
from typing import Optional, Dict, Any
import urllib.request
import urllib.parse
import urllib.error


logger = logging.getLogger(__name__)


# --------------------------------------------------------------------
# User-Agent
# --------------------------------------------------------------------
_TOOL = os.environ.get("BIORXIV_FINDER_TOOL", "biorxiv-finder/1.0")
_EMAIL = os.environ.get("BIORXIV_FINDER_EMAIL", "")
_UA = f"{_TOOL} (+https://example.org; {_EMAIL})" if _EMAIL else f"{_TOOL}"


# --------------------------------------------------------------------
# Token-bucket-like throttle (single process, thread-safe)
# --------------------------------------------------------------------
class GlobalThrottle:
    """Global throttle across all HTTP calls in this process."""

    def __init__(self, requests_per_second: float = 5.0):
        self._min_interval = 1.0 / requests_per_second
        self._last = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.time()
            delta = now - self._last
            if delta < self._min_interval:
                time.sleep(self._min_interval - delta)
            self._last = time.time()

    def update_rate(self, requests_per_second: float) -> None:
        with self._lock:
            self._min_interval = 1.0 / requests_per_second


_THROTTLE = GlobalThrottle(5.0)


def configure_rate(requests_per_second: float) -> None:
    """Reconfigure global rate (calls per second across the whole process)."""
    _THROTTLE.update_rate(requests_per_second)


# --------------------------------------------------------------------
# HTTP GET with retries + JSON parsing
# --------------------------------------------------------------------
class HttpError(Exception):
    """Raised when an HTTP request finally fails after retries."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(message)
        self.status = status


def http_get_json(
    url: str,
    timeout: int = 30,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    accept_404: bool = True,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch URL and parse as JSON.

    Returns:
        Parsed JSON dict (or list, wrapped in dict by caller if needed),
        or None on 404 if accept_404 (treat 404 as 'not found' rather than error).

    Raises:
        HttpError: on permanent failure (after retries).
    """
    headers = {
        "User-Agent": _UA,
        "Accept": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    attempt = 0
    last_exc: Optional[Exception] = None

    while attempt <= max_retries:
        _THROTTLE.wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if not raw:
                    return None
                ctype = resp.headers.get("Content-Type", "")
                text = raw.decode("utf-8", errors="replace")
                # Some APIs return text/plain with JSON body; try anyway.
                try:
                    return json.loads(text)
                except json.JSONDecodeError as e:
                    logger.warning(
                        "JSON parse failed (ctype=%s) for %s: %s",
                        ctype, url, e,
                    )
                    return None

        except urllib.error.HTTPError as e:
            status = e.code
            if status == 404 and accept_404:
                return None
            # 429 / 5xx → retry
            if status == 429 or 500 <= status < 600:
                last_exc = e
                sleep = backoff_base ** attempt
                logger.warning(
                    "HTTP %d on %s (attempt %d), sleeping %.1fs",
                    status, url, attempt + 1, sleep,
                )
                time.sleep(sleep)
                attempt += 1
                continue
            # other 4xx → don't retry
            raise HttpError(f"HTTP {status} on {url}: {e.reason}", status=status)

        except urllib.error.URLError as e:
            last_exc = e
            sleep = backoff_base ** attempt
            logger.warning(
                "URL error on %s (attempt %d): %s; sleeping %.1fs",
                url, attempt + 1, e, sleep,
            )
            time.sleep(sleep)
            attempt += 1
            continue

        except Exception as e:
            last_exc = e
            logger.warning("Unexpected error on %s: %s", url, e)
            attempt += 1
            time.sleep(backoff_base ** attempt)
            continue

    final_status = getattr(last_exc, "code", None) if last_exc else None
    raise HttpError(
        f"Giving up on {url} after {max_retries+1} attempts: {last_exc}",
        status=final_status,
    )


def http_get_text(
    url: str,
    timeout: int = 30,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    accept_404: bool = True,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Fetch URL and return the response body as a string.

    Useful for XML or HTML responses (e.g. EuropePMC's fullTextXML endpoint).
    Shares the same retry / throttle logic as http_get_json.

    Returns:
        Decoded body string, or None on 404 if accept_404=True.

    Raises:
        HttpError: on permanent failure (after retries).
    """
    headers = {
        "User-Agent": _UA,
        "Accept": "application/xml, text/xml, text/html, text/plain, */*",
    }
    if extra_headers:
        headers.update(extra_headers)

    attempt = 0
    last_exc: Optional[Exception] = None

    while attempt <= max_retries:
        _THROTTLE.wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if not raw:
                    return ""
                return raw.decode("utf-8", errors="replace")

        except urllib.error.HTTPError as e:
            status = e.code
            if status == 404 and accept_404:
                return None
            if status == 429 or 500 <= status < 600:
                last_exc = e
                sleep = backoff_base ** attempt
                logger.warning(
                    "HTTP %d on %s (attempt %d), sleeping %.1fs",
                    status, url, attempt + 1, sleep,
                )
                time.sleep(sleep)
                attempt += 1
                continue
            raise HttpError(f"HTTP {status} on {url}: {e.reason}", status=status)

        except urllib.error.URLError as e:
            last_exc = e
            sleep = backoff_base ** attempt
            logger.warning(
                "URL error on %s (attempt %d): %s; sleeping %.1fs",
                url, attempt + 1, e, sleep,
            )
            time.sleep(sleep)
            attempt += 1
            continue

        except Exception as e:
            last_exc = e
            logger.warning("Unexpected error on %s: %s", url, e)
            attempt += 1
            time.sleep(backoff_base ** attempt)
            continue

    final_status = getattr(last_exc, "code", None) if last_exc else None
    raise HttpError(
        f"Giving up on {url} after {max_retries+1} attempts: {last_exc}",
        status=final_status,
    )
