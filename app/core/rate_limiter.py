"""Per-domain token bucket rate limiter and Retry-After backoff helpers."""

import asyncio
import random
import time
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass
class _Bucket:
    tokens: float
    last_refill: float
    cooldown_until: float = 0.0


class DomainRateLimiter:
    """Enforces per-domain request pacing and honors HTTP Retry-After headers."""

    def __init__(self, rate_per_sec: float = 1.0, burst: int = 2) -> None:
        self.rate_per_sec = max(0.1, rate_per_sec)
        self.burst = max(1, burst)
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def extract_domain(url_or_domain: str) -> str:
        """Extract normalized hostname from a URL or domain string."""
        if "://" not in url_or_domain:
            return url_or_domain.lower().split("/")[0].removeprefix("www.")
        host = urlparse(url_or_domain).netloc.lower()
        return host.removeprefix("www.") or "default"

    async def acquire(self, url_or_domain: str) -> None:
        """Wait until one token is available for the target domain."""
        domain = self.extract_domain(url_or_domain)
        while True:
            wait_seconds = 0.0
            async with self._lock:
                now = time.monotonic()
                bucket = self._buckets.get(domain)
                if bucket is None:
                    bucket = _Bucket(tokens=float(self.burst), last_refill=now)
                    self._buckets[domain] = bucket

                if bucket.cooldown_until > now:
                    wait_seconds = bucket.cooldown_until - now
                else:
                    elapsed = max(0.0, now - bucket.last_refill)
                    bucket.tokens = min(
                        float(self.burst),
                        bucket.tokens + elapsed * self.rate_per_sec,
                    )
                    bucket.last_refill = now
                    if bucket.tokens >= 1.0:
                        bucket.tokens -= 1.0
                        return
                    wait_seconds = (1.0 - bucket.tokens) / self.rate_per_sec

            await asyncio.sleep(min(wait_seconds, 10.0))

    async def record_rate_limit(
        self, url_or_domain: str, retry_after_header: str | None = None, attempt: int = 0
    ) -> float:
        """Apply server Retry-After or exponential backoff with jitter for a domain."""
        domain = self.extract_domain(url_or_domain)
        delay = self.compute_backoff(retry_after_header, attempt)
        async with self._lock:
            now = time.monotonic()
            bucket = self._buckets.get(domain)
            if bucket is None:
                bucket = _Bucket(tokens=0.0, last_refill=now)
                self._buckets[domain] = bucket
            bucket.tokens = 0.0
            bucket.cooldown_until = max(bucket.cooldown_until, now + delay)
        return delay

    @staticmethod
    def compute_backoff(retry_after_header: str | None, attempt: int = 0) -> float:
        """Parse numeric Retry-After or fall back to capped exponential backoff + jitter."""
        if retry_after_header:
            try:
                parsed = float(retry_after_header.strip())
                if parsed > 0:
                    return min(parsed, 60.0)
            except ValueError:
                pass
        base = min(30.0, (2.0 ** attempt) * 1.0)
        jitter = random.uniform(0.1, 0.75)
        return base + jitter
