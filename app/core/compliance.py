"""Compliance checks: robots.txt verification and access-gate detection."""

import asyncio
import time
from dataclasses import dataclass
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from app.schemas import ScrapeStatus


@dataclass
class _RobotsEntry:
    parser: RobotFileParser
    fetched_at: float


class RobotsComplianceChecker:
    """Fetches, caches, and evaluates robots.txt rules per origin."""

    def __init__(
        self,
        user_agent: str,
        respect_robots: bool = True,
        ttl_seconds: int = 3600,
    ) -> None:
        self.user_agent = user_agent
        self.respect_robots = respect_robots
        self.ttl_seconds = ttl_seconds
        self._cache: dict[str, _RobotsEntry] = {}
        self._lock = asyncio.Lock()

    async def is_allowed(
        self, url: str, client: httpx.AsyncClient | None = None
    ) -> tuple[bool, str]:
        """Return (allowed, reason) according to the origin's robots.txt."""
        if not self.respect_robots:
            return True, "robots.txt checking disabled by configuration"

        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return False, "Invalid URL"

        origin = f"{parsed.scheme}://{parsed.netloc}"
        entry = await self._get_or_fetch(origin, client)
        if entry is None:
            return True, "No robots.txt available; proceeding cautiously"

        allowed = entry.parser.can_fetch(self.user_agent, url)
        if allowed:
            return True, "Allowed by robots.txt"
        return False, f"Disallowed by {origin}/robots.txt"

    async def _get_or_fetch(
        self, origin: str, client: httpx.AsyncClient | None
    ) -> _RobotsEntry | None:
        now = time.time()
        async with self._lock:
            cached = self._cache.get(origin)
            if cached and (now - cached.fetched_at) < self.ttl_seconds:
                return cached

        robots_url = f"{origin}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)

        try:
            if client is not None:
                resp = await client.get(robots_url, timeout=6.0)
            else:
                async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as tmp:
                    resp = await tmp.get(robots_url)

            if resp.status_code == 200 and resp.text:
                parser.parse(resp.text.splitlines())
            elif resp.status_code in (401, 403):
                parser.disallow_all = True
            else:
                parser.allow_all = True
        except Exception:
            return None

        entry = _RobotsEntry(parser=parser, fetched_at=now)
        async with self._lock:
            self._cache[origin] = entry
        return entry


_CAPTCHA_MARKERS = (
    "verify you are human",
    "cf-challenge",
    "g-recaptcha",
    "hcaptcha",
    "turnstile",
    "are you a robot",
    "security check to access",
    "unusual traffic from your computer",
)

_AUTH_MARKERS = (
    "/accounts/login",
    "/login?",
    "authwall",
    "sign in to continue",
    "log in to see photos and videos",
    "join linkedin",
    "you must log in to continue",
)

_GEO_BLOCK_MARKERS = (
    "not available in your country",
    "unavailable in your region",
    "access denied from your location",
    "this content isn't available in your country",
)


def detect_access_gate(
    status_code: int, html_text: str = "", final_url: str = ""
) -> tuple[ScrapeStatus, str]:
    """Classify HTTP responses into clean status codes without bypassing protections."""
    lowered_html = (html_text or "")[:12000].lower()
    lowered_url = (final_url or "").lower()

    if status_code == 404:
        return ScrapeStatus.NOT_FOUND, "Target URL returned HTTP 404 Not Found"
    if status_code == 429:
        return ScrapeStatus.RATE_LIMITED, "Target returned HTTP 429 Too Many Requests"
    if status_code == 451:
        return ScrapeStatus.BLOCKED, "Unavailable for legal/regional reasons (HTTP 451)"

    for marker in _CAPTCHA_MARKERS:
        if marker in lowered_html:
            return (
                ScrapeStatus.CAPTCHA_REQUIRED,
                "Human verification / CAPTCHA gate detected; pausing automated fetch.",
            )

    if any(marker in lowered_url for marker in ("/accounts/login", "/authwall", "/checkpoint/")):
        return (
            ScrapeStatus.AUTH_REQUIRED,
            f"Redirected to login gate ({final_url}); user authentication required.",
        )

    if status_code in (401, 403):
        if any(m in lowered_html for m in _AUTH_MARKERS):
            return (
                ScrapeStatus.AUTH_REQUIRED,
                f"Login wall detected (HTTP {status_code}); user authorization required.",
            )
        return (
            ScrapeStatus.BLOCKED,
            f"Access restricted by target server (HTTP {status_code}).",
        )

    for marker in _GEO_BLOCK_MARKERS:
        if marker in lowered_html:
            return (
                ScrapeStatus.BLOCKED,
                "Content appears geo-restricted for the current request region.",
            )

    if any(m in lowered_html for m in _AUTH_MARKERS) and len(lowered_html) < 25000:
        # Small interstitial login gate without meaningful profile content
        if "og:title" not in lowered_html and "og:description" not in lowered_html:
            return (
                ScrapeStatus.AUTH_REQUIRED,
                "Login wall detected on target page; falling back to search/public metadata.",
            )

    if status_code >= 400:
        return ScrapeStatus.ERROR, f"Unexpected HTTP status {status_code}"

    return ScrapeStatus.OK, ""
