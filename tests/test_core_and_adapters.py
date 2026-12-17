"""Tests for SQLite TTL cache, rate limiter, compliance gates, and tiered router."""

import asyncio
from pathlib import Path

from app.adapters.extractor import StructuredExtractor
from app.adapters.headless_browser import HeadlessBrowserAdapter
from app.adapters.managed_social import ManagedSocialAdapter
from app.adapters.official_api import OfficialAPIAdapter
from app.adapters.router import TieredRetrievalRouter
from app.adapters.static_http import StaticHTTPAdapter
from app.config import Settings
from app.core.cache import SQLiteTTLCache
from app.core.compliance import RobotsComplianceChecker, detect_access_gate
from app.core.rate_limiter import DomainRateLimiter
from app.schemas import (
    CandidateProfile,
    Platform,
    RetrievalTier,
    ScrapeStatus,
    UnifiedProfileResult,
)


def test_sqlite_ttl_cache_store_and_expiry(tmp_path: Path):
    async def _run():
        cache = SQLiteTTLCache(tmp_path / "cache.sqlite3", default_ttl_seconds=60)
        await cache.set("profile", "https://example.com", {"name": "Example"})
        hit = await cache.get("profile", "https://example.com")
        assert hit == {"name": "Example"}

        await cache.set("profile", "https://expired.com", {"x": 1}, ttl_seconds=1)
        await asyncio.sleep(1.1)
        assert await cache.get("profile", "https://expired.com") is None

    asyncio.run(_run())


def test_rate_limiter_backoff_respects_retry_after():
    limiter = DomainRateLimiter(rate_per_sec=10.0, burst=2)
    assert limiter.compute_backoff("12") == 12.0
    assert limiter.compute_backoff("999") == 60.0
    fallback = limiter.compute_backoff(None, attempt=1)
    assert 2.0 <= fallback <= 3.0


def test_access_gate_detection():
    st, _ = detect_access_gate(404, "Not found", "https://example.com/404")
    assert st == ScrapeStatus.NOT_FOUND

    st, _ = detect_access_gate(429, "Slow down", "https://example.com")
    assert st == ScrapeStatus.RATE_LIMITED

    st, _ = detect_access_gate(
        200,
        "<html><body>Please verify you are human (cf-challenge)</body></html>",
        "https://example.com",
    )
    assert st == ScrapeStatus.CAPTCHA_REQUIRED

    st, _ = detect_access_gate(
        200,
        "<html><body>Sign in</body></html>",
        "https://www.instagram.com/accounts/login/",
    )
    assert st == ScrapeStatus.AUTH_REQUIRED


def test_tiered_router_uses_cache_and_snippet_fallback(tmp_path: Path):
    class FakeStaticAdapter(StaticHTTPAdapter):
        async def fetch(self, url, platform, handle="", candidate=None):
            if platform == Platform.INSTAGRAM:
                return UnifiedProfileResult(
                    platform=Platform.INSTAGRAM,
                    handle=handle,
                    url=url,
                    tier_used=RetrievalTier.STATIC_HTTP,
                    status=ScrapeStatus.AUTH_REQUIRED,
                    status_detail="Login wall detected.",
                )
            return UnifiedProfileResult(
                platform=Platform.WEBSITE,
                handle=handle,
                url=url,
                display_name="Example Site",
                bio="Public summary",
                markdown_summary="# Example\nContact: team@example.com",
                tier_used=RetrievalTier.STATIC_HTTP,
                status=ScrapeStatus.OK,
            )

    async def _run():
        settings = Settings(cache_db_path=str(tmp_path / "router.sqlite3"), respect_robots_txt=False)
        cache = SQLiteTTLCache(tmp_path / "router.sqlite3")
        rl = DomainRateLimiter()
        comp = RobotsComplianceChecker(settings.user_agent, respect_robots=False)
        router = TieredRetrievalRouter(
            cache=cache,
            official_api=OfficialAPIAdapter(settings, rl),
            managed_social=ManagedSocialAdapter(settings, rl),
            headless_browser=HeadlessBrowserAdapter(settings, rl, comp),
            static_http=FakeStaticAdapter(settings, rl, comp),
            extractor=StructuredExtractor(),
        )

        # Website succeeds and gets cached
        res1 = await router.retrieve("https://example.com", ["contact", "bio"])
        assert res1.status == ScrapeStatus.OK
        assert res1.cached is False
        assert "team@example.com" in res1.extracted_fields.get("emails", [])

        res2 = await router.retrieve("https://example.com", ["contact", "bio"])
        assert res2.cached is True
        assert res2.tier_used == RetrievalTier.CACHE

        # Gated social profile falls back cleanly to search snippet metadata
        cand = CandidateProfile(
            candidate_id="ig1",
            platform=Platform.INSTAGRAM,
            handle="acme",
            url="https://www.instagram.com/acme",
            display_name="Acme Co",
            bio="Official Acme Instagram",
            followers=5000,
        )
        ig_res = await router.retrieve(cand.url, ["bio", "followers"], candidate=cand)
        assert ig_res.status == ScrapeStatus.AUTH_REQUIRED
        assert ig_res.tier_used == RetrievalTier.SEARCH_SNIPPET
        assert ig_res.display_name == "Acme Co"
        assert ig_res.followers == 5000

    asyncio.run(_run())
