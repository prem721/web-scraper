"""Tier 3: Optional Playwright headless browser adapter for JS-rendered pages."""

from app.adapters.base import BaseAdapter
from app.config import Settings
from app.core.compliance import RobotsComplianceChecker, detect_access_gate
from app.core.rate_limiter import DomainRateLimiter
from app.discovery.html_utils import parse_follower_count, parse_html_metadata
from app.schemas import (
    CandidateProfile,
    Platform,
    RetrievalTier,
    ScrapeStatus,
    UnifiedProfileResult,
)


class HeadlessBrowserAdapter(BaseAdapter):
    """Renders SPA/JS-heavy public pages via Playwright when enabled and installed."""

    def __init__(
        self,
        settings: Settings,
        rate_limiter: DomainRateLimiter,
        compliance: RobotsComplianceChecker,
    ) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter
        self.compliance = compliance

    async def fetch(
        self,
        url: str,
        platform: Platform,
        handle: str = "",
        candidate: CandidateProfile | None = None,
    ) -> UnifiedProfileResult | None:
        if not self.settings.enable_playwright:
            return None

        try:
            from playwright.async_api import async_playwright  # type: ignore
        except ImportError:
            return None

        allowed, reason = await self.compliance.is_allowed(url)
        if not allowed:
            return UnifiedProfileResult(
                platform=platform,
                handle=handle,
                url=url,
                tier_used=RetrievalTier.HEADLESS_BROWSER,
                status=ScrapeStatus.BLOCKED,
                status_detail=reason,
            )

        await self.rate_limiter.acquire(url)
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.settings.headless_browser)
                context = await browser.new_context(
                    user_agent=self.settings.user_agent,
                    locale=self.settings.accept_language.split(",")[0],
                )
                page = await context.new_page()
                response = await page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=int(self.settings.request_timeout_seconds * 1000),
                )
                try:
                    await page.wait_for_load_state("networkidle", timeout=5000)
                except Exception:
                    pass

                html_text = await page.content()
                final_url = page.url
                status_code = response.status if response else 200
                await browser.close()
        except Exception as exc:
            return UnifiedProfileResult(
                platform=platform,
                handle=handle,
                url=url,
                tier_used=RetrievalTier.HEADLESS_BROWSER,
                status=ScrapeStatus.ERROR,
                status_detail=f"Headless browser error: {exc}",
            )

        gate_status, gate_detail = detect_access_gate(status_code, html_text, final_url)
        if gate_status != ScrapeStatus.OK:
            return UnifiedProfileResult(
                platform=platform,
                handle=handle,
                url=final_url or url,
                display_name=candidate.display_name if candidate else "",
                bio=candidate.bio if candidate else "",
                tier_used=RetrievalTier.HEADLESS_BROWSER,
                status=gate_status,
                status_detail=gate_detail,
            )

        meta = parse_html_metadata(html_text, final_url or url)
        return UnifiedProfileResult(
            platform=platform,
            handle=handle,
            url=meta.canonical_url or final_url or url,
            display_name=meta.og_title or meta.title or (candidate.display_name if candidate else ""),
            bio=meta.og_description or meta.description or (candidate.bio if candidate else ""),
            followers=parse_follower_count(f"{meta.og_description} {meta.description}"),
            avatar_url=meta.og_image,
            external_url=meta.rel_me_links[0] if meta.rel_me_links else "",
            markdown_summary=meta.clean_markdown[:8000],
            tier_used=RetrievalTier.HEADLESS_BROWSER,
            status=ScrapeStatus.OK,
        )
