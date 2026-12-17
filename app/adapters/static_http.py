"""Tier 4: Lightweight HTTP + HTML cleaning + structured head/Markdown extractor."""

import httpx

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


class StaticHTTPAdapter(BaseAdapter):
    """Fetches public HTML pages with rate limiting, Retry-After backoff, and robots checks."""

    def __init__(
        self,
        settings: Settings,
        rate_limiter: DomainRateLimiter,
        compliance: RobotsComplianceChecker,
        max_retries: int = 2,
    ) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter
        self.compliance = compliance
        self.max_retries = max_retries

    async def fetch(
        self,
        url: str,
        platform: Platform,
        handle: str = "",
        candidate: CandidateProfile | None = None,
    ) -> UnifiedProfileResult:
        async with httpx.AsyncClient(
            timeout=self.settings.request_timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": self.settings.user_agent,
                "Accept-Language": self.settings.accept_language,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
        ) as client:
            allowed, robots_reason = await self.compliance.is_allowed(url, client)
            if not allowed:
                return UnifiedProfileResult(
                    platform=platform,
                    handle=handle,
                    url=url,
                    display_name=candidate.display_name if candidate else "",
                    bio=candidate.bio if candidate else "",
                    tier_used=RetrievalTier.STATIC_HTTP,
                    status=ScrapeStatus.BLOCKED,
                    status_detail=robots_reason,
                )

            last_status = ScrapeStatus.ERROR
            last_detail = ""
            for attempt in range(self.max_retries + 1):
                await self.rate_limiter.acquire(url)
                try:
                    resp = await client.get(url)
                except httpx.TimeoutException:
                    last_status = ScrapeStatus.ERROR
                    last_detail = "Request timed out"
                    continue
                except Exception as exc:
                    last_status = ScrapeStatus.ERROR
                    last_detail = f"Network error: {exc}"
                    continue

                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    await self.rate_limiter.record_rate_limit(url, retry_after, attempt)
                    last_status = ScrapeStatus.RATE_LIMITED
                    last_detail = "Target returned HTTP 429 Too Many Requests"
                    continue

                gate_status, gate_detail = detect_access_gate(
                    resp.status_code, resp.text, str(resp.url)
                )
                if gate_status != ScrapeStatus.OK:
                    return UnifiedProfileResult(
                        platform=platform,
                        handle=handle,
                        url=str(resp.url) or url,
                        display_name=candidate.display_name if candidate else "",
                        bio=candidate.bio if candidate else "",
                        external_url=candidate.external_url if candidate else "",
                        followers=candidate.followers if candidate else None,
                        verified=candidate.verified if candidate else False,
                        tier_used=RetrievalTier.STATIC_HTTP,
                        status=gate_status,
                        status_detail=gate_detail,
                    )

                return self._build_result(
                    url=str(resp.url) or url,
                    html_text=resp.text,
                    platform=platform,
                    handle=handle,
                    candidate=candidate,
                )

            return UnifiedProfileResult(
                platform=platform,
                handle=handle,
                url=url,
                display_name=candidate.display_name if candidate else "",
                bio=candidate.bio if candidate else "",
                tier_used=RetrievalTier.STATIC_HTTP,
                status=last_status,
                status_detail=last_detail,
            )

    @staticmethod
    def _build_result(
        url: str,
        html_text: str,
        platform: Platform,
        handle: str,
        candidate: CandidateProfile | None,
    ) -> UnifiedProfileResult:
        meta = parse_html_metadata(html_text, url)
        display_name = meta.og_title or meta.title or (candidate.display_name if candidate else "")
        bio = meta.og_description or meta.description or (candidate.bio if candidate else "")
        followers = parse_follower_count(f"{meta.og_description} {meta.description}")
        if followers is None and candidate:
            followers = candidate.followers

        external_url = ""
        if meta.rel_me_links:
            external_url = meta.rel_me_links[0]
        elif candidate and candidate.external_url:
            external_url = candidate.external_url

        extracted: dict = {}
        if meta.social_links:
            extracted["discovered_social_links"] = {
                p.value: urls for p, urls in meta.social_links.items()
            }
        if meta.link_hub_urls:
            extracted["link_hub_urls"] = meta.link_hub_urls
        if meta.json_ld:
            extracted["json_ld_types"] = [
                ld.get("@type") for ld in meta.json_ld if ld.get("@type")
            ]

        return UnifiedProfileResult(
            platform=platform,
            handle=handle,
            url=meta.canonical_url or url,
            display_name=display_name,
            bio=bio,
            followers=followers,
            verified=candidate.verified if candidate else False,
            external_url=external_url,
            avatar_url=meta.og_image or (candidate.avatar_url if candidate else ""),
            extracted_fields=extracted,
            markdown_summary=meta.clean_markdown[:8000],
            tier_used=RetrievalTier.STATIC_HTTP,
            status=ScrapeStatus.OK,
        )
