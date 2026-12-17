"""Tiered Retrieval Router with TTL cache and graceful access-gate fallbacks."""

from app.adapters.extractor import StructuredExtractor
from app.adapters.headless_browser import HeadlessBrowserAdapter
from app.adapters.managed_social import ManagedSocialAdapter
from app.adapters.official_api import OfficialAPIAdapter
from app.adapters.static_http import StaticHTTPAdapter
from app.core.cache import SQLiteTTLCache
from app.discovery.html_utils import is_social_platform
from app.discovery.url_normalizer import normalize_profile_url
from app.schemas import (
    CandidateProfile,
    Platform,
    RetrievalTier,
    ScrapeStatus,
    UnifiedProfileResult,
)


class TieredRetrievalRouter:
    """Routes each target URL/platform through Tier 1 -> 2 -> 3 -> 4 + Cache."""

    def __init__(
        self,
        cache: SQLiteTTLCache,
        official_api: OfficialAPIAdapter,
        managed_social: ManagedSocialAdapter,
        headless_browser: HeadlessBrowserAdapter,
        static_http: StaticHTTPAdapter,
        extractor: StructuredExtractor,
    ) -> None:
        self.cache = cache
        self.official_api = official_api
        self.managed_social = managed_social
        self.headless_browser = headless_browser
        self.static_http = static_http
        self.extractor = extractor

    async def retrieve(
        self,
        url: str,
        requested_fields: list[str],
        candidate: CandidateProfile | None = None,
        use_cache: bool = True,
    ) -> UnifiedProfileResult:
        """Fetch and normalize a profile/webpage through cache + tiered adapters."""
        norm = normalize_profile_url(url)
        platform = norm[0] if norm else (candidate.platform if candidate else Platform.WEBSITE)
        canonical_url = norm[1] if norm else url
        handle = norm[2] if norm else (candidate.handle if candidate else "")

        if use_cache:
            cached_payload = await self.cache.get("profile", canonical_url)
            if isinstance(cached_payload, dict):
                result = UnifiedProfileResult(**cached_payload)
                result.cached = True
                result.tier_used = RetrievalTier.CACHE
                return result

        result: UnifiedProfileResult | None = None

        if is_social_platform(platform):
            # Tier 1: Official API
            result = await self.official_api.fetch(canonical_url, platform, handle, candidate)
            if result and result.status == ScrapeStatus.OK:
                return await self._finalize(canonical_url, result, requested_fields, use_cache)

            # Tier 2: Managed Social Provider (e.g., Apify)
            managed_res = await self.managed_social.fetch(
                canonical_url, platform, handle, candidate
            )
            if managed_res and managed_res.status == ScrapeStatus.OK:
                return await self._finalize(canonical_url, managed_res, requested_fields, use_cache)

            # Tier 3: Headless Browser (if enabled)
            browser_res = await self.headless_browser.fetch(
                canonical_url, platform, handle, candidate
            )
            if browser_res and browser_res.status == ScrapeStatus.OK:
                return await self._finalize(canonical_url, browser_res, requested_fields, use_cache)

            # Tier 4: Lightweight public HTTP metadata
            http_res = await self.static_http.fetch(canonical_url, platform, handle, candidate)
            if http_res.status == ScrapeStatus.OK:
                return await self._finalize(canonical_url, http_res, requested_fields, use_cache)

            # Graceful Search Snippet Fallback when gated (auth_required / captcha_required / blocked)
            result = self._fallback_with_candidate(http_res, candidate)
            return await self._finalize(
                canonical_url, result, requested_fields, use_cache=False
            )

        # General Website / Link Hub: Tier 4 first (fast & cheap), fallback to Tier 3 if needed
        http_res = await self.static_http.fetch(canonical_url, platform, handle, candidate)
        if http_res.status == ScrapeStatus.OK and (
            len(http_res.markdown_summary) > 120 or http_res.bio
        ):
            return await self._finalize(canonical_url, http_res, requested_fields, use_cache)

        browser_res = await self.headless_browser.fetch(
            canonical_url, platform, handle, candidate
        )
        if browser_res is not None and browser_res.status == ScrapeStatus.OK:
            return await self._finalize(canonical_url, browser_res, requested_fields, use_cache)

        final_res = browser_res if browser_res is not None else http_res
        return await self._finalize(
            canonical_url,
            final_res,
            requested_fields,
            use_cache=(use_cache and final_res.status == ScrapeStatus.OK),
        )

    @staticmethod
    def _fallback_with_candidate(
        gated_result: UnifiedProfileResult, candidate: CandidateProfile | None
    ) -> UnifiedProfileResult:
        if not candidate:
            return gated_result
        gated_result.entity = gated_result.entity or candidate.entity
        gated_result.display_name = gated_result.display_name or candidate.display_name
        gated_result.job = gated_result.job or candidate.job
        gated_result.company = gated_result.company or candidate.company
        gated_result.location = gated_result.location or candidate.location
        gated_result.bio = gated_result.bio or candidate.bio or candidate.snippet
        gated_result.external_url = gated_result.external_url or candidate.external_url
        if gated_result.followers is None:
            gated_result.followers = candidate.followers
        gated_result.verified = gated_result.verified or candidate.verified
        if gated_result.status in (
            ScrapeStatus.AUTH_REQUIRED,
            ScrapeStatus.CAPTCHA_REQUIRED,
            ScrapeStatus.BLOCKED,
        ):
            gated_result.status_detail = (
                f"{gated_result.status_detail} Returned indexed public metadata instead."
            ).strip()
            if gated_result.bio or gated_result.display_name:
                gated_result.tier_used = RetrievalTier.SEARCH_SNIPPET
        return gated_result

    async def _finalize(
        self,
        cache_key_url: str,
        result: UnifiedProfileResult,
        requested_fields: list[str],
        use_cache: bool,
    ) -> UnifiedProfileResult:
        await self.extractor.extract(result, requested_fields)
        if use_cache and result.status == ScrapeStatus.OK:
            await self.cache.set("profile", cache_key_url, result.model_dump())
        return result
