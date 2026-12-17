"""Main orchestrator tying together the 5-stage search pipeline and tiered retrieval."""

import asyncio
import uuid

from app.adapters.extractor import StructuredExtractor
from app.adapters.headless_browser import HeadlessBrowserAdapter
from app.adapters.managed_social import ManagedSocialAdapter
from app.adapters.official_api import OfficialAPIAdapter
from app.adapters.router import TieredRetrievalRouter
from app.adapters.static_http import StaticHTTPAdapter
from app.config import Settings, get_settings
from app.core.cache import SQLiteTTLCache
from app.core.compliance import RobotsComplianceChecker
from app.core.llm_client import LLMClient
from app.core.rate_limiter import DomainRateLimiter
from app.discovery.enricher import CandidateEnricher
from app.discovery.query_expander import QueryExpander
from app.discovery.ranker import HybridCandidateRanker
from app.discovery.search_sources import MultiSourceRetriever
from app.discovery.url_normalizer import detect_platform, normalize_profile_url
from app.schemas import (
    AgentResponse,
    CandidateProfile,
    ExtractedClues,
    FormattedRecord,
    Platform,
    PlatformResolution,
    ScrapeRequest,
    SelectCandidateRequest,
    UnifiedProfileResult,
)


class ScrapingOrchestrator:
    """Prompt-driven multi-platform scraping & entity-resolution agent."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        db_path = self.settings.ensure_data_dir()

        self.cache = SQLiteTTLCache(db_path, self.settings.cache_ttl_seconds)
        self.rate_limiter = DomainRateLimiter(
            rate_per_sec=self.settings.rate_limit_requests_per_sec,
            burst=self.settings.rate_limit_burst,
        )
        self.compliance = RobotsComplianceChecker(
            user_agent=self.settings.user_agent,
            respect_robots=self.settings.respect_robots_txt,
        )
        self.llm = LLMClient(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
            model=self.settings.llm_model,
            timeout=self.settings.request_timeout_seconds,
        )

        self.query_expander = QueryExpander(self.llm)
        self.retriever = MultiSourceRetriever(
            self.settings, self.rate_limiter, self.compliance
        )
        self.enricher = CandidateEnricher(
            self.settings, self.rate_limiter, self.compliance
        )
        self.ranker = HybridCandidateRanker(self.settings, self.llm)

        self.router = TieredRetrievalRouter(
            cache=self.cache,
            official_api=OfficialAPIAdapter(self.settings, self.rate_limiter),
            managed_social=ManagedSocialAdapter(self.settings, self.rate_limiter),
            headless_browser=HeadlessBrowserAdapter(
                self.settings, self.rate_limiter, self.compliance
            ),
            static_http=StaticHTTPAdapter(
                self.settings, self.rate_limiter, self.compliance
            ),
            extractor=StructuredExtractor(self.llm),
        )

    async def run(self, request: ScrapeRequest) -> AgentResponse:
        """Execute full agent loop: clues -> entity resolution -> parallel scraping."""
        session_id = str(uuid.uuid4())[:8]
        overrides = {
            "entity": request.entity,
            "job": request.job,
            "company": request.company,
            "location": request.location,
            "handle": request.handle,
            "website_domain": request.website_domain,
        }
        clues = await self.query_expander.expand(
            request.prompt,
            explicit_platforms=request.platforms,
            overrides=overrides,
            wide_search=request.bot_find,
        )

        resolutions: list[PlatformResolution] = []
        direct_targets: list[tuple[str, CandidateProfile | None]] = []
        covered_platforms: set[Platform] = set()

        for raw_url in clues.exact_urls:
            norm = normalize_profile_url(raw_url)
            plat = norm[0] if norm else detect_platform(raw_url)
            canonical = norm[1] if norm else raw_url
            handle = norm[2] if norm else ""
            cand = CandidateProfile(
                candidate_id=f"direct-{len(direct_targets)}",
                platform=plat,
                handle=handle,
                url=canonical,
                entity=clues.entity_name,
                job=clues.job,
                company=clues.company,
                location=clues.location,
                source="direct_url",
                score=1.0,
                match_reason="Exact URL provided in prompt",
            )
            resolutions.append(
                PlatformResolution(
                    platform=plat,
                    decision="direct",
                    selected=cand,
                    suggestions=[cand],
                    message=f"Using direct URL {canonical}.",
                )
            )
            direct_targets.append((canonical, cand))
            covered_platforms.add(plat)

        discovery_platforms = [
            p for p in clues.platforms if p not in covered_platforms
        ]
        if discovery_platforms:
            discovery_clues = clues.model_copy(update={"platforms": discovery_platforms})
            resolved = await self._resolve_platforms(
                discovery_clues,
                auto_select_top=request.auto_select_top,
                bot_find=request.bot_find,
                use_cache=request.use_cache and not request.bot_find,
            )
            resolutions.extend(resolved)
            for res in resolved:
                if res.decision == "auto_selected" and res.selected is not None:
                    direct_targets.append((res.selected.url, res.selected))

        results: list[UnifiedProfileResult] = []
        if request.deep_scrape and direct_targets:
            results = list(
                await asyncio.gather(
                    *[
                        self.router.retrieve(
                            url=target_url,
                            requested_fields=clues.requested_fields,
                            candidate=cand,
                            use_cache=request.use_cache,
                        )
                        for target_url, cand in direct_targets
                    ]
                )
            )
            # Backfill missing structured columns from candidate/clues when profile omits them
            for res in results:
                if not res.entity:
                    res.entity = res.display_name or clues.entity_name
                if not res.job and res.entity.lower() == clues.entity_name.lower():
                    res.job = clues.job
                if not res.company and res.entity.lower() == clues.entity_name.lower():
                    res.company = clues.company
                if not res.location and res.entity.lower() == clues.entity_name.lower():
                    res.location = clues.location

        records = self._build_formatted_records(clues, resolutions, results)
        needs_selection = any(r.decision == "disambiguate" for r in resolutions)
        needs_clues = any(r.decision == "needs_clues" for r in resolutions)
        summary = self._build_summary(clues, resolutions, results)

        return AgentResponse(
            session_id=session_id,
            clues=clues,
            resolutions=resolutions,
            results=results,
            records=records,
            needs_user_selection=needs_selection,
            needs_more_clues=needs_clues,
            summary=summary,
        )

    async def select_and_scrape(self, request: SelectCandidateRequest) -> AgentResponse:
        """Run parallel retrieval for user-selected disambiguation URLs."""
        session_id = str(uuid.uuid4())[:8]
        clues = await self.query_expander.expand(request.prompt)
        fields = request.requested_fields or clues.requested_fields

        resolutions: list[PlatformResolution] = []
        targets: list[tuple[str, CandidateProfile]] = []
        for idx, raw_url in enumerate(request.selected_urls):
            norm = normalize_profile_url(raw_url)
            plat = norm[0] if norm else detect_platform(raw_url)
            canonical = norm[1] if norm else raw_url
            handle = norm[2] if norm else ""
            cand = CandidateProfile(
                candidate_id=f"selected-{idx}",
                platform=plat,
                handle=handle,
                url=canonical,
                entity=clues.entity_name,
                source="user_selected",
                score=1.0,
                match_reason="Selected by user",
            )
            resolutions.append(
                PlatformResolution(
                    platform=plat,
                    decision="direct",
                    selected=cand,
                    suggestions=[cand],
                    message=f"Selected {canonical}.",
                )
            )
            targets.append((canonical, cand))

        results = list(
            await asyncio.gather(
                *[
                    self.router.retrieve(
                        url=u,
                        requested_fields=fields,
                        candidate=c,
                        use_cache=request.use_cache,
                    )
                    for u, c in targets
                ]
            )
        )
        records = self._build_formatted_records(clues, resolutions, results)

        return AgentResponse(
            session_id=session_id,
            clues=clues,
            resolutions=resolutions,
            results=results,
            records=records,
            needs_user_selection=False,
            needs_more_clues=False,
            summary=self._build_summary(clues, resolutions, results),
        )

    async def _resolve_platforms(
        self,
        clues: ExtractedClues,
        auto_select_top: bool,
        bot_find: bool,
        use_cache: bool,
    ) -> list[PlatformResolution]:
        cache_key = (
            f"{clues.entity_name}|{clues.possible_handle}|{clues.job}|"
            f"{clues.company}|{clues.location}|{clues.website_domain}|"
            f"{','.join(sorted(p.value for p in clues.platforms))}"
        )
        if use_cache:
            cached = await self.cache.get("resolution", cache_key)
            if isinstance(cached, list):
                resolutions = [PlatformResolution(**item) for item in cached]
                if auto_select_top and not bot_find:
                    for res in resolutions:
                        if res.decision == "disambiguate" and res.suggestions:
                            res.decision = "auto_selected"
                            res.selected = res.suggestions[0]
                return resolutions

        candidates_by_platform = await self.retriever.discover_candidates(
            clues, max_per_platform=(10 if bot_find else 8), wide_search=bot_find
        )
        await self.enricher.enrich_candidates(candidates_by_platform)
        resolutions = await self.ranker.rank_and_decide(
            clues,
            candidates_by_platform,
            auto_select_top=auto_select_top,
            bot_find=bot_find,
        )
        if use_cache and not bot_find:
            await self.cache.set(
                "resolution",
                cache_key,
                [r.model_dump() for r in resolutions],
                ttl_seconds=min(self.settings.cache_ttl_seconds, 3600),
            )
        return resolutions

    @staticmethod
    def _build_formatted_records(
        clues: ExtractedClues,
        resolutions: list[PlatformResolution],
        results: list[UnifiedProfileResult],
    ) -> list[FormattedRecord]:
        """Flatten scraped results & top candidates into uniform Entity/Job/Company/Location rows."""
        records: list[FormattedRecord] = []
        seen_urls: set[str] = set()

        score_by_url: dict[str, float] = {}
        for res in resolutions:
            for cand in res.suggestions:
                score_by_url[cand.url.lower()] = cand.score

        for item in results:
            seen_urls.add(item.url.lower())
            records.append(
                FormattedRecord(
                    entity=item.entity or item.display_name or clues.entity_name,
                    job=item.job or "",
                    company=item.company or "",
                    location=item.location or "",
                    platform=item.platform,
                    handle=item.handle,
                    followers=item.followers,
                    verified=item.verified,
                    confidence=score_by_url.get(item.url.lower()),
                    status=item.status.value,
                    tier_used=item.tier_used.value,
                    url=item.url,
                    bio=item.bio,
                )
            )

        for res in resolutions:
            for cand in res.suggestions:
                if cand.url.lower() in seen_urls:
                    continue
                seen_urls.add(cand.url.lower())
                records.append(
                    FormattedRecord(
                        entity=cand.entity or cand.display_name,
                        job=cand.job,
                        company=cand.company,
                        location=cand.location,
                        platform=cand.platform,
                        handle=cand.handle,
                        followers=cand.followers,
                        verified=cand.verified,
                        confidence=cand.score,
                        status=res.decision,
                        tier_used=cand.source,
                        url=cand.url,
                        bio=cand.bio,
                    )
                )

        return records

    @staticmethod
    def _build_summary(
        clues: ExtractedClues,
        resolutions: list[PlatformResolution],
        results: list[UnifiedProfileResult],
    ) -> str:
        lines: list[str] = []
        subject = clues.entity_name or clues.possible_handle or clues.website_domain or "Target"
        lines.append(f"Resolved query for **{subject}** across {len(resolutions)} target(s).")

        for res in resolutions:
            if res.decision == "disambiguate":
                lines.append(
                    f"- **{res.platform.value}**: {len(res.suggestions)} candidate match(es) available for review."
                )
            elif res.decision == "needs_clues":
                lines.append(f"- **{res.platform.value}**: {res.message}")

        for item in results:
            label = item.entity or item.display_name or item.handle or item.url
            lines.append(
                f"- **{item.platform.value}** (`{item.status.value}` via `{item.tier_used.value}`): "
                f"{label} — {item.url}"
            )
        return "\n".join(lines)
