"""Stage 3: Lightweight Candidate Enrichment (head/og/ld+json metadata + columns)."""

import asyncio
from urllib.parse import urlparse

import httpx

from app.config import Settings
from app.core.compliance import RobotsComplianceChecker, detect_access_gate
from app.core.rate_limiter import DomainRateLimiter
from app.discovery.html_utils import (
    extract_profile_columns,
    parse_follower_count,
    parse_html_metadata,
)
from app.discovery.url_normalizer import extract_urls_from_text
from app.schemas import CandidateProfile, ScrapeStatus


class CandidateEnricher:
    """Enriches top candidates per platform with lightweight public header metadata."""

    def __init__(
        self,
        settings: Settings,
        rate_limiter: DomainRateLimiter,
        compliance: RobotsComplianceChecker,
    ) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter
        self.compliance = compliance

    async def enrich_candidates(
        self,
        candidates_by_platform: dict[object, list[CandidateProfile]],
        max_to_enrich_per_platform: int = 5,
    ) -> dict[object, list[CandidateProfile]]:
        """Concurrently fetch lightweight metadata for top candidates on each platform."""
        async with httpx.AsyncClient(
            timeout=min(self.settings.request_timeout_seconds, 8.0),
            follow_redirects=True,
            headers={
                "User-Agent": self.settings.user_agent,
                "Accept-Language": self.settings.accept_language,
            },
        ) as client:
            tasks = []
            for _, cands in candidates_by_platform.items():
                for cand in cands[:max_to_enrich_per_platform]:
                    self._populate_columns_from_text(cand)
                    tasks.append(self._enrich_one(cand, client))
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        return candidates_by_platform

    @staticmethod
    def _populate_columns_from_text(
        candidate: CandidateProfile, json_ld: list[dict] | None = None
    ) -> None:
        cols = extract_profile_columns(
            display_name=candidate.display_name,
            bio=candidate.bio or candidate.snippet,
            json_ld=json_ld,
        )
        if cols["entity"] and not candidate.entity:
            candidate.entity = cols["entity"]
        if cols["job"] and not candidate.job:
            candidate.job = cols["job"]
        if cols["company"] and not candidate.company:
            candidate.company = cols["company"]
        if cols["location"] and not candidate.location:
            candidate.location = cols["location"]

    async def _enrich_one(
        self, candidate: CandidateProfile, client: httpx.AsyncClient
    ) -> None:
        for url in extract_urls_from_text(candidate.snippet):
            if not candidate.external_url and urlparse(url).netloc != urlparse(candidate.url).netloc:
                candidate.external_url = url
                break

        allowed, _ = await self.compliance.is_allowed(candidate.url, client)
        if not allowed:
            return

        await self.rate_limiter.acquire(candidate.url)
        try:
            resp = await client.get(candidate.url)
            gate_status, _ = detect_access_gate(resp.status_code, resp.text, str(resp.url))
            if gate_status != ScrapeStatus.OK:
                return

            meta = parse_html_metadata(resp.text, str(resp.url))
            if meta.og_title or meta.title:
                raw_title = meta.og_title or meta.title
                candidate.display_name = (
                    raw_title.split("•")[0].split("(@")[0].split("|")[0].strip()
                    or candidate.display_name
                )
            if meta.og_description or meta.description:
                desc = meta.og_description or meta.description
                if len(desc) > len(candidate.bio):
                    candidate.bio = desc
            if meta.og_image:
                candidate.avatar_url = meta.og_image

            followers = parse_follower_count(f"{meta.og_description} {meta.description}")
            if followers is not None:
                candidate.followers = followers

            for ld in meta.json_ld:
                if not candidate.external_url and isinstance(ld.get("url"), str):
                    if urlparse(ld["url"]).netloc != urlparse(candidate.url).netloc:
                        candidate.external_url = ld["url"]
                if not candidate.display_name and isinstance(ld.get("name"), str):
                    candidate.display_name = ld["name"]

            if not candidate.external_url and meta.rel_me_links:
                candidate.external_url = meta.rel_me_links[0]

            self._populate_columns_from_text(candidate, meta.json_ld)
        except Exception:
            return
