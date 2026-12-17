"""Stage 2: Multi-Source Candidate Retrieval (SERP, Official Website, Link-in-Bio)."""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Iterable
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import httpx

from app.config import Settings
from app.core.compliance import RobotsComplianceChecker
from app.core.rate_limiter import DomainRateLimiter
from app.discovery.html_utils import parse_follower_count, parse_html_metadata
from app.discovery.url_normalizer import detect_platform, normalize_profile_url
from app.schemas import CandidateProfile, ExtractedClues, Platform


@dataclass
class SearchHit:
    """Raw search result returned by a SERP backend."""

    url: str
    title: str = ""
    snippet: str = ""
    source: str = "serp"


class _DDGResultParser(HTMLParser):
    """Attribute-order-agnostic parser for DuckDuckGo HTML and Lite SERP pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hits: list[SearchHit] = []
        self._in_title_link = False
        self._in_snippet = False
        self._cur_href = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []
        self._pending_hit: SearchHit | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            self._in_title_link = True
            self._cur_href = attr_map.get("href", "")
            self._cur_title = []
        elif "result__snippet" in cls or "result-snippet" in cls:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
            url = self._unwrap_ddg_url(self._cur_href)
            title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
            if url.startswith("http"):
                self._pending_hit = SearchHit(url=url, title=title, source="duckduckgo")
                self.hits.append(self._pending_hit)
        elif self._in_snippet and tag in ("a", "div", "td", "span"):
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
            if self._pending_hit and snippet and not self._pending_hit.snippet:
                self._pending_hit.snippet = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._cur_title.append(data)
        if self._in_snippet:
            self._cur_snippet.append(data)

    @staticmethod
    def _unwrap_ddg_url(raw_href: str) -> str:
        url = raw_href.strip()
        if url.startswith("//"):
            url = f"https:{url}"
        if "uddg=" in url:
            qs = parse_qs(urlparse(url).query)
            if qs.get("uddg"):
                return unquote(qs["uddg"][0])
        return url


class _BingResultParser(HTMLParser):
    """Lightweight parser for Bing HTML organic results as secondary free SERP fallback."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hits: list[SearchHit] = []
        self._in_b_algo = False
        self._in_h2_a = False
        self._in_caption_p = False
        self._cur_href = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []
        self._pending: SearchHit | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "li" and "b_algo" in cls:
            self._in_b_algo = True
            self._pending = None
        elif self._in_b_algo and tag == "a" and not self._pending:
            href = attr_map.get("href", "")
            if href.startswith("http"):
                self._in_h2_a = True
                self._cur_href = href
                self._cur_title = []
        elif self._in_b_algo and tag == "p":
            self._in_caption_p = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_h2_a:
            self._in_h2_a = False
            title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
            self._pending = SearchHit(url=self._cur_href, title=title, source="bing")
            self.hits.append(self._pending)
        elif tag == "p" and self._in_caption_p:
            self._in_caption_p = False
            if self._pending and not self._pending.snippet:
                self._pending.snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
        elif tag == "li" and self._in_b_algo:
            self._in_b_algo = False

    def handle_data(self, data: str) -> None:
        if self._in_h2_a:
            self._cur_title.append(data)
        if self._in_caption_p:
            self._cur_snippet.append(data)


class MultiSourceRetriever:
    """Retrieves candidate profile URLs concurrently from SERP + websites + link hubs."""

    def __init__(
        self,
        settings: Settings,
        rate_limiter: DomainRateLimiter,
        compliance: RobotsComplianceChecker,
    ) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter
        self.compliance = compliance

    async def discover_candidates(
        self,
        clues: ExtractedClues,
        max_per_platform: int = 8,
        wide_search: bool = False,
    ) -> dict[Platform, list[CandidateProfile]]:
        """Run Stage 2 discovery concurrently across SERP, websites, and link hubs."""
        serp_queries: list[tuple[str, str]] = []
        max_q = 3 if wide_search else 2
        for bucket, queries in clues.search_queries.items():
            for q in queries[:max_q]:
                serp_queries.append((bucket, q))

        async with httpx.AsyncClient(
            timeout=self.settings.request_timeout_seconds,
            follow_redirects=True,
            headers={
                "User-Agent": self.settings.user_agent,
                "Accept-Language": self.settings.accept_language,
            },
        ) as client:
            serp_coros = [self._search_serp(q, client) for _, q in serp_queries]
            site_coros = []
            if clues.website_domain:
                site_url = (
                    clues.website_domain
                    if clues.website_domain.startswith(("http://", "https://"))
                    else f"https://{clues.website_domain}"
                )
                site_coros.append(
                    self._crawl_official_or_hub_links(site_url, client, "official_site_link")
                )

            for exact in clues.exact_urls:
                plat = detect_platform(exact)
                if plat in (Platform.WEBSITE, Platform.LINK_HUB):
                    site_coros.append(
                        self._crawl_official_or_hub_links(
                            exact,
                            client,
                            "link_hub" if plat == Platform.LINK_HUB else "official_site_link",
                        )
                    )

            serp_batches, site_batches = await asyncio.gather(
                asyncio.gather(*serp_coros, return_exceptions=True),
                asyncio.gather(*site_coros, return_exceptions=True),
            )

            all_hits: list[SearchHit] = []
            for batch in serp_batches:
                if isinstance(batch, list):
                    all_hits.extend(batch)
            for batch in site_batches:
                if isinstance(batch, list):
                    all_hits.extend(batch)

            # Cross-platform pivot: follow any Linktree / Beacons link hubs surfaced in SERP
            hub_urls: list[str] = []
            for hit in all_hits:
                if detect_platform(hit.url) == Platform.LINK_HUB and hit.url not in hub_urls:
                    hub_urls.append(hit.url)
            if hub_urls:
                pivot_batches = await asyncio.gather(
                    *[
                        self._crawl_official_or_hub_links(u, client, "link_hub")
                        for u in hub_urls[:3]
                    ],
                    return_exceptions=True,
                )
                for batch in pivot_batches:
                    if isinstance(batch, list):
                        all_hits.extend(batch)

            # Direct handle seed when explicit handle was provided (high-recall safety net)
            if clues.possible_handle:
                all_hits.extend(self._handle_seed_hits(clues))

        return self._dedupe_and_group(all_hits, clues.platforms, max_per_platform)

    @staticmethod
    def _handle_seed_hits(clues: ExtractedClues) -> list[SearchHit]:
        handle = clues.possible_handle.lstrip("@").strip()
        if not handle:
            return []
        templates = {
            Platform.INSTAGRAM: f"https://www.instagram.com/{handle}",
            Platform.TWITTER: f"https://x.com/{handle}",
            Platform.TIKTOK: f"https://www.tiktok.com/@{handle}",
            Platform.LINKEDIN: f"https://www.linkedin.com/in/{handle}",
            Platform.FACEBOOK: f"https://www.facebook.com/{handle}",
        }
        hits: list[SearchHit] = []
        for plat in clues.platforms:
            if plat in templates:
                hits.append(
                    SearchHit(
                        url=templates[plat],
                        title=clues.entity_name or handle,
                        snippet=f"Direct handle candidate @{handle}",
                        source="handle_probe",
                    )
                )
        return hits

    async def _search_serp(self, query: str, client: httpx.AsyncClient) -> list[SearchHit]:
        """Query Serper, Tavily, or fallback DuckDuckGo / Bing HTML search."""
        if self.settings.serper_api_key:
            hits = await self._search_serper(query, client)
            if hits:
                return hits
        if self.settings.tavily_api_key:
            hits = await self._search_tavily(query, client)
            if hits:
                return hits

        hits = await self._search_duckduckgo_html(query, client)
        if hits:
            return hits
        hits = await self._search_duckduckgo_lite(query, client)
        if hits:
            return hits
        return await self._search_bing_html(query, client)

    async def _search_serper(self, query: str, client: httpx.AsyncClient) -> list[SearchHit]:
        await self.rate_limiter.acquire("google.serper.dev")
        try:
            resp = await client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": self.settings.serper_api_key, "Content-Type": "application/json"},
                json={"q": query, "num": 10},
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            return [
                SearchHit(
                    url=item.get("link", ""),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    source="serper",
                )
                for item in data.get("organic", [])
                if item.get("link")
            ]
        except Exception:
            return []

    async def _search_tavily(self, query: str, client: httpx.AsyncClient) -> list[SearchHit]:
        await self.rate_limiter.acquire("api.tavily.com")
        try:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.settings.tavily_api_key,
                    "query": query,
                    "max_results": 10,
                    "search_depth": "basic",
                },
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
            return [
                SearchHit(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),
                    source="tavily",
                )
                for item in data.get("results", [])
                if item.get("url")
            ]
        except Exception:
            return []

    async def _search_duckduckgo_html(self, query: str, client: httpx.AsyncClient) -> list[SearchHit]:
        await self.rate_limiter.acquire("html.duckduckgo.com")
        try:
            resp = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query, "kl": "us-en"},
                headers={
                    "Referer": "https://html.duckduckgo.com/",
                    "Origin": "https://html.duckduckgo.com",
                },
            )
            if resp.status_code != 200:
                return []
            return self._parse_ddg_html(resp.text)
        except Exception:
            return []

    async def _search_duckduckgo_lite(self, query: str, client: httpx.AsyncClient) -> list[SearchHit]:
        await self.rate_limiter.acquire("lite.duckduckgo.com")
        try:
            resp = await client.post(
                "https://lite.duckduckgo.com/lite/",
                data={"q": query},
                headers={"Referer": "https://lite.duckduckgo.com/"},
            )
            if resp.status_code != 200:
                return []
            return self._parse_ddg_html(resp.text)
        except Exception:
            return []

    async def _search_bing_html(self, query: str, client: httpx.AsyncClient) -> list[SearchHit]:
        await self.rate_limiter.acquire("www.bing.com")
        try:
            resp = await client.get(
                f"https://www.bing.com/search?q={quote_plus(query)}&count=10",
                headers={"Referer": "https://www.bing.com/"},
            )
            if resp.status_code != 200:
                return []
            parser = _BingResultParser()
            parser.feed(resp.text)
            parser.close()
            return parser.hits[:10]
        except Exception:
            return []

    @staticmethod
    def _parse_ddg_html(html_text: str) -> list[SearchHit]:
        parser = _DDGResultParser()
        try:
            parser.feed(html_text)
            parser.close()
        except Exception:
            pass
        return parser.hits[:10]

    async def _crawl_official_or_hub_links(
        self, url: str, client: httpx.AsyncClient, source_tag: str
    ) -> list[SearchHit]:
        """Extract outbound social links and rel=me links from an official site or Linktree."""
        allowed, _ = await self.compliance.is_allowed(url, client)
        if not allowed:
            return []
        await self.rate_limiter.acquire(url)
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return []
            meta = parse_html_metadata(resp.text, str(resp.url))
            hits: list[SearchHit] = [
                SearchHit(
                    url=str(resp.url),
                    title=meta.og_title or meta.title,
                    snippet=meta.og_description or meta.description,
                    source=source_tag,
                )
            ]
            for plat, urls in meta.social_links.items():
                for social_url in urls:
                    hits.append(
                        SearchHit(
                            url=social_url,
                            title=meta.og_title or meta.title,
                            snippet=f"Linked directly from {url} ({plat.value})",
                            source=source_tag,
                        )
                    )
            return hits
        except Exception:
            return []

    @staticmethod
    def clean_display_name(raw_title: str) -> str:
        """Strip SERP platform suffixes like ' | LinkedIn' or '(@handle) • Instagram'."""
        cleaned = raw_title.strip()
        for sep in (" • ", " (@", " | ", " - ", " — ", " on X:", " on Instagram"):
            if sep in cleaned:
                cleaned = cleaned.split(sep)[0].strip()
        return cleaned

    @classmethod
    def _dedupe_and_group(
        cls,
        hits: Iterable[SearchHit],
        target_platforms: list[Platform],
        max_per_platform: int,
    ) -> dict[Platform, list[CandidateProfile]]:
        grouped: dict[Platform, dict[str, CandidateProfile]] = {}
        wanted = set(target_platforms)

        for hit in hits:
            norm = normalize_profile_url(hit.url)
            if not norm:
                continue
            plat, canonical_url, handle = norm
            if plat in (Platform.LINK_HUB, Platform.UNKNOWN):
                continue
            if wanted and plat not in wanted:
                continue

            plat_map = grouped.setdefault(plat, {})
            key = canonical_url.lower()
            existing = plat_map.get(key)
            if existing:
                if hit.source in ("official_site_link", "link_hub"):
                    existing.source = hit.source
                if hit.snippet and len(hit.snippet) > len(existing.snippet):
                    existing.snippet = hit.snippet
                    existing.bio = hit.snippet
                continue

            cid = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
            verified = "verified" in (hit.snippet + " " + hit.title).lower()
            followers = parse_follower_count(hit.snippet + " " + hit.title)
            display_name = cls.clean_display_name(hit.title)

            plat_map[key] = CandidateProfile(
                candidate_id=cid,
                platform=plat,
                handle=handle,
                url=canonical_url,
                entity=display_name,
                display_name=display_name,
                bio=hit.snippet,
                followers=followers,
                verified=verified,
                snippet=hit.snippet,
                source=hit.source,
            )

        return {
            plat: list(cands.values())[:max_per_platform]
            for plat, cands in grouped.items()
        }
