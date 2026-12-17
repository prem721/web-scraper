"""Tier 2: Managed Social Data Provider Adapter (Apify Actors via REST API)."""

from typing import Any

import httpx

from app.adapters.base import BaseAdapter
from app.config import Settings
from app.core.rate_limiter import DomainRateLimiter
from app.schemas import (
    CandidateProfile,
    Platform,
    RetrievalTier,
    ScrapeStatus,
    SocialPostItem,
    UnifiedProfileResult,
)

_DEFAULT_ACTORS: dict[Platform, str] = {
    Platform.INSTAGRAM: "apify~instagram-profile-scraper",
    Platform.TIKTOK: "clockworks~tiktok-profile-scraper",
    Platform.TWITTER: "apidojo~tweet-scraper",
    Platform.LINKEDIN: "dev_fusion~linkedin-profile-scraper",
    Platform.FACEBOOK: "apify~facebook-pages-scraper",
}


class ManagedSocialAdapter(BaseAdapter):
    """Wraps Apify Actors behind the unified schema for heavy social networks."""

    def __init__(self, settings: Settings, rate_limiter: DomainRateLimiter) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.apify_api_token.strip())

    async def fetch(
        self,
        url: str,
        platform: Platform,
        handle: str = "",
        candidate: CandidateProfile | None = None,
    ) -> UnifiedProfileResult | None:
        if not self.is_configured or platform not in _DEFAULT_ACTORS:
            return None

        actor_id = _DEFAULT_ACTORS[platform]
        actor_input = self._build_actor_input(platform, url, handle)
        endpoint = (
            f"https://api.apify.com/v2/acts/{actor_id}/run-sync-get-dataset-items"
        )

        await self.rate_limiter.acquire("api.apify.com")
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.post(
                    endpoint,
                    params={"token": self.settings.apify_api_token},
                    json=actor_input,
                )
                if resp.status_code == 429:
                    return UnifiedProfileResult(
                        platform=platform,
                        handle=handle,
                        url=url,
                        tier_used=RetrievalTier.MANAGED_PROVIDER,
                        status=ScrapeStatus.RATE_LIMITED,
                        status_detail="Apify rate limit reached",
                    )
                if resp.status_code not in (200, 201):
                    return None
                items = resp.json()
                if not isinstance(items, list) or not items:
                    return None
                return self._normalize_item(items[0], platform, url, handle)
        except Exception:
            return None

    @staticmethod
    def _build_actor_input(platform: Platform, url: str, handle: str) -> dict[str, Any]:
        clean_handle = handle.lstrip("@")
        if platform == Platform.INSTAGRAM:
            return {"usernames": [clean_handle] if clean_handle else [url]}
        if platform == Platform.TIKTOK:
            return {"profiles": [clean_handle] if clean_handle else [url], "resultsPerPage": 5}
        if platform == Platform.TWITTER:
            return {"twitterHandles": [clean_handle], "maxItems": 5}
        if platform == Platform.LINKEDIN:
            return {"profileUrls": [url]}
        return {"startUrls": [{"url": url}], "maxPosts": 5}

    @staticmethod
    def _normalize_item(
        raw: dict[str, Any], platform: Platform, url: str, handle: str
    ) -> UnifiedProfileResult:
        display_name = str(
            raw.get("fullName")
            or raw.get("name")
            or raw.get("nickname")
            or raw.get("title")
            or ""
        )
        bio = str(
            raw.get("biography")
            or raw.get("bio")
            or raw.get("signature")
            or raw.get("about")
            or raw.get("headline")
            or ""
        )
        followers = raw.get("followersCount") or raw.get("followers") or raw.get("likes")
        following = raw.get("followsCount") or raw.get("following")
        posts_count = raw.get("postsCount") or raw.get("videoCount")
        verified = bool(raw.get("verified") or raw.get("isVerified", False))
        external_url = str(raw.get("externalUrl") or raw.get("website") or "")
        avatar_url = str(raw.get("profilePicUrl") or raw.get("avatar") or "")

        recent_items: list[SocialPostItem] = []
        raw_posts = raw.get("latestPosts") or raw.get("posts") or []
        if isinstance(raw_posts, list):
            for post in raw_posts[:5]:
                if isinstance(post, dict):
                    recent_items.append(
                        SocialPostItem(
                            title=str(post.get("title") or ""),
                            text=str(post.get("caption") or post.get("text") or "")[:300],
                            url=str(post.get("url") or ""),
                            published_at=str(post.get("timestamp") or ""),
                            likes=post.get("likesCount"),
                            comments=post.get("commentsCount"),
                        )
                    )

        return UnifiedProfileResult(
            platform=platform,
            handle=str(raw.get("username") or handle),
            url=str(raw.get("url") or url),
            display_name=display_name,
            bio=bio,
            followers=int(followers) if isinstance(followers, (int, float)) else None,
            following=int(following) if isinstance(following, (int, float)) else None,
            posts_count=int(posts_count) if isinstance(posts_count, (int, float)) else None,
            verified=verified,
            external_url=external_url,
            avatar_url=avatar_url,
            recent_items=recent_items,
            tier_used=RetrievalTier.MANAGED_PROVIDER,
            status=ScrapeStatus.OK,
        )
