"""Tier 1: Official API Adapter (X API v2, Instagram Graph API when credentials exist)."""

import httpx

from app.adapters.base import BaseAdapter
from app.config import Settings
from app.core.rate_limiter import DomainRateLimiter
from app.schemas import (
    CandidateProfile,
    Platform,
    RetrievalTier,
    ScrapeStatus,
    UnifiedProfileResult,
)


class OfficialAPIAdapter(BaseAdapter):
    """Uses official platform APIs when developer tokens are configured."""

    def __init__(self, settings: Settings, rate_limiter: DomainRateLimiter) -> None:
        self.settings = settings
        self.rate_limiter = rate_limiter

    async def fetch(
        self,
        url: str,
        platform: Platform,
        handle: str = "",
        candidate: CandidateProfile | None = None,
    ) -> UnifiedProfileResult | None:
        if platform == Platform.TWITTER and self.settings.x_bearer_token and handle:
            return await self._fetch_x_user(url, handle)
        if (
            platform == Platform.INSTAGRAM
            and self.settings.instagram_access_token
            and handle
        ):
            return await self._fetch_instagram_business_discovery(url, handle)
        return None

    async def _fetch_x_user(self, url: str, handle: str) -> UnifiedProfileResult | None:
        await self.rate_limiter.acquire("api.x.com")
        endpoint = f"https://api.x.com/2/users/by/username/{handle.lstrip('@')}"
        params = {
            "user.fields": "description,location,public_metrics,url,verified,profile_image_url"
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout_seconds) as client:
                resp = await client.get(
                    endpoint,
                    params=params,
                    headers={"Authorization": f"Bearer {self.settings.x_bearer_token}"},
                )
                if resp.status_code == 429:
                    return UnifiedProfileResult(
                        platform=Platform.TWITTER,
                        handle=handle,
                        url=url,
                        tier_used=RetrievalTier.OFFICIAL_API,
                        status=ScrapeStatus.RATE_LIMITED,
                        status_detail="X API rate limit reached",
                    )
                if resp.status_code != 200:
                    return None
                data = resp.json().get("data")
                if not data:
                    return None
                metrics = data.get("public_metrics", {})
                return UnifiedProfileResult(
                    platform=Platform.TWITTER,
                    handle=data.get("username", handle),
                    url=f"https://x.com/{data.get('username', handle)}",
                    display_name=data.get("name", ""),
                    bio=data.get("description", ""),
                    followers=metrics.get("followers_count"),
                    following=metrics.get("following_count"),
                    posts_count=metrics.get("tweet_count"),
                    verified=bool(data.get("verified", False)),
                    external_url=data.get("url", ""),
                    location=data.get("location", ""),
                    avatar_url=data.get("profile_image_url", ""),
                    tier_used=RetrievalTier.OFFICIAL_API,
                    status=ScrapeStatus.OK,
                )
        except Exception:
            return None

    async def _fetch_instagram_business_discovery(
        self, url: str, handle: str
    ) -> UnifiedProfileResult | None:
        # Requires a configured IG Business Account ID alongside access token;
        # kept as clean extension hook so missing IDs fall through to Tier 2/3/4.
        return None
