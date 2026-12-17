"""Unified Pydantic schemas for entity resolution, tiered retrieval, and agent responses."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, model_validator


class Platform(str, Enum):
    """Supported target platforms plus general websites."""

    INSTAGRAM = "instagram"
    LINKEDIN = "linkedin"
    TIKTOK = "tiktok"
    TWITTER = "twitter"
    FACEBOOK = "facebook"
    WEBSITE = "website"
    LINK_HUB = "link_hub"
    UNKNOWN = "unknown"


class ScrapeStatus(str, Enum):
    """Normalized outcome codes so partial failures never crash multi-platform fan-out."""

    OK = "ok"
    AUTH_REQUIRED = "auth_required"
    CAPTCHA_REQUIRED = "captcha_required"
    RATE_LIMITED = "rate_limited"
    BLOCKED = "blocked"
    NOT_FOUND = "not_found"
    ERROR = "error"
    NEEDS_DISAMBIGUATION = "needs_disambiguation"
    NEEDS_MORE_CLUES = "needs_more_clues"


class RetrievalTier(str, Enum):
    """Tiered retrieval path used to produce a result."""

    OFFICIAL_API = "official_api"
    MANAGED_PROVIDER = "managed_provider"
    HEADLESS_BROWSER = "headless_browser"
    STATIC_HTTP = "static_http"
    SEARCH_SNIPPET = "search_snippet"
    CACHE = "cache"


class ExtractedClues(BaseModel):
    """Structured clues parsed from a natural-language user prompt."""

    raw_prompt: str
    entity: str = ""
    entity_name: str = ""
    possible_handle: str = ""
    job: str = ""
    role_or_niche: str = ""
    company: str = ""
    location: str = ""
    website_domain: str = ""
    platforms: list[Platform] = Field(default_factory=list)
    requested_fields: list[str] = Field(default_factory=list)
    exact_urls: list[str] = Field(default_factory=list)
    search_queries: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_column_aliases(self) -> "ExtractedClues":
        if self.entity_name and not self.entity:
            self.entity = self.entity_name
        elif self.entity and not self.entity_name:
            self.entity_name = self.entity

        if self.role_or_niche and not self.job:
            self.job = self.role_or_niche
        elif self.job and not self.role_or_niche:
            self.role_or_niche = self.job
        return self


class ScoreBreakdown(BaseModel):
    """Detailed breakdown of hybrid entity-resolution signals."""

    fuzzy_name_handle: float = 0.0
    bio_context_match: float = 0.0
    authority_signal: float = 0.0
    cross_platform_graph: float = 0.0
    parody_penalty: float = 0.0
    llm_judge_score: float | None = None
    total_score: float = 0.0


class CandidateProfile(BaseModel):
    """A candidate profile surfaced during Stage 2-4 discovery and ranking."""

    candidate_id: str
    platform: Platform
    handle: str = ""
    url: str
    entity: str = ""
    display_name: str = ""
    job: str = ""
    company: str = ""
    location: str = ""
    bio: str = ""
    external_url: str = ""
    followers: int | None = None
    verified: bool = False
    avatar_url: str = ""
    snippet: str = ""
    source: str = "serp"
    score: float = 0.0
    score_breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    match_reason: str = ""


class SocialPostItem(BaseModel):
    """Normalized post/content item extracted from a profile or page."""

    title: str = ""
    text: str = ""
    url: str = ""
    published_at: str = ""
    likes: int | None = None
    comments: int | None = None


class UnifiedProfileResult(BaseModel):
    """Single normalized contract returned by every retrieval adapter."""

    platform: Platform
    handle: str = ""
    url: str
    entity: str = ""
    display_name: str = ""
    job: str = ""
    company: str = ""
    bio: str = ""
    followers: int | None = None
    following: int | None = None
    posts_count: int | None = None
    verified: bool = False
    external_url: str = ""
    location: str = ""
    avatar_url: str = ""
    recent_items: list[SocialPostItem] = Field(default_factory=list)
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    markdown_summary: str = ""
    fetched_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    tier_used: RetrievalTier = RetrievalTier.STATIC_HTTP
    status: ScrapeStatus = ScrapeStatus.OK
    status_detail: str = ""
    cached: bool = False


class PlatformResolution(BaseModel):
    """Confidence-gated resolution decision for one target platform."""

    platform: Platform
    decision: str  # "direct" | "auto_selected" | "disambiguate" | "needs_clues"
    selected: CandidateProfile | None = None
    suggestions: list[CandidateProfile] = Field(default_factory=list)
    message: str = ""


class ScrapeRequest(BaseModel):
    """Request payload for running the prompt-driven scraping agent."""

    prompt: str = Field(..., min_length=2, description="Natural-language prompt")
    entity: str = Field(default="", description="Optional explicit entity/person/brand name")
    job: str = Field(default="", description="Optional explicit job title or role")
    company: str = Field(default="", description="Optional explicit company/organization")
    location: str = Field(default="", description="Optional explicit city/region/country")
    handle: str = Field(default="", description="Optional explicit social handle")
    website_domain: str = Field(default="", description="Optional official website domain")
    platforms: list[Platform] = Field(
        default_factory=list,
        description="Optional override of platforms to target",
    )
    auto_select_top: bool = Field(
        default=False,
        description="If true, scrape top candidate even in medium confidence band",
    )
    bot_find: bool = Field(
        default=False,
        description="Always run expanded bot discovery and return all candidate matches",
    )
    use_cache: bool = True
    deep_scrape: bool = True


class FormattedRecord(BaseModel):
    """Normalized flat table row with consistent entity/job/company/location columns."""

    entity: str = ""
    job: str = ""
    company: str = ""
    location: str = ""
    platform: Platform
    handle: str = ""
    followers: int | None = None
    verified: bool = False
    confidence: float | None = None
    status: str = ""
    tier_used: str = ""
    url: str = ""
    bio: str = ""


class SelectCandidateRequest(BaseModel):
    """Follow-up request when the user selects a disambiguated candidate."""

    prompt: str
    selected_urls: list[str]
    requested_fields: list[str] = Field(default_factory=list)
    use_cache: bool = True


class AgentResponse(BaseModel):
    """Top-level response from the orchestrator agent."""

    session_id: str
    clues: ExtractedClues
    resolutions: list[PlatformResolution] = Field(default_factory=list)
    results: list[UnifiedProfileResult] = Field(default_factory=list)
    records: list[FormattedRecord] = Field(default_factory=list)
    needs_user_selection: bool = False
    needs_more_clues: bool = False
    summary: str = ""
