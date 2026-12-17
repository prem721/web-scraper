"""Base interface for all retrieval tier adapters."""

from abc import ABC, abstractmethod

from app.schemas import CandidateProfile, Platform, UnifiedProfileResult


class BaseAdapter(ABC):
    """Abstract adapter returning normalized UnifiedProfileResult or None if inapplicable."""

    @abstractmethod
    async def fetch(
        self,
        url: str,
        platform: Platform,
        handle: str = "",
        candidate: CandidateProfile | None = None,
    ) -> UnifiedProfileResult | None:
        """Attempt retrieval and return a normalized result, or None to pass to next tier."""
