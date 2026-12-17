"""Universal LLM Structured Extractor with deterministic column extraction."""

import re
from typing import Any

from app.core.llm_client import LLMClient
from app.discovery.html_utils import extract_profile_columns
from app.schemas import UnifiedProfileResult

_EXTRACTOR_SYSTEM_PROMPT = """You extract clean, structured profile columns from Markdown and metadata.
Return ONLY valid JSON with keys:
{
  "entity": "person or brand name only",
  "job": "job title or role only",
  "company": "company or organization only",
  "location": "city/region/country only",
  "bio": "concise bio/summary",
  "external_url": "...",
  "extracted_fields": { "<requested_field>": "<value>" }
}
Only include facts explicitly present in the provided content; use empty string or null when unknown."""


class StructuredExtractor:
    """Enriches UnifiedProfileResult columns & extracted_fields from clean Markdown."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client

    async def extract(
        self, result: UnifiedProfileResult, requested_fields: list[str]
    ) -> UnifiedProfileResult:
        """Populate structured columns and requested_fields via LLM or deterministic parser."""
        self._deterministic_enrich(result, requested_fields)

        if (
            self.llm
            and self.llm.is_configured
            and (result.markdown_summary or result.bio)
        ):
            payload = (
                f"Platform: {result.platform.value}\n"
                f"URL: {result.url}\n"
                f"Requested fields: {requested_fields}\n"
                f"Known title: {result.display_name}\n"
                f"Known bio: {result.bio}\n"
                f"Page Markdown:\n{result.markdown_summary[:4500]}"
            )
            llm_out = await self.llm.json_completion(_EXTRACTOR_SYSTEM_PROMPT, payload)
            if llm_out:
                if llm_out.get("entity") and not result.entity:
                    result.entity = str(llm_out["entity"])
                    result.display_name = result.display_name or result.entity
                if llm_out.get("job") and not result.job:
                    result.job = str(llm_out["job"])
                if llm_out.get("company") and not result.company:
                    result.company = str(llm_out["company"])
                if llm_out.get("location") and not result.location:
                    result.location = str(llm_out["location"])
                if llm_out.get("bio"):
                    result.bio = str(llm_out["bio"])
                if llm_out.get("external_url") and not result.external_url:
                    result.external_url = str(llm_out["external_url"])
                fields = llm_out.get("extracted_fields")
                if isinstance(fields, dict):
                    result.extracted_fields.update(fields)

        return result

    @staticmethod
    def _deterministic_enrich(
        result: UnifiedProfileResult, requested_fields: list[str]
    ) -> None:
        cols = extract_profile_columns(
            display_name=result.display_name,
            bio=result.bio or result.markdown_summary[:400],
            fallback_entity=result.entity,
            fallback_job=result.job,
            fallback_company=result.company,
            fallback_location=result.location,
        )
        result.entity = result.entity or cols["entity"] or result.display_name
        result.job = result.job or cols["job"]
        result.company = result.company or cols["company"]
        result.location = result.location or cols["location"]

        text_blob = f"{result.bio}\n{result.markdown_summary}"
        fields: dict[str, Any] = dict(result.extracted_fields)

        if "contact" in requested_fields or "email" in requested_fields:
            emails = sorted(
                set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text_blob))
            )
            if emails:
                fields["emails"] = emails[:5]

        if result.entity:
            fields["entity"] = result.entity
        if result.job:
            fields["job"] = result.job
        if result.company:
            fields["company"] = result.company
        if result.location:
            fields["location"] = result.location
        if "bio" in requested_fields and result.bio:
            fields["bio"] = result.bio
        if "followers" in requested_fields and result.followers is not None:
            fields["followers"] = result.followers
        if result.external_url and "website" not in fields:
            fields["website"] = result.external_url
        if "posts" in requested_fields and result.recent_items:
            fields["recent_posts_count"] = len(result.recent_items)

        result.extracted_fields = fields
