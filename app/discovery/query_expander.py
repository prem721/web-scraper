"""Stage 1: Query Expansion & Clue Extraction (LLM + case-insensitive column parser)."""

import re

from app.core.llm_client import LLMClient
from app.discovery.url_normalizer import (
    detect_platform,
    extract_urls_from_text,
    normalize_profile_url,
)
from app.schemas import ExtractedClues, Platform

_PLATFORM_KEYWORDS: dict[Platform, tuple[str, ...]] = {
    Platform.INSTAGRAM: ("instagram", "insta", " ig ", "ig:", "on ig"),
    Platform.LINKEDIN: ("linkedin", "linked in", " li "),
    Platform.TIKTOK: ("tiktok", "tik tok", " tt "),
    Platform.TWITTER: ("twitter", "x.com", "on x", "tweet"),
    Platform.FACEBOOK: ("facebook", " fb ", "on fb"),
    Platform.WEBSITE: ("website", "homepage", "site", "blog", "company page", "docs"),
}

_FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "bio": ("bio", "about", "description", "summary", "profile", "details"),
    "followers": ("follower", "followers", "audience", "subscribers"),
    "posts": ("post", "posts", "recent", "tweets", "reels", "videos", "topics", "content"),
    "contact": ("email", "contact", "phone", "link", "website", "url"),
    "location": ("location", "city", "where", "based"),
    "verified": ("verified", "official", "blue check"),
}

_PLATFORM_WORDS = {
    "instagram", "insta", "ig", "linkedin", "tiktok", "twitter", "x", "facebook", "fb",
    "website", "site", "web",
}

_STOPWORDS = {
    "find", "get", "scrape", "fetch", "search", "look", "looking", "show", "give", "me",
    "the", "a", "an", "for", "from", "on", "of", "in", "at", "to", "and", "or",
    "with", "who", "that", "does", "is", "are", "was", "were", "their", "this", "account",
    "details", "profile", "profiles", "info", "information", "page", "user", "person",
    "please", "can", "you", "all", "about", "recent", "posts", "bio", "followers",
    "works", "working", "based", "located", "near", "handle", "username", "official",
    "job", "role", "company", "location", "entity", "name",
    *_PLATFORM_WORDS,
}

_JOB_MODIFIERS = {
    "ai", "ml", "machine", "learning", "deep", "product", "software", "senior", "sr",
    "junior", "jr", "staff", "principal", "lead", "head", "chief", "executive",
    "managing", "assistant", "associate", "ux", "ui", "ux/ui", "data", "cloud",
    "devops", "frontend", "front-end", "backend", "back-end", "fullstack", "full-stack",
    "full", "stack", "mobile", "ios", "android", "web", "graphic", "visual", "brand",
    "digital", "marketing", "growth", "sales", "business", "operations", "project",
    "program", "technical", "tech", "research", "financial", "creative", "content",
    "social", "media", "video", "film", "music", "fashion", "independent", "freelance",
}

_JOB_HEADS = {
    "ceo", "cto", "cfo", "coo", "cmo", "cio", "cpo", "founder", "co-founder", "cofounder",
    "owner", "partner", "president", "vp", "vice", "director", "manager", "lead",
    "engineer", "developer", "programmer", "architect", "designer", "researcher",
    "scientist", "analyst", "consultant", "specialist", "coordinator", "strategist",
    "marketer", "recruiter", "advisor", "professor", "lecturer", "teacher", "instructor",
    "coach", "mentor", "doctor", "physician", "nurse", "lawyer", "attorney", "accountant",
    "creator", "youtuber", "influencer", "streamer", "podcaster", "blogger", "vlogger",
    "photographer", "videographer", "filmmaker", "artist", "illustrator", "animator",
    "writer", "author", "journalist", "editor", "reporter", "producer", "musician",
    "singer", "rapper", "dj", "actor", "actress", "comedian", "athlete", "player",
    "model", "chef", "entrepreneur", "investor", "vc", "student", "intern",
}

_SYSTEM_PROMPT = """You extract structured entity-resolution columns from a user's scraping prompt.
Return ONLY valid JSON with these exact keys:
{
  "entity": "person or brand name only (no job title, company, or location)",
  "possible_handle": "username/handle without @ if mentioned, else empty",
  "job": "job title, profession, or role only (e.g. CEO, AI Product Designer)",
  "company": "company or organization name only",
  "location": "city, state, or country only",
  "website_domain": "domain if mentioned (e.g. acme.com)",
  "platforms": ["instagram", "linkedin", "tiktok", "twitter", "facebook", "website"],
  "requested_fields": ["bio", "followers", "posts", "contact", "location"]
}"""


class QueryExpander:
    """Extracts disambiguation clues into clean columns and builds multi-query SERP plans."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client

    async def expand(
        self,
        prompt: str,
        explicit_platforms: list[Platform] | None = None,
        overrides: dict[str, str] | None = None,
        wide_search: bool = False,
    ) -> ExtractedClues:
        """Parse prompt into structured ExtractedClues columns + targeted SERP queries."""
        exact_urls: list[str] = []
        for raw_url in extract_urls_from_text(prompt):
            norm = normalize_profile_url(raw_url)
            exact_urls.append(norm[1] if norm else raw_url)

        clues = await self._extract_clues(
            prompt, exact_urls, explicit_platforms or [], overrides or {}
        )
        clues.search_queries = self.build_search_queries(clues, wide_search=wide_search)
        return clues

    async def _extract_clues(
        self,
        prompt: str,
        exact_urls: list[str],
        explicit_platforms: list[Platform],
        overrides: dict[str, str],
    ) -> ExtractedClues:
        heuristic = self._heuristic_extract(prompt, exact_urls, explicit_platforms)

        entity = heuristic.entity_name
        handle = heuristic.possible_handle
        job = heuristic.role_or_niche
        company = heuristic.company
        location = heuristic.location
        website_domain = heuristic.website_domain
        platforms = heuristic.platforms
        requested_fields = heuristic.requested_fields

        if self.llm and self.llm.is_configured:
            llm_data = await self.llm.json_completion(_SYSTEM_PROMPT, prompt)
            if llm_data:
                entity = str(llm_data.get("entity") or llm_data.get("entity_name") or entity).strip()
                handle = str(llm_data.get("possible_handle") or handle).lstrip("@").strip()
                job = str(llm_data.get("job") or llm_data.get("role_or_niche") or job).strip()
                company = str(llm_data.get("company") or company).strip()
                location = str(llm_data.get("location") or location).strip()
                website_domain = str(llm_data.get("website_domain") or website_domain).strip()

                if not explicit_platforms:
                    parsed_plats: list[Platform] = []
                    for item in llm_data.get("platforms", []):
                        try:
                            p = Platform(str(item).lower())
                            if p not in parsed_plats and p != Platform.UNKNOWN:
                                parsed_plats.append(p)
                        except ValueError:
                            continue
                    if parsed_plats:
                        platforms = parsed_plats

                if isinstance(llm_data.get("requested_fields"), list) and llm_data["requested_fields"]:
                    requested_fields = [str(f) for f in llm_data["requested_fields"]]

        # Explicit user column overrides always win
        if overrides.get("entity", "").strip():
            entity = overrides["entity"].strip()
        if overrides.get("handle", "").strip():
            handle = overrides["handle"].lstrip("@").strip()
        if overrides.get("job", "").strip():
            job = overrides["job"].strip()
        if overrides.get("company", "").strip():
            company = overrides["company"].strip()
        if overrides.get("location", "").strip():
            location = overrides["location"].strip()
        if overrides.get("website_domain", "").strip():
            website_domain = overrides["website_domain"].strip().lower()

        return ExtractedClues(
            raw_prompt=prompt,
            entity=entity,
            entity_name=entity,
            possible_handle=handle,
            job=job,
            role_or_niche=job,
            company=company,
            location=location,
            website_domain=website_domain,
            platforms=platforms,
            requested_fields=requested_fields,
            exact_urls=exact_urls,
        )

    def _heuristic_extract(
        self,
        prompt: str,
        exact_urls: list[str],
        explicit_platforms: list[Platform],
    ) -> ExtractedClues:
        padded = f" {prompt.lower()} "

        platforms: list[Platform] = list(explicit_platforms)
        if not platforms:
            for url in exact_urls:
                p = detect_platform(url)
                if p not in (Platform.UNKNOWN, Platform.LINK_HUB) and p not in platforms:
                    platforms.append(p)
            for plat, kws in _PLATFORM_KEYWORDS.items():
                if any(kw in padded for kw in kws) and plat not in platforms:
                    platforms.append(plat)
        if not platforms:
            platforms = [Platform.INSTAGRAM, Platform.LINKEDIN, Platform.TWITTER]

        handle_match = re.search(r"@([A-Za-z0-9._-]{2,40})", prompt)
        possible_handle = handle_match.group(1) if handle_match else ""

        domain_match = re.search(
            r"\b([a-zA-Z0-9-]+\.(?:com|io|ai|co|org|net|dev|app|design))\b", prompt
        )
        website_domain = ""
        if domain_match:
            candidate_dom = domain_match.group(1).lower()
            if not any(
                s in candidate_dom
                for s in (
                    "instagram.com",
                    "linkedin.com",
                    "tiktok.com",
                    "x.com",
                    "twitter.com",
                    "facebook.com",
                )
            ):
                website_domain = candidate_dom

        requested_fields: list[str] = []
        for field, kws in _FIELD_KEYWORDS.items():
            if any(kw in padded for kw in kws):
                requested_fields.append(field)
        if not requested_fields:
            requested_fields = ["bio", "followers", "contact"]

        # Work on cleaned text for entity / job / company / location separation
        working = re.sub(r"https?://\S+", " ", prompt)
        working = re.sub(r"@[A-Za-z0-9._-]+", " ", working)
        if website_domain:
            working = re.sub(re.escape(website_domain), " ", working, flags=re.IGNORECASE)

        # Support explicit inline key:value syntax first (e.g., "job: designer location: seattle")
        kv_values: dict[str, str] = {}
        for key in ("entity", "name", "job", "role", "company", "org", "location", "city"):
            m = re.search(
                rf"\b{key}\s*[:=]\s*([^,;\n]+?)(?=\s+\b(?:entity|name|job|role|company|org|location|city|on)\s*[:=]|[,;\n]|$)",
                working,
                flags=re.IGNORECASE,
            )
            if m:
                kv_values[key] = m.group(1).strip()
                working = working.replace(m.group(0), " ")

        # Strip trailing/embedded platform phrases ("on instagram and linkedin", "from x")
        working = re.sub(
            r"\b(?:on|via|from)\s+(?:instagram|insta|ig|linkedin|tiktok|twitter|x|facebook|fb|website)(?:\s*(?:,|and|&)\s*(?:instagram|insta|ig|linkedin|tiktok|twitter|x|facebook|fb|website))*\b",
            " ",
            working,
            flags=re.IGNORECASE,
        )

        # Case-insensitive Location extraction
        location = kv_values.get("location") or kv_values.get("city") or ""
        if not location:
            loc_match = re.search(
                r"\b(?:based\s+in|located\s+in|from|in|near)\s+([A-Za-z][A-Za-z.\s-]{1,28}?)(?=\s+(?:at|on|for|who|with|working|works|and|,|;|$)|$)",
                working,
                flags=re.IGNORECASE,
            )
            if loc_match:
                cand_loc = loc_match.group(1).strip(" ,.-")
                loc_words = [w for w in cand_loc.split() if w.lower() not in _PLATFORM_WORDS]
                if loc_words and loc_words[0].lower() not in _JOB_HEADS:
                    location = self._smart_title(" ".join(loc_words[:3]))
                    working = working.replace(loc_match.group(0), " ", 1)

        # Case-insensitive Company extraction
        company = kv_values.get("company") or kv_values.get("org") or ""
        if not company:
            comp_match = re.search(
                r"\b(?:working\s+at|works\s+at|employed\s+at|at|of)\s+([A-Za-z0-9&._-]+(?:\s+[A-Za-z0-9&._-]+)?)(?=\s+(?:in|on|for|who|with|and|,|;|$)|$)",
                working,
                flags=re.IGNORECASE,
            )
            if comp_match:
                cand_comp = comp_match.group(1).strip(" ,.-")
                comp_words = [w for w in cand_comp.split() if w.lower() not in _STOPWORDS]
                if comp_words:
                    company = self._smart_title(" ".join(comp_words[:2]))
                    working = working.replace(comp_match.group(0), " ", 1)

        # Job / Role extraction from remaining tokens
        job = kv_values.get("job") or kv_values.get("role") or ""
        tokens = re.findall(r"[A-Za-z0-9.&'/-]+", working)
        job_indices: set[int] = set()
        if not job:
            for idx, tok in enumerate(tokens):
                low = tok.lower().strip(".,")
                if low in _JOB_HEADS:
                    job_indices.add(idx)
                    # Include up to 2 preceding modifiers (e.g., "AI product designer")
                    back = idx - 1
                    steps = 0
                    while back >= 0 and steps < 3:
                        prev_low = tokens[back].lower().strip(".,")
                        if prev_low in _JOB_MODIFIERS or prev_low in _JOB_HEADS:
                            job_indices.add(back)
                            back -= 1
                            steps += 1
                        else:
                            break
            if job_indices:
                job_words = [tokens[i] for i in sorted(job_indices)]
                job = " ".join(job_words)

        # Entity extraction: remaining meaningful non-stopword, non-job tokens
        entity_name = kv_values.get("entity") or kv_values.get("name") or ""
        if not entity_name:
            remaining_tokens = [
                tok
                for idx, tok in enumerate(tokens)
                if idx not in job_indices
                and tok.lower() not in _STOPWORDS
                and len(tok) > 1
            ]
            # Prefer capitalized contiguous span within remaining text if available
            remaining_str = " ".join(remaining_tokens)
            cap_matches = re.findall(
                r"\b([A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,2})\b", remaining_str
            )
            for span in cap_matches:
                if span.lower() not in _STOPWORDS:
                    entity_name = span
                    break
            if not entity_name and remaining_tokens:
                entity_name = self._smart_title(" ".join(remaining_tokens[:3]))

        if not entity_name and possible_handle:
            entity_name = possible_handle

        return ExtractedClues(
            raw_prompt=prompt,
            entity=entity_name,
            entity_name=entity_name,
            possible_handle=possible_handle,
            job=job,
            role_or_niche=job,
            company=company,
            location=location,
            website_domain=website_domain,
            platforms=platforms,
            requested_fields=requested_fields,
            exact_urls=exact_urls,
        )

    @staticmethod
    def _smart_title(text: str) -> str:
        """Title-case lowercase text while preserving existing mixed/upper acronyms."""
        words = text.split()
        out: list[str] = []
        for w in words:
            if w.isupper() and len(w) <= 5:
                out.append(w)
            elif w.islower():
                out.append(w.capitalize())
            else:
                out.append(w)
        return " ".join(out)

    @staticmethod
    def build_search_queries(
        clues: ExtractedClues, wide_search: bool = False
    ) -> dict[str, list[str]]:
        """Build multi-angle (high-precision + high-recall + handle) SERP queries."""
        subject = clues.entity_name or clues.possible_handle or clues.website_domain
        if not subject:
            return {}

        quoted_subject = f'"{subject}"' if " " in subject else subject
        compact_handle = re.sub(r"[^a-z0-9]", "", subject.lower())
        dotted_handle = re.sub(r"\s+", ".", subject.lower().strip())

        context_parts = [t for t in (clues.job or clues.role_or_niche, clues.company, clues.location) if t]
        # Keep context unquoted so partial wording differences still match!
        context_str = " ".join(context_parts[:3])
        anchor_str = " ".join(t for t in (clues.company, clues.location) if t)

        queries: dict[str, list[str]] = {
            "broad": [f"{quoted_subject} {context_str}".strip()]
        }
        if wide_search:
            queries["broad"].append(f"{quoted_subject} {anchor_str} official profile".strip())
            queries["broad"].append(f"site:linktr.ee {quoted_subject}".strip())

        site_prefixes: dict[Platform, str] = {
            Platform.INSTAGRAM: "site:instagram.com",
            Platform.LINKEDIN: "site:linkedin.com/in",
            Platform.TIKTOK: "site:tiktok.com/@",
            Platform.TWITTER: "site:x.com",
            Platform.FACEBOOK: "site:facebook.com",
        }

        for platform in clues.platforms:
            if platform in site_prefixes:
                prefix = site_prefixes[platform]
                plat_queries: list[str] = []

                # 1. Precision query: entity + unquoted job/company/location clues
                if context_str:
                    plat_queries.append(f"{prefix} {quoted_subject} {context_str}".strip())
                # 2. Anchor query: entity + company/location (or bare entity) for higher recall
                if anchor_str and anchor_str != context_str:
                    plat_queries.append(f"{prefix} {quoted_subject} {anchor_str}".strip())
                else:
                    plat_queries.append(f"{prefix} {quoted_subject}".strip())

                # 3. Handle query (explicit handle or derived username slug)
                if clues.possible_handle:
                    plat_queries.append(f"{prefix} {clues.possible_handle}")
                elif wide_search and compact_handle and compact_handle != subject.lower():
                    plat_queries.append(f"{prefix} {compact_handle} OR {dotted_handle}")

                # Deduplicate while preserving order
                seen: set[str] = set()
                queries[platform.value] = [
                    q for q in plat_queries if not (q in seen or seen.add(q))
                ]
            elif platform == Platform.WEBSITE:
                if clues.website_domain:
                    queries["website"] = [f"site:{clues.website_domain} {quoted_subject}".strip()]
                else:
                    queries["website"] = [
                        f"{quoted_subject} official website {anchor_str or context_str}".strip()
                    ]

        return queries
