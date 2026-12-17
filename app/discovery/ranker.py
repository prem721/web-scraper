"""Stage 4 & Stage 5: Hybrid Scoring, Optional LLM Re-Ranker, and Confidence Gating."""

import math
import re
from urllib.parse import urlparse

from app.config import Settings
from app.core.llm_client import LLMClient
from app.discovery.html_utils import extract_profile_columns, same_root_domain
from app.schemas import (
    CandidateProfile,
    ExtractedClues,
    Platform,
    PlatformResolution,
    ScoreBreakdown,
)

try:
    from rapidfuzz import fuzz as _rf_fuzz  # type: ignore
except ImportError:  # pragma: no cover - pure Python fallback
    _rf_fuzz = None


_PARODY_KEYWORDS = (
    "fanpage",
    "fan page",
    "fan account",
    "unofficial",
    "parody",
    "updates",
    "archive",
    "backup",
    "daily",
    "stan",
    "tribute",
    "meme",
)


def _jaro_winkler(s1: str, s2: str) -> float:
    """Pure-Python Jaro-Winkler similarity in [0.0, 1.0]."""
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    max_dist = max(len1, len2) // 2 - 1
    if max_dist < 0:
        max_dist = 0

    m1 = [False] * len1
    m2 = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - max_dist)
        end = min(i + max_dist + 1, len2)
        for j in range(start, end):
            if not m2[j] and s1[i] == s2[j]:
                m1[i] = True
                m2[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0

    t = 0
    k = 0
    for i in range(len1):
        if m1[i]:
            while not m2[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
    jaro = (matches / len1 + matches / len2 + (matches - t / 2) / matches) / 3.0

    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break
    return jaro + 0.1 * prefix * (1.0 - jaro)


def fuzzy_similarity(a: str, b: str, require_token_coverage: bool = False) -> float:
    """Return normalized fuzzy similarity [0.0, 1.0] with multi-token coverage guard."""
    a_clean = re.sub(r"[^a-z0-9]+", " ", a.lower()).strip()
    b_clean = re.sub(r"[^a-z0-9]+", " ", b.lower()).strip()
    if not a_clean or not b_clean:
        return 0.0

    tokens_a = a_clean.split()
    tokens_b = b_clean.split()

    if _rf_fuzz is not None:
        base = max(
            _rf_fuzz.token_sort_ratio(a_clean, b_clean) / 100.0,
            _rf_fuzz.ratio(a_clean.replace(" ", ""), b_clean.replace(" ", "")) / 100.0,
        )
    else:
        jw = _jaro_winkler(a_clean.replace(" ", ""), b_clean.replace(" ", ""))
        overlap = len(set(tokens_a) & set(tokens_b)) / max(1, len(set(tokens_a) | set(tokens_b)))
        base = max(jw, overlap)

    # Guard against partial first-name-only false positives (e.g. "Sarah Chen" vs "Sarah Jenkins")
    if require_token_coverage and len(tokens_a) >= 2:
        matched = 0
        for ta in tokens_a:
            if any(_jaro_winkler(ta, tb) >= 0.85 for tb in tokens_b):
                matched += 1
        coverage = matched / len(tokens_a)
        if coverage < 1.0:
            base = min(base, 0.35 + 0.40 * coverage)

    return round(base, 4)


def _clean_title_for_match(raw_name: str) -> str:
    cleaned = raw_name.strip()
    for sep in (" • ", " (@", " | ", " - ", " — ", " on X:", " on Instagram"):
        if sep in cleaned:
            cleaned = cleaned.split(sep)[0].strip()
    return cleaned


_JUDGE_SYSTEM_PROMPT = """You are an entity-resolution re-ranker.
Given the user's prompt and up to 8 candidate profiles, score each candidate from 0.0 to 1.0 for how likely it matches the exact target entity (matching name, job, company, and location), and give a concise 1-line match_reason.
Return ONLY valid JSON:
{
  "rankings": [
    {"candidate_id": "...", "confidence": 0.92, "match_reason": "..."}
  ]
}"""


class HybridCandidateRanker:
    """Scores, re-ranks, and applies Stage 5 confidence thresholds per platform."""

    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm = llm_client

    async def rank_and_decide(
        self,
        clues: ExtractedClues,
        candidates_by_platform: dict[Platform, list[CandidateProfile]],
        auto_select_top: bool = False,
        bot_find: bool = False,
    ) -> list[PlatformResolution]:
        """Score all candidates, build cross-platform graph bonus, and emit confidence decisions."""
        domain_counts: dict[str, int] = {}
        for cands in candidates_by_platform.values():
            seen_per_platform: set[str] = set()
            for cand in cands:
                dom = self._extract_host(cand.external_url)
                if dom and dom not in seen_per_platform:
                    domain_counts[dom] = domain_counts.get(dom, 0) + 1
                    seen_per_platform.add(dom)

        resolutions: list[PlatformResolution] = []
        for platform in clues.platforms:
            cands = list(candidates_by_platform.get(platform, []))
            if not cands:
                resolutions.append(
                    PlatformResolution(
                        platform=platform,
                        decision="needs_clues",
                        suggestions=[],
                        message=(
                            f"No {platform.value} candidates found for "
                            f"'{clues.entity_name or clues.possible_handle}'. "
                            "Refine entity, job, company, or location in Bot Find."
                        ),
                    )
                )
                continue

            for cand in cands:
                self._score_deterministic(cand, clues, domain_counts)

            cands.sort(key=lambda c: c.score, reverse=True)
            top_slice = cands[: (8 if bot_find else 5)]

            if self.llm and self.llm.is_configured and len(top_slice) > 0:
                await self._apply_llm_reranker(clues, top_slice)
                top_slice.sort(key=lambda c: c.score, reverse=True)

            resolutions.append(
                self._decide_confidence_gate(
                    platform, top_slice, auto_select_top, bot_find
                )
            )

        return resolutions

    def _score_deterministic(
        self,
        cand: CandidateProfile,
        clues: ExtractedClues,
        domain_counts: dict[str, int],
    ) -> None:
        # Ensure structured columns are populated on the candidate
        cols = extract_profile_columns(
            display_name=cand.display_name,
            bio=cand.bio or cand.snippet,
        )
        cand.entity = cand.entity or cols["entity"]
        cand.job = cand.job or cols["job"]
        cand.company = cand.company or cols["company"]
        cand.location = cand.location or cols["location"]

        # 1. Fuzzy Name & Handle Match (weight: 0.50)
        target_name = clues.entity_name or clues.possible_handle
        clean_cand_name = _clean_title_for_match(cand.entity or cand.display_name)
        name_sim = (
            fuzzy_similarity(target_name, clean_cand_name, require_token_coverage=True)
            if target_name and clean_cand_name
            else 0.0
        )

        handle_targets = [h for h in (clues.possible_handle,) if h]
        if clues.entity_name:
            compact = re.sub(r"[^a-z0-9]", "", clues.entity_name.lower())
            dotted = re.sub(r"\s+", ".", clues.entity_name.lower().strip())
            underscored = re.sub(r"\s+", "_", clues.entity_name.lower().strip())
            handle_targets.extend([compact, dotted, underscored])

        handle_sim = 0.0
        clean_handle = cand.handle.lstrip("@").lower()
        for ht in handle_targets:
            if ht and clean_handle:
                # Exact or very close handle match
                sim = fuzzy_similarity(ht, clean_handle, require_token_coverage=False)
                if clean_handle == ht.lower():
                    sim = 1.0
                handle_sim = max(handle_sim, sim)

        fuzzy_score = max(name_sim, handle_sim)

        # 2. Bio / Context Clue Match (weight: 0.25)
        haystack = f"{cand.display_name} {cand.job} {cand.company} {cand.location} {cand.bio} {cand.snippet}".lower()
        raw_clues = [
            (clues.job or clues.role_or_niche),
            clues.company,
            clues.location,
            clues.website_domain,
        ]
        clue_units = [c.strip().lower() for c in raw_clues if c and c.strip()]
        matched_clues: list[str] = []
        partial_hits = 0.0

        for unit in clue_units:
            if unit in haystack:
                matched_clues.append(unit)
                partial_hits += 1.0
            else:
                unit_tokens = [t for t in unit.split() if len(t) > 2]
                if unit_tokens:
                    tok_matched = sum(1 for t in unit_tokens if t in haystack)
                    if tok_matched > 0:
                        partial_hits += tok_matched / len(unit_tokens)
                        matched_clues.append(unit)

        if clue_units:
            bio_score = min(1.0, partial_hits / len(clue_units))
        else:
            bio_score = 0.5 if fuzzy_score >= 0.75 else 0.25

        # 3. Authority Signals (weight: 0.15)
        auth_score = 0.0
        if cand.verified:
            auth_score += 0.45
        if cand.followers and cand.followers > 0:
            auth_score += min(0.45, math.log10(cand.followers + 1) / 14.0)
        if cand.source in ("official_site_link", "link_hub"):
            auth_score += 0.65
        if clues.website_domain and same_root_domain(cand.external_url, clues.website_domain):
            auth_score += 0.55
        auth_score = min(1.0, auth_score)

        # 4. Cross-Platform Link Graph Bonus (weight: 0.10)
        dom = self._extract_host(cand.external_url)
        graph_score = 0.0
        if dom and domain_counts.get(dom, 0) >= 2:
            graph_score = 1.0
        elif cand.source in ("official_site_link", "link_hub"):
            graph_score = 0.8

        # 5. Parody Penalty + Explicit Clue Mismatch Penalty
        penalty = 0.0
        handle_and_bio = f"{cand.handle} {cand.display_name} {cand.bio}".lower()
        if any(kw in handle_and_bio for kw in _PARODY_KEYWORDS):
            penalty += 0.35

        # If user specified location or company, and candidate declares a DIFFERENT one without mentioning target
        if clues.location and cand.location and clues.location.lower() not in cand.location.lower() and clues.location.lower() not in haystack:
            penalty += 0.15
        if clues.company and cand.company and clues.company.lower() not in cand.company.lower() and clues.company.lower() not in haystack:
            penalty += 0.15

        total = (
            0.50 * fuzzy_score
            + 0.25 * bio_score
            + 0.15 * auth_score
            + 0.10 * graph_score
            - penalty
        )
        total = max(0.0, min(1.0, round(total, 4)))

        cand.score = total
        cand.score_breakdown = ScoreBreakdown(
            fuzzy_name_handle=round(fuzzy_score, 3),
            bio_context_match=round(bio_score, 3),
            authority_signal=round(auth_score, 3),
            cross_platform_graph=round(graph_score, 3),
            parody_penalty=round(penalty, 3),
            total_score=total,
        )

        reasons: list[str] = []
        if cand.source == "official_site_link":
            reasons.append("linked directly from official website")
        elif cand.source == "link_hub":
            reasons.append("verified via Link-in-Bio hub")
        if handle_sim >= 0.85:
            reasons.append(f"strong handle match (@{cand.handle})")
        elif name_sim >= 0.80:
            reasons.append(f"name matches '{clean_cand_name}'")
        if matched_clues:
            reasons.append(f"matches clues: {', '.join(matched_clues[:3])}")
        if cand.verified:
            reasons.append("verified account")
        if penalty > 0:
            reasons.append("parody or clue mismatch penalty")
        cand.match_reason = "; ".join(reasons).capitalize() or "Search snippet match"

    async def _apply_llm_reranker(
        self, clues: ExtractedClues, candidates: list[CandidateProfile]
    ) -> None:
        if not self.llm:
            return
        payload = {
            "user_prompt": clues.raw_prompt,
            "target_columns": {
                "entity": clues.entity_name,
                "job": clues.job,
                "company": clues.company,
                "location": clues.location,
            },
            "candidates": [
                {
                    "candidate_id": c.candidate_id,
                    "platform": c.platform.value,
                    "handle": c.handle,
                    "display_name": c.display_name,
                    "job": c.job,
                    "company": c.company,
                    "location": c.location,
                    "bio": c.bio[:300],
                    "external_url": c.external_url,
                    "verified": c.verified,
                    "followers": c.followers,
                    "source": c.source,
                }
                for c in candidates
            ],
        }
        res = await self.llm.json_completion(
            _JUDGE_SYSTEM_PROMPT, str(payload), temperature=0.0
        )
        if not res or not isinstance(res.get("rankings"), list):
            return
        by_id = {c.candidate_id: c for c in candidates}
        for item in res["rankings"]:
            cid = str(item.get("candidate_id", ""))
            cand = by_id.get(cid)
            if not cand:
                continue
            try:
                judge = max(0.0, min(1.0, float(item.get("confidence", cand.score))))
            except (TypeError, ValueError):
                continue
            cand.score_breakdown.llm_judge_score = round(judge, 3)
            cand.score = round(0.45 * cand.score + 0.55 * judge, 4)
            cand.score_breakdown.total_score = cand.score
            reason = str(item.get("match_reason", "")).strip()
            if reason:
                cand.match_reason = reason

    def _decide_confidence_gate(
        self,
        platform: Platform,
        ranked: list[CandidateProfile],
        auto_select_top: bool,
        bot_find: bool,
    ) -> PlatformResolution:
        top = ranked[0]
        second_score = ranked[1].score if len(ranked) > 1 else 0.0
        gap = top.score - second_score

        if bot_find:
            return PlatformResolution(
                platform=platform,
                decision="disambiguate",
                selected=top if top.score >= self.settings.confidence_auto_select else None,
                suggestions=ranked,
                message=(
                    f"Bot Find surfaced {len(ranked)} {platform.value} candidate(s). "
                    "Review or select the exact profile below."
                ),
            )

        if top.score >= self.settings.confidence_auto_select and (
            len(ranked) == 1 or gap >= self.settings.confidence_min_gap
        ):
            return PlatformResolution(
                platform=platform,
                decision="auto_selected",
                selected=top,
                suggestions=ranked,
                message=f"Auto-selected @{top.handle} ({int(top.score * 100)}% confidence).",
            )

        if top.score >= self.settings.confidence_disambiguate:
            if auto_select_top:
                return PlatformResolution(
                    platform=platform,
                    decision="auto_selected",
                    selected=top,
                    suggestions=ranked,
                    message=f"Auto-selected top suggestion @{top.handle} ({int(top.score * 100)}% match).",
                )
            return PlatformResolution(
                platform=platform,
                decision="disambiguate",
                selected=None,
                suggestions=ranked,
                message=(
                    f"Found {len(ranked)} possible {platform.value} matches. "
                    "Select the right profile or refine clues in Bot Find."
                ),
            )

        return PlatformResolution(
            platform=platform,
            decision="needs_clues",
            selected=None,
            suggestions=ranked,
            message=(
                f"Low confidence for {platform.value} (best match {int(top.score * 100)}%). "
                "Refine Entity, Job, Company, or Location and re-run Bot Find."
            ),
        )

    @staticmethod
    def _extract_host(url: str) -> str:
        if not url:
            return ""
        return urlparse(url).netloc.lower().removeprefix("www.")
