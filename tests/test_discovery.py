"""Tests for URL normalization, query expansion, HTML parsing, and hybrid ranking."""

import asyncio

from app.config import Settings
from app.discovery.html_utils import parse_follower_count, parse_html_metadata
from app.discovery.query_expander import QueryExpander
from app.discovery.ranker import HybridCandidateRanker
from app.discovery.url_normalizer import normalize_profile_url
from app.schemas import CandidateProfile, ExtractedClues, Platform


def test_url_normalization_strips_noise_and_rejects_reserved():
    assert normalize_profile_url("https://www.instagram.com/nasa/reels/?igsh=abc") == (
        Platform.INSTAGRAM,
        "https://www.instagram.com/nasa",
        "nasa",
    )
    assert normalize_profile_url("https://twitter.com/elonmusk/status/12345") == (
        Platform.TWITTER,
        "https://x.com/elonmusk",
        "elonmusk",
    )
    assert normalize_profile_url("https://www.tiktok.com/@charli/video/98765?lang=en") == (
        Platform.TIKTOK,
        "https://www.tiktok.com/@charli",
        "charli",
    )
    assert normalize_profile_url("https://www.linkedin.com/in/sarah-chen/?trk=public") == (
        Platform.LINKEDIN,
        "https://www.linkedin.com/in/sarah-chen",
        "sarah-chen",
    )
    assert normalize_profile_url("https://linktr.ee/sarahchen") == (
        Platform.LINK_HUB,
        "https://linktr.ee/sarahchen",
        "sarahchen",
    )
    assert normalize_profile_url("https://www.instagram.com/explore/") is None
    assert normalize_profile_url("https://x.com/search?q=ai") is None


def test_query_expander_extracts_clues_and_serp_queries():
    expander = QueryExpander()
    clues = asyncio.run(
        expander.expand(
            "Find Sarah Chen AI product designer in Seattle on LinkedIn and Instagram"
        )
    )
    assert "Sarah Chen" in clues.entity_name
    assert clues.location == "Seattle"
    assert Platform.LINKEDIN in clues.platforms
    assert Platform.INSTAGRAM in clues.platforms
    assert "instagram" in clues.search_queries
    assert any("site:instagram.com" in q for q in clues.search_queries["instagram"])
    assert any("site:linkedin.com/in" in q for q in clues.search_queries["linkedin"])


def test_html_metadata_and_social_link_extraction():
    html = """
    <html>
      <head>
        <title>Acme AI</title>
        <meta property="og:title" content="Acme AI Official" />
        <meta property="og:description" content="Building AI tools. 12.5K Followers" />
        <link rel="me" href="https://x.com/acme_ai" />
        <script type="application/ld+json">
          {"@context": "https://schema.org", "@type": "Organization", "sameAs": ["https://instagram.com/acme_ai"]}
        </script>
      </head>
      <body>
        <h1>Welcome to Acme AI</h1>
        <p>Contact us at hello@acme.ai</p>
        <a href="https://www.linkedin.com/company/acme-ai/posts/">LinkedIn</a>
        <a href="https://linktr.ee/acmeai">Links</a>
      </body>
    </html>
    """
    meta = parse_html_metadata(html, "https://acme.ai")
    assert meta.og_title == "Acme AI Official"
    assert parse_follower_count(meta.og_description) == 12500
    assert "https://x.com/acme_ai" in meta.rel_me_links
    assert "https://www.instagram.com/acme_ai" in meta.social_links[Platform.INSTAGRAM]
    assert "https://www.linkedin.com/company/acme-ai" in meta.social_links[Platform.LINKEDIN]
    assert "https://linktr.ee/acmeai" in meta.link_hub_urls
    assert "Welcome to Acme AI" in meta.clean_markdown


def test_ranker_penalizes_parody_and_gates_confidence():
    settings = Settings()
    ranker = HybridCandidateRanker(settings)
    clues = ExtractedClues(
        raw_prompt="Find Sarah Chen AI product designer in Seattle on Instagram",
        entity_name="Sarah Chen",
        role_or_niche="AI product designer",
        location="Seattle",
        website_domain="sarahchen.design",
        platforms=[Platform.INSTAGRAM, Platform.TIKTOK],
    )

    official = CandidateProfile(
        candidate_id="c1",
        platform=Platform.INSTAGRAM,
        handle="sarahchen.design",
        url="https://www.instagram.com/sarahchen.design",
        display_name="Sarah Chen",
        bio="AI Product Designer in Seattle. Portfolio: sarahchen.design",
        external_url="https://sarahchen.design",
        followers=24000,
        verified=True,
        source="official_site_link",
    )
    parody = CandidateProfile(
        candidate_id="c2",
        platform=Platform.INSTAGRAM,
        handle="sarahchen_fanpage",
        url="https://www.instagram.com/sarahchen_fanpage",
        display_name="Sarah Chen Updates",
        bio="Unofficial fanpage & archive",
        followers=200,
        source="serp",
    )
    ambiguous_1 = CandidateProfile(
        candidate_id="c3",
        platform=Platform.TIKTOK,
        handle="sarahchen",
        url="https://www.tiktok.com/@sarahchen",
        display_name="Sarah Chen",
        bio="Design & tech",
        source="serp",
    )
    ambiguous_2 = CandidateProfile(
        candidate_id="c4",
        platform=Platform.TIKTOK,
        handle="sarah.chen_ux",
        url="https://www.tiktok.com/@sarah.chen_ux",
        display_name="Sarah Chen UX",
        bio="UX notes",
        source="serp",
    )

    resolutions = asyncio.run(
        ranker.rank_and_decide(
            clues,
            {
                Platform.INSTAGRAM: [parody, official],
                Platform.TIKTOK: [ambiguous_1, ambiguous_2],
            },
        )
    )

    ig_res = next(r for r in resolutions if r.platform == Platform.INSTAGRAM)
    assert ig_res.decision == "auto_selected"
    assert ig_res.selected is not None
    assert ig_res.selected.handle == "sarahchen.design"
    assert official.score > parody.score

    tt_res = next(r for r in resolutions if r.platform == Platform.TIKTOK)
    assert tt_res.decision == "disambiguate"
    assert len(tt_res.suggestions) == 2


def test_lowercase_prompt_columns_and_ddg_parser():
    from app.discovery.search_sources import MultiSourceRetriever

    expander = QueryExpander()
    clues = asyncio.run(
        expander.expand(
            "find sundar pichai ceo at google in mountain view on linkedin and instagram"
        )
    )
    assert clues.entity == "Sundar Pichai"
    assert clues.job.lower() == "ceo"
    assert clues.company.lower() == "google"
    assert clues.location.lower() == "mountain view"
    assert Platform.LINKEDIN in clues.platforms
    assert Platform.INSTAGRAM in clues.platforms

    # Attribute-order-agnostic DDG HTML parsing (href before class, div snippet)
    ddg_html = """
    <div class="result">
      <a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.linkedin.com%2Fin%2Fsundarpichai" class="result__a">Sundar Pichai - CEO - Google | LinkedIn</a>
      <div class="result__snippet">CEO at Google in Mountain View, CA.</div>
    </div>
    """
    hits = MultiSourceRetriever._parse_ddg_html(ddg_html)
    assert len(hits) == 1
    assert hits[0].url == "https://www.linkedin.com/in/sundarpichai"
    assert "CEO at Google" in hits[0].snippet


def test_partial_name_and_location_mismatch_penalized():
    settings = Settings()
    ranker = HybridCandidateRanker(settings)
    clues = ExtractedClues(
        raw_prompt="sarah chen product designer in seattle",
        entity="Sarah Chen",
        entity_name="Sarah Chen",
        job="product designer",
        role_or_niche="product designer",
        location="Seattle",
        platforms=[Platform.LINKEDIN],
    )
    right = CandidateProfile(
        candidate_id="right",
        platform=Platform.LINKEDIN,
        handle="sarah-chen-seattle",
        url="https://www.linkedin.com/in/sarah-chen-seattle",
        display_name="Sarah Chen - Product Designer - Figma | LinkedIn",
        bio="Product Designer @ Figma in Seattle, WA",
    )
    wrong = CandidateProfile(
        candidate_id="wrong",
        platform=Platform.LINKEDIN,
        handle="sarah-jenkins-nyc",
        url="https://www.linkedin.com/in/sarah-jenkins-nyc",
        display_name="Sarah Jenkins - Recruiter | LinkedIn",
        bio="Technical Recruiter in New York",
    )

    res = asyncio.run(
        ranker.rank_and_decide(clues, {Platform.LINKEDIN: [wrong, right]})
    )[0]
    assert res.suggestions[0].candidate_id == "right"
    assert right.score > wrong.score + 0.30
    assert right.location == "Seattle, WA"
    assert right.company == "Figma"
