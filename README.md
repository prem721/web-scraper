# AI Web Scraping & Entity Resolution Agent

A prompt-driven, multi-platform scraping agent supporting **Instagram, LinkedIn, TikTok, X/Twitter, Facebook, and arbitrary websites**, built with an **Agentic Router + 5-Stage Entity Resolution Pipeline + Tiered Retrieval Adapters**.

## Architecture

1. **5-Stage Entity Resolution & Ranking (`app/discovery/`):**
   - **Stage 1 (`query_expander.py`):** Extracts clues (`entity_name`, `possible_handle`, `role_or_niche`, `company`, `location`, `website_domain`, `platforms`) and generates platform-scoped SERP queries.
   - **Stage 2 (`search_sources.py`):** Multi-source candidate retrieval via SERP APIs (Serper / Tavily / DuckDuckGo fallback), official website outbound social link crawling, and Link-in-Bio (Linktree / Beacons) cross-platform pivoting.
   - **Stage 3 (`enricher.py`):** Lightweight `<head>` (`og:*`, `application/ld+json`, `rel="me"`) enrichment for top candidates.
   - **Stage 4 (`ranker.py`):** Hybrid scoring combining fuzzy name/handle similarity (`rapidfuzz` or Jaro-Winkler fallback), bio clue matching, authority signals, cross-platform link-graph boost, parody/fan penalties, and optional LLM-as-a-Judge re-ranking.
   - **Stage 5 (`ranker.py`):** Confidence-gated UX (`>= 0.85` auto-select, `0.45–0.84` top 3–5 suggestions for user confirmation, `< 0.45` request extra clues).
2. **Tiered Retrieval Pipeline (`app/adapters/`):**
   - **Tier 1 (`official_api.py`):** Official platform APIs (X API v2, Instagram Graph API hook).
   - **Tier 2 (`managed_social.py`):** Managed social extraction via Apify Actors.
   - **Tier 3 (`headless_browser.py`):** Optional Playwright rendering for JS-heavy SPAs.
   - **Tier 4 (`static_http.py`):** Rate-limited `httpx` + clean Markdown + metadata extraction with graceful fallback to search snippets when login walls/CAPTCHAs are encountered.
3. **Core Infrastructure (`app/core/`):**
   - `SQLiteTTLCache` (`cache.py`)
   - `DomainRateLimiter` (`rate_limiter.py`) with per-domain token buckets and `Retry-After` backoff
   - `RobotsComplianceChecker` & `detect_access_gate` (`compliance.py`)

## Quickstart

```bash
cd ai_scraping_agent
cp .env.example .env
pip install -e .[dev]
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the web dashboard, or run via CLI:

```bash
python -m app.cli "Find Sarah Chen AI product designer in Seattle on LinkedIn and Instagram"
```

## Running Tests

```bash
pytest -v
```
