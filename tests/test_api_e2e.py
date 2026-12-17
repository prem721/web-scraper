"""End-to-end FastAPI tests with mocked network retrieval."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.orchestrator import ScrapingOrchestrator
from app.config import Settings
from app.main import app, get_orchestrator
from app.schemas import (
    CandidateProfile,
    Platform,
    RetrievalTier,
    ScrapeStatus,
    UnifiedProfileResult,
)


def _build_test_orchestrator(tmp_path: Path) -> ScrapingOrchestrator:
    settings = Settings(
        cache_db_path=str(tmp_path / "api_test.sqlite3"),
        respect_robots_txt=False,
    )
    orch = ScrapingOrchestrator(settings)

    async def fake_discover(clues, max_per_platform=8, wide_search=False):
        return {
            Platform.INSTAGRAM: [
                CandidateProfile(
                    candidate_id="ig_a",
                    platform=Platform.INSTAGRAM,
                    handle="sarahchen.design",
                    url="https://www.instagram.com/sarahchen.design",
                    display_name="Sarah Chen",
                    bio="AI Product Designer in Seattle",
                    source="serp",
                ),
                CandidateProfile(
                    candidate_id="ig_b",
                    platform=Platform.INSTAGRAM,
                    handle="sarahchen_art",
                    url="https://www.instagram.com/sarahchen_art",
                    display_name="Sarah Chen Art",
                    bio="Watercolor artist",
                    source="serp",
                ),
            ]
        }

    async def fake_enrich(cands_by_plat, max_to_enrich_per_platform=5):
        return cands_by_plat

    async def fake_retrieve(url, requested_fields, candidate=None, use_cache=True):
        return UnifiedProfileResult(
            platform=Platform.WEBSITE if "example.com" in url else Platform.INSTAGRAM,
            handle=candidate.handle if candidate else "example.com",
            url=url,
            display_name="Sarah Chen" if "instagram" in url else "Example Domain",
            bio="Mocked extraction result",
            tier_used=RetrievalTier.STATIC_HTTP,
            status=ScrapeStatus.OK,
        )

    orch.retriever.discover_candidates = fake_discover  # type: ignore[method-assign]
    orch.enricher.enrich_candidates = fake_enrich  # type: ignore[method-assign]
    orch.router.retrieve = fake_retrieve  # type: ignore[method-assign]
    return orch


def test_health_and_dashboard_endpoints(tmp_path: Path):
    orch = _build_test_orchestrator(tmp_path)
    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        home = client.get("/")
        assert home.status_code == 200
        assert "AI Web Scraping & Entity Resolution Agent" in home.text

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
    finally:
        app.dependency_overrides.clear()


def test_disambiguation_and_selection_flow(tmp_path: Path):
    orch = _build_test_orchestrator(tmp_path)
    app.dependency_overrides[get_orchestrator] = lambda: orch
    try:
        client = TestClient(app)
        # 1. Resolve prompt -> medium confidence triggers disambiguation suggestions
        resp = client.post(
            "/api/resolve",
            json={
                "prompt": "Find Sarah Chen AI product designer in Seattle on Instagram",
                "platforms": ["instagram"],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["needs_user_selection"] is True
        ig_res = body["resolutions"][0]
        assert ig_res["decision"] == "disambiguate"
        assert ig_res["suggestions"][0]["handle"] == "sarahchen.design"

        # 2. User selects candidate -> /api/select scrapes it
        pick_resp = client.post(
            "/api/select",
            json={
                "prompt": "Find Sarah Chen on Instagram",
                "selected_urls": [ig_res["suggestions"][0]["url"]],
            },
        )
        assert pick_resp.status_code == 200
        pick_body = pick_resp.json()
        assert len(pick_body["results"]) == 1
        assert pick_body["results"][0]["status"] == "ok"
        assert pick_body["results"][0]["display_name"] == "Sarah Chen"

        # 3. Direct URL prompt bypasses search and scrapes directly
        direct_resp = client.post(
            "/api/scrape",
            json={"prompt": "Scrape https://example.com"},
        )
        assert direct_resp.status_code == 200
        direct_body = direct_resp.json()
        assert direct_body["results"][0]["url"] == "https://example.com"

        # 4. Always-on Bot Find returns all candidates & formatted column records
        bot_resp = client.post(
            "/api/scrape",
            json={
                "prompt": "find sarah chen product designer in seattle on instagram",
                "bot_find": True,
                "platforms": ["instagram"],
            },
        )
        assert bot_resp.status_code == 200
        bot_body = bot_resp.json()
        assert bot_body["clues"]["entity"] == "Sarah Chen"
        assert bot_body["clues"]["job"].lower() == "product designer"
        assert bot_body["clues"]["location"] == "Seattle"
        assert len(bot_body["resolutions"][0]["suggestions"]) == 2
        assert len(bot_body["records"]) >= 2
        assert bot_body["records"][0]["entity"] == "Sarah Chen"
    finally:
        app.dependency_overrides.clear()
