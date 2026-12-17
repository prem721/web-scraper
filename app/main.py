"""FastAPI application exposing the AI scraping agent API and web dashboard."""

from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.agent.orchestrator import ScrapingOrchestrator
from app.config import Settings, get_settings
from app.schemas import AgentResponse, ScrapeRequest, SelectCandidateRequest

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="AI Web Scraping & Entity Resolution Agent",
    version="0.1.0",
    description=(
        "Prompt-driven multi-platform scraping agent with 5-stage entity resolution, "
        "confidence-gated suggestions, and tiered retrieval adapters."
    ),
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_orchestrator: ScrapingOrchestrator | None = None


def get_orchestrator(settings: Settings = Depends(get_settings)) -> ScrapingOrchestrator:
    """Singleton dependency returning the configured ScrapingOrchestrator."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ScrapingOrchestrator(settings)
    return _orchestrator


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    """Serve the interactive web dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>AI Web Scraping Agent API</h1><p>Visit /docs for OpenAPI UI.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health(settings: Settings = Depends(get_settings)) -> dict:
    """Report service health and active backend capabilities."""
    return {
        "status": "ok",
        "capabilities": {
            "llm_configured": bool(settings.llm_api_key.strip()),
            "serper_configured": bool(settings.serper_api_key.strip()),
            "tavily_configured": bool(settings.tavily_api_key.strip()),
            "apify_configured": bool(settings.apify_api_token.strip()),
            "x_api_configured": bool(settings.x_bearer_token.strip()),
            "playwright_enabled": settings.enable_playwright,
            "respect_robots_txt": settings.respect_robots_txt,
        },
    }


@app.post("/api/scrape", response_model=AgentResponse)
async def scrape_prompt(
    request: ScrapeRequest,
    orchestrator: ScrapingOrchestrator = Depends(get_orchestrator),
) -> AgentResponse:
    """Parse prompt, resolve profiles across platforms, and scrape confirmed matches."""
    return await orchestrator.run(request)


@app.post("/api/resolve", response_model=AgentResponse)
async def resolve_only(
    request: ScrapeRequest,
    orchestrator: ScrapingOrchestrator = Depends(get_orchestrator),
) -> AgentResponse:
    """Run Stage 1-5 entity resolution and return ranked suggestions without deep scraping."""
    resolve_req = request.model_copy(update={"deep_scrape": False})
    return await orchestrator.run(resolve_req)


@app.post("/api/select", response_model=AgentResponse)
async def select_candidates(
    request: SelectCandidateRequest,
    orchestrator: ScrapingOrchestrator = Depends(get_orchestrator),
) -> AgentResponse:
    """Scrape user-selected candidate URLs after disambiguation."""
    return await orchestrator.select_and_scrape(request)


@app.post("/api/cache/prune")
async def prune_cache(
    orchestrator: ScrapingOrchestrator = Depends(get_orchestrator),
) -> dict:
    """Delete expired SQLite cache entries."""
    removed = await orchestrator.cache.clear_expired()
    return {"removed_entries": removed}
