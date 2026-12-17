"""CLI runner for the AI Web Scraping & Entity Resolution Agent."""

import argparse
import asyncio
import json
import sys

from app.agent.orchestrator import ScrapingOrchestrator
from app.schemas import Platform, ScrapeRequest, SelectCandidateRequest


async def _run_cli(args: argparse.Namespace) -> int:
    orchestrator = ScrapingOrchestrator()
    platforms: list[Platform] = []
    for p in args.platform or []:
        platforms.append(Platform(p.lower()))

    request = ScrapeRequest(
        prompt=args.prompt,
        platforms=platforms,
        auto_select_top=args.auto_select,
        bot_find=args.bot_find,
        use_cache=not args.no_cache,
    )
    response = await orchestrator.run(request)

    if response.needs_user_selection and not args.json and sys.stdin.isatty():
        chosen_urls: list[str] = []
        for res in response.resolutions:
            if res.decision == "disambiguate" and res.suggestions:
                print(f"\n[{res.platform.value.upper()}] {res.message}")
                for idx, cand in enumerate(res.suggestions, start=1):
                    pct = int(cand.score * 100)
                    print(
                        f"  {idx}. @{cand.handle} ({pct}% match) - {cand.display_name} "
                        f"[{cand.match_reason}] -> {cand.url}"
                    )
                pick = input("Select number (or Enter to skip): ").strip()
                if pick.isdigit():
                    index = int(pick) - 1
                    if 0 <= index < len(res.suggestions):
                        chosen_urls.append(res.suggestions[index].url)
        if chosen_urls:
            followup = await orchestrator.select_and_scrape(
                SelectCandidateRequest(
                    prompt=args.prompt,
                    selected_urls=chosen_urls,
                    requested_fields=response.clues.requested_fields,
                    use_cache=not args.no_cache,
                )
            )
            response.results.extend(followup.results)

    if args.json:
        print(json.dumps(response.model_dump(), indent=2, ensure_ascii=False))
        return 0

    print("\n=== Parsed Columns ===")
    print(
        f"Entity: {response.clues.entity or '-'} | "
        f"Job: {response.clues.job or '-'} | "
        f"Company: {response.clues.company or '-'} | "
        f"Location: {response.clues.location or '-'} | "
        f"Handle: {response.clues.possible_handle or '-'} | "
        f"Platforms: {[p.value for p in response.clues.platforms]}"
    )

    if response.resolutions:
        print("\n=== Entity Resolution ===")
        for res in response.resolutions:
            print(f"- {res.platform.value}: {res.decision} — {res.message}")
            if res.decision == "disambiguate":
                for idx, cand in enumerate(res.suggestions, start=1):
                    print(
                        f"    {idx}. @{cand.handle} ({int(cand.score * 100)}%) "
                        f"{cand.url} — {cand.match_reason}"
                    )

    if response.results:
        print("\n=== Scraped Results ===")
        for item in response.results:
            print(
                f"\n[{item.platform.value.upper()}] {item.display_name or item.handle} "
                f"({item.status.value} via {item.tier_used.value})"
            )
            print(f"  URL: {item.url}")
            if item.bio:
                print(f"  Bio: {item.bio[:220]}")
            if item.followers is not None:
                print(f"  Followers: {item.followers:,}")
            if item.status_detail:
                print(f"  Note: {item.status_detail}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prompt-driven multi-platform AI web scraping & entity resolution agent."
    )
    parser.add_argument("prompt", help="Natural-language scraping prompt")
    parser.add_argument(
        "-p",
        "--platform",
        action="append",
        choices=[p.value for p in Platform if p not in (Platform.UNKNOWN, Platform.LINK_HUB)],
        help="Optional explicit platform filter (repeatable)",
    )
    parser.add_argument(
        "--auto-select",
        action="store_true",
        help="Automatically scrape top candidate even in medium confidence band",
    )
    parser.add_argument(
        "--bot-find",
        action="store_true",
        help="Always run wide Bot Find discovery and list all candidate matches",
    )
    parser.add_argument("--no-cache", action="store_true", help="Bypass SQLite TTL cache")
    parser.add_argument("--json", action="store_true", help="Output full JSON response")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()
