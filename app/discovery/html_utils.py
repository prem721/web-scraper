"""Shared HTML parsing helpers for metadata, outbound social links, and Markdown."""

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin, urlparse

from app.discovery.url_normalizer import detect_platform, normalize_profile_url
from app.schemas import Platform


@dataclass
class ParsedPageMetadata:
    """Structured metadata extracted from HTML <head> and body links."""

    title: str = ""
    description: str = ""
    og_title: str = ""
    og_description: str = ""
    og_image: str = ""
    canonical_url: str = ""
    json_ld: list[dict[str, Any]] = field(default_factory=list)
    social_links: dict[Platform, list[str]] = field(default_factory=dict)
    rel_me_links: list[str] = field(default_factory=list)
    link_hub_urls: list[str] = field(default_factory=list)
    clean_markdown: str = ""


class _HeadAndLinkParser(HTMLParser):
    """Zero-dependency HTML parser extracting meta tags, JSON-LD, links, and readable text."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe"}
    _BLOCK_TAGS = {
        "p", "div", "section", "article", "header", "footer", "li",
        "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr",
    }

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self.meta: dict[str, str] = {}
        self.canonical_url = ""
        self.json_ld_raw: list[str] = []
        self.links: list[tuple[str, list[str]]] = []  # (abs_url, rel_tokens)

        self._in_title = False
        self._in_json_ld = False
        self._skip_depth = 0
        self._cur_json: list[str] = []
        self._text_chunks: list[str] = []
        self._current_heading: str = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag_l == "title":
            self._in_title = True
        elif tag_l == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower().strip()
            val = attr_map.get("content", "").strip()
            if key and val and key not in self.meta:
                self.meta[key] = val
        elif tag_l == "link":
            rel = attr_map.get("rel", "").lower().split()
            href = attr_map.get("href", "").strip()
            if href:
                abs_href = urljoin(self.base_url, href)
                if "canonical" in rel and not self.canonical_url:
                    self.canonical_url = abs_href
                if "me" in rel:
                    self.links.append((abs_href, rel))
        elif tag_l == "a":
            href = attr_map.get("href", "").strip()
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                abs_href = urljoin(self.base_url, href)
                rel = attr_map.get("rel", "").lower().split()
                self.links.append((abs_href, rel))
        elif tag_l == "script":
            if attr_map.get("type", "").lower().strip() == "application/ld+json":
                self._in_json_ld = True
                self._cur_json = []
            else:
                self._skip_depth += 1
        elif tag_l in self._SKIP_TAGS:
            self._skip_depth += 1

        if self._skip_depth == 0 and tag_l in ("h1", "h2", "h3"):
            self._text_chunks.append(f"\n{'#' * int(tag_l[1])} ")
        elif self._skip_depth == 0 and tag_l == "li":
            self._text_chunks.append("\n- ")
        elif self._skip_depth == 0 and tag_l in self._BLOCK_TAGS:
            self._text_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l == "title":
            self._in_title = False
        elif tag_l == "script":
            if self._in_json_ld:
                self._in_json_ld = False
                self.json_ld_raw.append("".join(self._cur_json))
                self._cur_json = []
            elif self._skip_depth > 0:
                self._skip_depth -= 1
        elif tag_l in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and tag_l in self._BLOCK_TAGS:
            self._text_chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._in_json_ld:
            self._cur_json.append(data)
            return
        if self._skip_depth > 0:
            return
        cleaned = re.sub(r"\s+", " ", data)
        if cleaned.strip():
            self._text_chunks.append(cleaned)


def parse_html_metadata(html_text: str, base_url: str = "") -> ParsedPageMetadata:
    """Extract head metadata, JSON-LD, outbound social links, and clean Markdown."""
    parser = _HeadAndLinkParser(base_url)
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        pass

    json_ld_items: list[dict[str, Any]] = []
    for raw in parser.json_ld_raw:
        try:
            loaded = json.loads(raw.strip())
            if isinstance(loaded, dict):
                json_ld_items.append(loaded)
            elif isinstance(loaded, list):
                json_ld_items.extend(x for x in loaded if isinstance(x, dict))
        except Exception:
            continue

    social_links: dict[Platform, list[str]] = {}
    rel_me_links: list[str] = []
    link_hub_urls: list[str] = []

    def _register_url(raw_url: str, is_rel_me: bool = False) -> None:
        norm = normalize_profile_url(raw_url)
        if not norm:
            return
        plat, canonical, _ = norm
        if is_rel_me and canonical not in rel_me_links:
            rel_me_links.append(canonical)
        if plat == Platform.LINK_HUB:
            if canonical not in link_hub_urls:
                link_hub_urls.append(canonical)
        elif plat not in (Platform.WEBSITE, Platform.UNKNOWN):
            bucket = social_links.setdefault(plat, [])
            if canonical not in bucket:
                bucket.append(canonical)

    for abs_url, rel_tokens in parser.links:
        _register_url(abs_url, is_rel_me=("me" in rel_tokens))

    # Also harvest sameAs social URLs declared in schema.org JSON-LD
    for item in json_ld_items:
        same_as = item.get("sameAs")
        if isinstance(same_as, str):
            _register_url(same_as)
        elif isinstance(same_as, list):
            for entry in same_as:
                if isinstance(entry, str):
                    _register_url(entry)

    raw_md = "".join(parser._text_chunks)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_md.splitlines()]
    compact_lines: list[str] = []
    for ln in lines:
        if ln or (compact_lines and compact_lines[-1] != ""):
            compact_lines.append(ln)
    clean_markdown = "\n".join(compact_lines).strip()

    return ParsedPageMetadata(
        title=parser.title.strip(),
        description=parser.meta.get("description", ""),
        og_title=parser.meta.get("og:title", ""),
        og_description=parser.meta.get("og:description", ""),
        og_image=parser.meta.get("og:image", ""),
        canonical_url=parser.canonical_url,
        json_ld=json_ld_items,
        social_links=social_links,
        rel_me_links=rel_me_links,
        link_hub_urls=link_hub_urls,
        clean_markdown=clean_markdown,
    )


def parse_follower_count(text: str) -> int | None:
    """Parse follower counts from snippets like '12.5K Followers' or '1.2M followers'."""
    if not text:
        return None
    m = re.search(
        r"(\d[\d,.]*)\s*([kKmMbB])?\s*\+?\s*(?:followers|subscribers|connections)",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None
    num_str = m.group(1).replace(",", "")
    try:
        val = float(num_str)
    except ValueError:
        return None
    suffix = (m.group(2) or "").lower()
    mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(suffix, 1)
    return int(val * mult)


def same_root_domain(url_a: str, url_b: str) -> bool:
    """Compare two URLs/domains ignoring www. prefix and scheme."""
    def _root(u: str) -> str:
        if not u:
            return ""
        if "://" not in u:
            u = f"https://{u}"
        host = urlparse(u).netloc.lower().removeprefix("www.")
        return host

    ra, rb = _root(url_a), _root(url_b)
    return bool(ra and rb and (ra == rb or ra.endswith(f".{rb}") or rb.endswith(f".{ra}")))


def is_social_platform(platform: Platform) -> bool:
    """Return True if platform is one of the supported social networks."""
    return platform in (
        Platform.INSTAGRAM,
        Platform.LINKEDIN,
        Platform.TIKTOK,
        Platform.TWITTER,
        Platform.FACEBOOK,
    )


def extract_profile_columns(
    display_name: str = "",
    bio: str = "",
    json_ld: list[dict[str, Any]] | None = None,
    fallback_entity: str = "",
    fallback_job: str = "",
    fallback_company: str = "",
    fallback_location: str = "",
) -> dict[str, str]:
    """Parse structured entity, job, company, and location columns from profile text/JSON-LD."""
    entity = display_name.strip()
    for sep in (" • ", " (@", " | ", " - ", " — ", " on X:", " on Instagram"):
        if sep in entity:
            entity = entity.split(sep)[0].strip()

    job = ""
    company = ""
    location = ""

    # 1. Structured JSON-LD fields if present
    for ld in json_ld or []:
        if not entity and isinstance(ld.get("name"), str):
            entity = ld["name"].strip()
        if not job and isinstance(ld.get("jobTitle"), str):
            job = ld["jobTitle"].strip()
        works_for = ld.get("worksFor")
        if not company and isinstance(works_for, dict) and isinstance(works_for.get("name"), str):
            company = works_for["name"].strip()
        elif not company and isinstance(works_for, str):
            company = works_for.strip()
        home_loc = ld.get("homeLocation") or ld.get("address")
        if not location and isinstance(home_loc, dict):
            loc_parts = [
                str(home_loc.get(k)).strip()
                for k in ("name", "addressLocality", "addressRegion", "addressCountry")
                if home_loc.get(k)
            ]
            if loc_parts:
                location = ", ".join(dict.fromkeys(loc_parts))

    # 2. Extract job + company from patterns like "AI Product Designer @ Figma" or "CEO at Google"
    combined = f"{display_name} | {bio}"
    if not job or not company:
        role_at_match = re.search(
            r"([A-Za-z][A-Za-z0-9/&+ .-]{2,42}?)\s*(?:@|at)\s*([A-Za-z0-9&._-][A-Za-z0-9& ._-]{1,30}?)(?=\s*(?:[|·•,\n]|\bin\b|$))",
            combined,
            flags=re.IGNORECASE,
        )
        if role_at_match:
            cand_job = role_at_match.group(1).strip(" -|·•")
            cand_comp = role_at_match.group(2).strip(" -|·•.")
            # Skip social handles like "@sarahchen" inside display_name
            if not role_at_match.group(0).startswith("@") and len(cand_job.split()) <= 6:
                if not job and not cand_job.lower().endswith("followers"):
                    job = cand_job
                if not company and cand_comp.lower() not in (
                    "instagram", "linkedin", "tiktok", "twitter", "facebook",
                ):
                    company = cand_comp

    # LinkedIn-style title "Name - Job - Company | LinkedIn"
    if " - " in display_name and not job:
        parts = [p.strip() for p in display_name.split(" | ")[0].split(" - ") if p.strip()]
        if len(parts) >= 2 and not job:
            job = parts[1][:60]
        if len(parts) >= 3 and not company:
            company = parts[2][:50]

    # 3. Extract location from "in Seattle, WA" / "Based in London" / "Location: Austin"
    if not location:
        loc_match = re.search(
            r"\b(?:based\s+in|located\s+in|location\s*:|from|in)\s+([A-Z][a-zA-Z.-]+(?:\s+[A-Z][a-zA-Z.-]+)?(?:,\s*[A-Z]{2,})?)",
            bio,
        )
        if loc_match:
            location = loc_match.group(1).strip(" .|·•")

    return {
        "entity": entity or fallback_entity,
        "job": job or fallback_job,
        "company": company or fallback_company,
        "location": location or fallback_location,
    }
