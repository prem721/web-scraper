"""Platform detection and canonical profile URL normalization."""

import re
from urllib.parse import urlparse

from app.schemas import Platform

_LINK_HUB_DOMAINS = {
    "linktr.ee",
    "beacons.ai",
    "bio.link",
    "hoo.be",
    "campsite.bio",
    "taplink.cc",
    "lnk.bio",
    "carrd.co",
}

_RESERVED_SEGMENTS: dict[Platform, set[str]] = {
    Platform.INSTAGRAM: {
        "explore",
        "accounts",
        "direct",
        "stories",
        "reels",
        "p",
        "reel",
        "tv",
        "about",
        "legal",
        "developer",
    },
    Platform.TWITTER: {
        "home",
        "explore",
        "notifications",
        "messages",
        "search",
        "settings",
        "i",
        "intent",
        "hashtag",
        "share",
    },
    Platform.TIKTOK: {
        "explore",
        "following",
        "foryou",
        "upload",
        "live",
        "discover",
        "tag",
        "music",
        "search",
    },
    Platform.FACEBOOK: {
        "watch",
        "marketplace",
        "groups",
        "gaming",
        "events",
        "login",
        "help",
        "policies",
        "sharer",
        "share.php",
    },
    Platform.LINKEDIN: {
        "feed",
        "jobs",
        "messaging",
        "notifications",
        "mynetwork",
        "learning",
        "pulse",
        "login",
        "signup",
    },
}


def detect_platform(url: str) -> Platform:
    """Identify which platform a URL belongs to."""
    host = urlparse(url).netloc.lower().removeprefix("www.").removeprefix("m.")
    if not host:
        return Platform.UNKNOWN
    if host.endswith("instagram.com"):
        return Platform.INSTAGRAM
    if host.endswith("linkedin.com"):
        return Platform.LINKEDIN
    if host.endswith("tiktok.com"):
        return Platform.TIKTOK
    if host in ("x.com", "twitter.com", "mobile.twitter.com"):
        return Platform.TWITTER
    if host.endswith("facebook.com") or host == "fb.com":
        return Platform.FACEBOOK
    if any(host == d or host.endswith(f".{d}") for d in _LINK_HUB_DOMAINS):
        return Platform.LINK_HUB
    return Platform.WEBSITE


def normalize_profile_url(url: str) -> tuple[Platform, str, str] | None:
    """
    Normalize a noisy social/web URL down to its canonical root profile URL.

    Returns (platform, canonical_url, handle) or None if the URL is a non-profile
    utility path (e.g. /explore, /search, /login).
    """
    raw = url.strip()
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        raw = f"https://{raw}"

    parsed = urlparse(raw)
    if not parsed.netloc:
        return None

    platform = detect_platform(raw)
    segments = [s for s in parsed.path.split("/") if s]

    if platform == Platform.INSTAGRAM:
        if not segments:
            return None
        handle = segments[0].lstrip("@")
        if handle.lower() in _RESERVED_SEGMENTS[Platform.INSTAGRAM]:
            return None
        return platform, f"https://www.instagram.com/{handle}", handle

    if platform == Platform.TWITTER:
        if not segments:
            return None
        handle = segments[0].lstrip("@")
        if handle.lower() in _RESERVED_SEGMENTS[Platform.TWITTER]:
            return None
        return platform, f"https://x.com/{handle}", handle

    if platform == Platform.TIKTOK:
        if not segments:
            return None
        first = segments[0]
        if first.lower() in _RESERVED_SEGMENTS[Platform.TIKTOK]:
            return None
        handle = first.lstrip("@")
        return platform, f"https://www.tiktok.com/@{handle}", handle

    if platform == Platform.LINKEDIN:
        if len(segments) >= 2 and segments[0].lower() in ("in", "company", "school"):
            kind = segments[0].lower()
            handle = segments[1]
            return platform, f"https://www.linkedin.com/{kind}/{handle}", handle
        if segments and segments[0].lower() not in _RESERVED_SEGMENTS[Platform.LINKEDIN]:
            handle = segments[0]
            return platform, f"https://www.linkedin.com/in/{handle}", handle
        return None

    if platform == Platform.FACEBOOK:
        if not segments:
            return None
        first = segments[0]
        if first.lower() in _RESERVED_SEGMENTS[Platform.FACEBOOK]:
            return None
        if first.lower() == "pages" and len(segments) >= 2:
            handle = segments[1]
            return platform, f"https://www.facebook.com/pages/{handle}", handle
        return platform, f"https://www.facebook.com/{first}", first

    if platform == Platform.LINK_HUB:
        if not segments:
            return None
        host = parsed.netloc.lower()
        handle = segments[0].lstrip("@")
        return platform, f"https://{host}/{handle}", handle

    # General website: preserve clean origin + path without tracking query/fragment
    clean_path = "/" + "/".join(segments) if segments else ""
    host = parsed.netloc.lower()
    canonical = f"{parsed.scheme}://{host}{clean_path}"
    handle = host.removeprefix("www.")
    return Platform.WEBSITE, canonical, handle


def extract_urls_from_text(text: str) -> list[str]:
    """Extract all HTTP/HTTPS URLs from freeform text."""
    pattern = re.compile(r"https?://[^\s<>'\"\)\]]+")
    return [m.rstrip(".,;:!?") for m in pattern.findall(text)]
