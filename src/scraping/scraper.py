"""Polite web scraper and HTML cleaner for kubernetes.io pages.

Steps:
1. Read URLs from urls.txt, normalize them, and skip duplicates.
2. Check robots.txt before downloading each page.
3. Wait between network requests (rate limit) and cache HTML locally.
4. Remove page clutter (menus, banners, footers) and keep clean text,
   headings, lists, tables, callout notes, and exact code blocks.
5. Save all cleaned pages to `data/processed/pages.jsonl`.

Run:  uv run python -m src.scraping.scraper            (uses cached HTML)
      uv run python -m src.scraping.scraper --force    (download all pages again)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

from src.config import settings, setup_logging

logger = logging.getLogger("scraper")


# ---------------------------------------------------------------------------
# 1. URL cleanup & duplicate removal
# ---------------------------------------------------------------------------

def normalize_url(url: str) -> str:
    """Turn a URL into one standard format so duplicates match.

    - lowercase scheme and domain (HTTPS -> https, Kubernetes.IO -> kubernetes.io)
    - remove #fragment (#defining-a-service)
    - add trailing "/" to page paths (but not file paths like .yaml or .html)
    """
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower() or "https"
    netloc = parts.netloc.lower()
    path = parts.path or "/"

    last_segment = path.rsplit("/", 1)[-1]
    if not path.endswith("/") and "." not in last_segment:
        path += "/"

    return urlunsplit((scheme, netloc, path, parts.query, ""))


def load_urls(path: Path) -> tuple[list[str], list[tuple[str, str]]]:
    """Read urls.txt and return (unique_urls, skipped_duplicates)."""
    unique: list[str] = []
    seen: set[str] = set()
    duplicates: list[tuple[str, str]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue

        canonical = normalize_url(raw)
        if canonical in seen:
            duplicates.append((raw, canonical))
            continue

        seen.add(canonical)
        unique.append(canonical)

    return unique, duplicates


def url_cache_key(url: str) -> str:
    """Safe filename hash for caching a URL's raw HTML."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 2. Polite downloading: robots.txt, rate limit, cache, error handling
# ---------------------------------------------------------------------------

class RobotsChecker:
    """Downloads and remembers robots.txt once per website."""

    def __init__(self, session: requests.Session, user_agent: str, timeout: float):
        self.session = session
        self.user_agent = user_agent
        self.timeout = timeout
        self._parsers: dict[str, RobotFileParser | None] = {}

    def can_fetch(self, url: str) -> bool:
        parts = urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host not in self._parsers:
            self._parsers[host] = self._load(host)
        parser = self._parsers[host]
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)

    def _load(self, host: str) -> RobotFileParser | None:
        robots_url = f"{host}/robots.txt"
        parser = RobotFileParser(robots_url)
        try:
            resp = self.session.get(robots_url, timeout=self.timeout)
        except requests.RequestException as exc:
            logger.warning("robots.txt unreachable for %s (%s) - assuming allowed", host, exc)
            return None

        if resp.status_code in (401, 403):
            parser.disallow_all = True
        elif resp.status_code >= 400:
            parser.allow_all = True
        else:
            parser.parse(resp.text.splitlines())

        logger.info("Loaded robots.txt for %s (HTTP %s)", host, resp.status_code)
        return parser


@dataclass
class FetchResult:
    url: str
    html: str | None = None
    source: str = ""  # "network" or "cache"
    error: str | None = None
    status_code: int | None = None


class PoliteFetcher:
    """Fetches HTML pages while respecting rate limits and local cache."""

    def __init__(self, cache_dir: Path, force: bool = False):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.force = force
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": settings.user_agent})
        self.robots = RobotsChecker(self.session, settings.user_agent, settings.request_timeout_seconds)
        self._last_request_at: float | None = None

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / f"{url_cache_key(url)}.html"

    def _wait_for_rate_limit(self) -> None:
        """Pause briefly so we do not send requests too fast."""
        if self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            wait = settings.rate_limit_seconds - elapsed
            if wait > 0:
                time.sleep(wait)
        self._last_request_at = time.monotonic()

    def fetch(self, url: str) -> FetchResult:
        cache_path = self._cache_path(url)
        # Reuse saved HTML if we already downloaded this page.
        if cache_path.exists() and not self.force:
            return FetchResult(url, cache_path.read_text(encoding="utf-8"), source="cache")

        self._wait_for_rate_limit()
        try:
            resp = self.session.get(url, timeout=settings.request_timeout_seconds)
        except requests.Timeout:
            return FetchResult(url, error="timeout")
        except requests.ConnectionError as exc:
            return FetchResult(url, error=f"connection error: {exc.__class__.__name__}")
        except requests.RequestException as exc:
            return FetchResult(url, error=f"request failed: {exc}")

        if resp.status_code != 200:
            return FetchResult(url, error=f"HTTP {resp.status_code}", status_code=resp.status_code)

        resp.encoding = resp.encoding or "utf-8"
        cache_path.write_text(resp.text, encoding="utf-8")
        return FetchResult(url, resp.text, source="network", status_code=200)


# ---------------------------------------------------------------------------
# 3. HTML cleaning -> structured sections
# ---------------------------------------------------------------------------

# Elements removed before extracting content (menus, sidebars, banners, scripts, etc.).
NOISE_SELECTORS = [
    "script", "style", "noscript", "template", "svg", "iframe", "form", "button", "img",
    "nav", "header", "footer", "aside",
    ".td-sidebar", ".td-sidebar-nav", ".td-sidebar-toc", ".td-toc", "#TableOfContents", ".toc",
    ".breadcrumb", ".td-breadcrumbs", "#breadcrumbs",
    ".td-page-meta", ".page-meta", ".edit-page", ".td-edit-page",
    ".feedback", ".feedback--prompt", ".feedback--response", "#feedback", ".pageinfo",
    ".td-content > .lastmod", ".td-page-meta__lastmod", ".last-modified",
    ".announcement", "#announcement", ".banner", ".td-banner", "#deprecation-warning",
    ".copy-code-icon", ".copy-icon", "ul.nav-tabs", ".heading-anchor", "a.anchor",
    ".whats-next-placeholder", ".pre-requisites-placeholder",
]

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
CALLOUT_CLASSES = {"alert", "callout", "note", "caution", "warning", "info"}
INLINE_TAGS = {
    "a", "abbr", "b", "strong", "i", "em", "code", "span", "small", "sup", "sub",
    "kbd", "var", "mark", "br", "time", "u", "s", "cite", "q",
}
BLOCK_TAGS = ["p", "pre", "ul", "ol", "table", "div", "blockquote", "dl", "h1", "h2", "h3", "h4", "h5", "h6"]


@dataclass
class Block:
    kind: str  # "heading", "text", or "code"
    text: str
    level: int = 0


@dataclass
class Page:
    url: str
    title: str
    sections: list[dict] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        """Hash of cleaned content, used by the indexer to detect page changes."""
        payload = json.dumps({"title": self.title, "sections": self.sections}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_record(self) -> dict:
        return {"url": self.url, "title": self.title, "content_hash": self.content_hash, "sections": self.sections}


def _clean_spaces(text: str) -> str:
    return " ".join(text.split())


def _inline_to_markdown(node: Tag | NavigableString) -> str:
    """Keep inline `code` and **bold** text; turn links into plain text."""
    if isinstance(node, NavigableString):
        return str(node)
    if node.name == "code":
        inner = node.get_text()
        return f"`{inner}`" if inner.strip() else ""
    if node.name == "br":
        return "\n"
    if node.name in ("strong", "b"):
        inner = "".join(_inline_to_markdown(c) for c in node.children).strip()
        return f"**{inner}**" if inner else ""
    return "".join(_inline_to_markdown(c) for c in node.children)


def _code_to_block(pre: Tag) -> Block:
    """Extract exact code text from <pre><code> without changing indentation or blank lines."""
    code_el = pre.find("code") or pre
    code = code_el.get_text()
    if code.endswith("\n"):
        code = code[:-1]

    # Detect language name (e.g. "yaml", "bash") from HTML attributes/classes.
    lang = code_el.get("data-lang") or ""
    for cls in code_el.get("class", []) or []:
        if cls.startswith("language-"):
            lang = cls.removeprefix("language-")

    # Pick a fence longer than any backticks already inside the code.
    fence = "```"
    while fence in code:
        fence += "`"
    return Block("code", f"{fence}{lang}\n{code}\n{fence}")


def _table_to_markdown(table: Tag) -> str:
    """Convert an HTML <table> into a clean Markdown table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            text = _clean_spaces(_inline_to_markdown(cell)).replace("|", "\\|")
            cells.append(text)
        if cells:
            rows.append(cells)

    if not rows:
        return ""

    # Make every row the same column count.
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _list_to_blocks(lst: Tag, depth: int = 0) -> list[Block]:
    """Convert <ul>/<ol> lists to Markdown bullets; keep any code block inside separate."""
    blocks: list[Block] = []
    lines: list[str] = []
    ordered = lst.name == "ol"
    indent = "  " * depth

    def save_lines() -> None:
        if lines:
            blocks.append(Block("text", "\n".join(lines)))
            lines.clear()

    for i, li in enumerate(lst.find_all("li", recursive=False), start=1):
        marker = f"{i}." if ordered else "-"
        inline_parts: list[str] = []
        first_line = True

        for child in li.children:
            is_nested_list = isinstance(child, Tag) and child.name in ("ul", "ol")
            has_code = isinstance(child, Tag) and (child.name == "pre" or child.find("pre"))

            if is_nested_list:
                if inline_parts:
                    prefix = marker if first_line else " "
                    lines.append(f"{indent}{prefix} {_clean_spaces(''.join(inline_parts))}")
                    inline_parts = []
                    first_line = False
                for sub_block in _list_to_blocks(child, depth + 1):
                    if sub_block.kind == "code":
                        save_lines()
                        blocks.append(sub_block)
                    else:
                        lines.append(sub_block.text)
            elif has_code:
                if inline_parts:
                    prefix = marker if first_line else " "
                    lines.append(f"{indent}{prefix} {_clean_spaces(''.join(inline_parts))}")
                    inline_parts = []
                    first_line = False
                save_lines()
                blocks.extend(_convert_html(child))
            else:
                inline_parts.append(_inline_to_markdown(child))

        text = _clean_spaces("".join(inline_parts))
        if text:
            prefix = marker if first_line else " "
            lines.append(f"{indent}{prefix} {text}")

    save_lines()
    return blocks


def _is_callout(tag: Tag) -> bool:
    if tag.name == "blockquote":
        return True
    classes = set(tag.get("class", []) or [])
    return bool(CALLOUT_CLASSES & classes)


def _is_inline_node(node) -> bool:
    if isinstance(node, NavigableString):
        return True
    return isinstance(node, Tag) and node.name in INLINE_TAGS and node.find(BLOCK_TAGS) is None


def _convert_html(node: Tag) -> list[Block]:
    """Walk through HTML tags in order and convert them into simple Blocks."""
    blocks: list[Block] = []
    inline_buffer: list[str] = []

    def save_inline() -> None:
        text = _clean_spaces("".join(inline_buffer))
        if text:
            blocks.append(Block("text", text))
        inline_buffer.clear()

    for child in node.children:
        if _is_inline_node(child):
            inline_buffer.append(_inline_to_markdown(child))
            continue

        save_inline()
        if not isinstance(child, Tag):
            continue

        name = child.name
        if name in HEADINGS:
            text = _clean_spaces(child.get_text(" "))
            if text:
                blocks.append(Block("heading", text, HEADINGS[name]))
        elif name in ("h5", "h6"):
            text = _clean_spaces(child.get_text(" "))
            if text:
                blocks.append(Block("text", f"**{text}**"))
        elif name == "pre":
            blocks.append(_code_to_block(child))
        elif name in ("ul", "ol"):
            blocks.extend(_list_to_blocks(child))
        elif name == "table":
            md = _table_to_markdown(child)
            if md:
                blocks.append(Block("text", md))
        elif name == "p":
            text = _clean_spaces(_inline_to_markdown(child))
            if text:
                blocks.append(Block("text", text))
        elif name == "dl":
            for item in child.find_all(["dt", "dd"], recursive=False):
                text = _clean_spaces(_inline_to_markdown(item))
                if text:
                    blocks.append(Block("text", f"**{text}**" if item.name == "dt" else text))
        elif _is_callout(child):
            # Prefix note/warning text with "> " while keeping any code block untouched.
            quote_parts: list[str] = []

            def save_quote() -> None:
                if quote_parts:
                    joined = "\n\n".join(quote_parts)
                    lines = [f"> {line}".rstrip() for line in joined.splitlines()]
                    blocks.append(Block("text", "\n".join(lines)))
                    quote_parts.clear()

            for inner in _convert_html(child):
                if inner.kind == "code":
                    save_quote()
                    blocks.append(inner)
                elif inner.kind == "heading":
                    quote_parts.append(f"**{inner.text}**")
                else:
                    quote_parts.append(inner.text)
            save_quote()
        else:
            # Generic wrappers like <div> or <section>
            blocks.extend(_convert_html(child))

    save_inline()
    return blocks


def extract_page(url: str, html: str) -> Page:
    """Clean one HTML page and group its content into sections by heading."""
    soup = BeautifulSoup(html, "html.parser")
    main = soup.select_one(".td-content") or soup.find("main") or soup.body or soup

    # Remove unwanted menus, sidebars, edit links, banners, scripts, etc.
    for selector in NOISE_SELECTORS:
        for el in main.select(selector):
            el.decompose()

    # Find page title from <h1> (fallback to <title> or URL).
    h1 = main.find("h1")
    if h1:
        title = _clean_spaces(h1.get_text(" "))
    elif soup.title:
        title = _clean_spaces(soup.title.get_text()).split(" | ")[0]
    else:
        title = url

    # Group converted blocks under their heading.
    sections: list[dict] = []
    current_heading = title
    current_parts: list[str] = []

    def save_section() -> None:
        content = "\n\n".join(current_parts).strip()
        if content:
            sections.append({"heading": current_heading, "content": content})
        current_parts.clear()

    for block in _convert_html(main):
        if block.kind == "heading":
            if block.level == 1 and block.text == title:
                continue
            save_section()
            current_heading = block.text
        else:
            current_parts.append(block.text)
    save_section()

    return Page(url=url, title=title, sections=sections)


# ---------------------------------------------------------------------------
# 4. Run the scraper on all URLs in urls.txt
# ---------------------------------------------------------------------------

def run(force: bool = False) -> dict:
    urls, duplicates = load_urls(settings.urls_file)
    for raw, canonical in duplicates:
        logger.info("SKIP duplicate: %s (same page as %s)", raw, canonical)

    fetcher = PoliteFetcher(settings.raw_html_dir, force=force)
    stats = {
        "total_urls": len(urls) + len(duplicates),
        "unique_urls": len(urls),
        "duplicates_skipped": len(duplicates),
        "disallowed_by_robots": 0,
        "fetched": 0,
        "cached": 0,
        "failed": 0,
        "empty_content": 0,
        "pages_written": 0,
    }
    failures: list[tuple[str, str]] = []
    records: list[dict] = []

    for url in urls:
        try:
            if not fetcher.robots.can_fetch(url):
                logger.warning("SKIP disallowed by robots.txt: %s", url)
                stats["disallowed_by_robots"] += 1
                continue

            result = fetcher.fetch(url)
            if result.error:
                logger.error("FAIL %s -> %s", url, result.error)
                stats["failed"] += 1
                failures.append((url, result.error))
                continue

            if result.source == "network":
                stats["fetched"] += 1
            else:
                stats["cached"] += 1

            page = extract_page(url, result.html or "")
            if not page.sections:
                logger.warning("No content extracted from %s", url)
                stats["empty_content"] += 1
                continue

            records.append(page.to_record())
            logger.info("OK   %s [%s] %d sections - %s", url, result.source, len(page.sections), page.title)
        except Exception as exc:
            # One bad page must never crash the whole batch.
            logger.exception("FAIL %s -> unexpected error: %s", url, exc)
            stats["failed"] += 1
            failures.append((url, f"unexpected: {exc.__class__.__name__}"))

    settings.processed_file.parent.mkdir(parents=True, exist_ok=True)
    with settings.processed_file.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats["pages_written"] = len(records)

    print("\n=== Scrape summary ===")
    for key, value in stats.items():
        print(f"  {key:<22} {value}")
    for url, err in failures:
        print(f"  failed: {url}  ({err})")
    print(f"  output: {settings.processed_file}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape and clean Kubernetes docs listed in urls.txt")
    parser.add_argument("--force", action="store_true", help="ignore cache and download every page again")
    args = parser.parse_args()
    setup_logging()
    run(force=args.force)


if __name__ == "__main__":
    main()
