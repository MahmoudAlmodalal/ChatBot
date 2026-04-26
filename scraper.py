"""In-domain BFS docs crawler. Writes one JSON chunk per line to data/scraped.jsonl.

Run:  python scraper.py
Config (from .env or environment):
  START_URL  – seed URL (default https://fastapi.tiangolo.com/)
  MAX_PAGES  – crawl cap (default 200)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import deque
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

START_URL = os.getenv("START_URL", "https://fastapi.tiangolo.com/")
MAX_PAGES = int(os.getenv("MAX_PAGES", "200"))
REQUEST_DELAY = float(os.getenv("REQUEST_DELAY", "0.3"))
TIMEOUT = 15
USER_AGENT = "rag-customer-support-bot/0.1 (+educational)"

OUTPUT_PATH = Path("data/scraped.jsonl")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".pdf", ".zip", ".tar", ".gz", ".mp4", ".mp3", ".css", ".js",
}


def _canonical(url: str) -> str:
    url, _ = urldefrag(url)
    return url.rstrip("/")


def _same_domain(url: str, root: str) -> bool:
    return urlparse(url).netloc == urlparse(root).netloc


def _is_html_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return not any(path.endswith(ext) for ext in SKIP_EXTENSIONS)


def _extract_main(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body
    if main is None:
        return ""
    text = main.get_text(separator="\n", strip=True)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if len(text) <= size:
        return [text] if text else []
    chunks = []
    start = 0
    step = max(1, size - overlap)
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def _chunk_id(url: str, idx: int) -> str:
    h = hashlib.sha1(f"{url}#{idx}".encode()).hexdigest()[:16]
    return f"{h}-{idx}"


def crawl() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    queue: deque[str] = deque([_canonical(START_URL)])
    pages = 0
    chunks_written = 0
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    print(f"Crawling {START_URL!r} (max {MAX_PAGES} pages)…")
    with OUTPUT_PATH.open("w", encoding="utf-8") as out:
        while queue and pages < MAX_PAGES:
            url = queue.popleft()
            if url in seen:
                continue
            seen.add(url)

            if not _is_html_url(url):
                continue

            try:
                resp = session.get(url, timeout=TIMEOUT)
            except requests.RequestException as e:
                print(f"  ! {url}  ({e})")
                continue

            if resp.status_code != 200 or "text/html" not in resp.headers.get("Content-Type", ""):
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            title = (soup.title.string.strip() if soup.title and soup.title.string else url)
            text = _extract_main(soup)
            if not text:
                continue

            for i, piece in enumerate(_chunk(text)):
                record = {
                    "id": _chunk_id(url, i),
                    "text": piece,
                    "url": url,
                    "title": title,
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                chunks_written += 1

            pages += 1
            print(f"  [{pages:>3}/{MAX_PAGES}] {url}")

            for a in soup.find_all("a", href=True):
                link = _canonical(urljoin(url, a["href"]))
                if (
                    link not in seen
                    and _same_domain(link, START_URL)
                    and _is_html_url(link)
                ):
                    queue.append(link)

            time.sleep(REQUEST_DELAY)

    print(f"\nDone. {pages} pages → {chunks_written} chunks → {OUTPUT_PATH}")


if __name__ == "__main__":
    crawl()
