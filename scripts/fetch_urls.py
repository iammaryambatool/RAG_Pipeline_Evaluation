"""Download web pages and save each one as a markdown doc in data/docs/.

    python scripts/fetch_urls.py urls.txt          # one URL per line
    python scripts/fetch_urls.py https://a.com/x https://b.com/y

The file name (doc_id) is built from the URL path, e.g.
https://example.com/help/refund-policy -> example-com-help-refund-policy.md
These doc_ids are what the golden dataset refers to.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlparse

import trafilatura

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import DOCS_DIR  # noqa: E402


def doc_id_for(url: str) -> str:
    parts = urlparse(url)
    raw = f"{parts.netloc}{parts.path}".lower().removeprefix("www.")
    return re.sub(r"[^a-z0-9]+", "-", raw).strip("-")[:80] or "page"


def fetch(url: str) -> Path | None:
    html = trafilatura.fetch_url(url)
    if not html:
        print(f"  ! could not download {url}")
        return None
    body = trafilatura.extract(html, output_format="markdown", include_links=False, include_tables=True,
                               include_comments=False, favor_recall=True)
    if not body:
        print(f"  ! no readable text found at {url}")
        return None
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else doc_id_for(url)).strip()
    if not body.lstrip().startswith("# "):
        body = f"# {title}\n\n{body}"
    path = DOCS_DIR / f"{doc_id_for(url)}.md"
    path.write_text(f"---\nsource: {url}\ntitle: {title}\n---\n{body}\n", encoding="utf-8")
    print(f"  saved {path.name}  ({len(body):,} chars)")
    return path


def main(args: list[str]) -> None:
    if not args:
        sys.exit(__doc__)
    urls: list[str] = []
    for a in args:
        if a.startswith("http"):
            urls.append(a)
        else:
            urls += [line.strip() for line in Path(a).read_text().splitlines() if line.strip().startswith("http")]
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for url in urls:
        fetch(url)


if __name__ == "__main__":
    main(sys.argv[1:])
