"""Fetch and parse the retrieval corpus (ROS 2 Jazzy documentation, CC BY 4.0).

The raw HTML is downloaded by script into a data directory outside the repository.
Every page's SHA-256 is recorded in a manifest so a later fetch can be compared
against the snapshot used for the reported numbers. The parsed plain-text
snapshot (``data/corpus/ros2_jazzy_docs.jsonl.gz``) is committed so the
evaluation is reproducible even if the live site changes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

BASE_URL = "https://docs.ros.org/en/jazzy/"
USER_AGENT = "ragagent-corpus-fetch/0.1"

_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_TEXT_BLOCKS = {"p", "dt", "dd", "caption", "figcaption"}
_CONTAINERS = {"div", "section", "ul", "ol", "dl", "blockquote", "article", "main", "span", "details"}
_DROP = ["script", "style", "nav", "footer", "header", "form", "button", "noscript"]


@dataclass
class Section:
    heading: str
    level: int
    text: str


@dataclass
class Doc:
    doc_id: str
    url: str
    title: str
    sections: list[Section] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> Doc:
        return Doc(d["doc_id"], d["url"], d["title"], [Section(**s) for s in d["sections"]])


def select_urls(sitemap_xml: str, include: list[str], exclude: list[str]) -> list[str]:
    """Pick documentation URLs from a sitemap with include/exclude regexes (sorted, unique)."""
    urls = re.findall(r"<loc>([^<]+)</loc>", sitemap_xml)
    inc = [re.compile(p) for p in include]
    exc = [re.compile(p) for p in exclude]
    out = set()
    for u in urls:
        rel = u.removeprefix(BASE_URL)
        if any(p.search(rel) for p in inc) and not any(p.search(rel) for p in exc):
            out.add(u)
    return sorted(out)


def doc_id_from_url(url: str) -> str:
    return url.removeprefix(BASE_URL).removesuffix(".html")


_BANNER = re.compile(r"You're reading the documentation for an older, but still supported, version of ROS 2\.\s*"
                     r"For information on the latest version, please have a look at \w+\s*\.")


def _clean(text: str) -> str:
    text = _BANNER.sub("", text)
    text = text.replace("¶", "").replace("", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def parse_html(html: str, url: str) -> Doc:
    """Convert one Sphinx HTML page into heading-delimited plain-text sections."""
    soup = BeautifulSoup(html, "html.parser")
    for name in _DROP:
        for t in soup.find_all(name):
            t.decompose()
    for t in soup.select("a.headerlink"):
        t.decompose()
    main = soup.select_one('div[itemprop="articleBody"]') or soup.select_one('div[role="main"]') or soup.body
    title_tag = main.find("h1") if main else None
    title = _clean(title_tag.get_text(" ")) if title_tag else doc_id_from_url(url)

    sections: list[Section] = []
    cur_heading, cur_level, buf = title, 1, []

    def flush():
        text = _clean("\n".join(buf))
        if text:
            sections.append(Section(cur_heading, cur_level, text))
        buf.clear()

    def walk(node: Tag):
        nonlocal cur_heading, cur_level
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                s = str(child).strip()
                if s and node.name in ("li", "div", "section", "blockquote"):
                    buf.append(s)
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name in _HEADINGS:
                flush()
                cur_heading, cur_level = _clean(child.get_text(" ")), _HEADINGS[name]
            elif name == "pre":
                buf.append(child.get_text().rstrip())
            elif name == "table":
                for row in child.find_all("tr"):
                    cells = [_clean(c.get_text(" ")) for c in row.find_all(["th", "td"])]
                    if any(cells):
                        buf.append(" | ".join(cells))
            elif name in _TEXT_BLOCKS:
                buf.append(child.get_text(" "))
            elif name == "li":
                if child.find(["p", "pre", "ul", "ol", "table", "div"]):
                    walk(child)
                else:
                    buf.append("- " + child.get_text(" "))
            elif name in _CONTAINERS or name not in ("img", "svg", "iframe"):
                walk(child)

    if main is not None:
        walk(main)
    flush()
    return Doc(doc_id_from_url(url), url, title, sections)


def _get(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed https host
        return r.read()


def fetch_corpus(raw_dir: Path, manifest_path: Path, include: list[str], exclude: list[str],
                 delay_s: float = 0.5) -> dict:
    """Download the selected pages and write a manifest with per-page SHA-256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    sitemap = _get(BASE_URL + "sitemap.xml").decode("utf-8")
    urls = select_urls(sitemap, include, exclude)
    pages = []
    for i, u in enumerate(urls):
        body = _get(u)
        did = doc_id_from_url(u)
        fn = raw_dir / (did.replace("/", "__") + ".html")
        fn.write_bytes(body)
        pages.append({"doc_id": did, "url": u, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()})
        print(f"[{i + 1}/{len(urls)}] {did} ({len(body)} B)")
        time.sleep(delay_s)
    manifest = {
        "source": "ROS 2 documentation (Jazzy), https://docs.ros.org/en/jazzy/",
        "upstream_repo": "ros2/ros2_documentation (branch: jazzy)",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "include": include,
        "exclude": exclude,
        "pages": pages,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def verify_raw(raw_dir: Path, manifest_path: Path) -> list[str]:
    """Return doc_ids whose local raw HTML is missing or differs from the manifest checksum."""
    manifest = json.loads(manifest_path.read_text())
    bad = []
    for p in manifest["pages"]:
        fn = raw_dir / (p["doc_id"].replace("/", "__") + ".html")
        if not fn.exists() or hashlib.sha256(fn.read_bytes()).hexdigest() != p["sha256"]:
            bad.append(p["doc_id"])
    return bad


def build_snapshot(raw_dir: Path, manifest_path: Path, out_path: Path) -> list[Doc]:
    manifest = json.loads(manifest_path.read_text())
    docs = []
    for p in manifest["pages"]:
        fn = raw_dir / (p["doc_id"].replace("/", "__") + ".html")
        doc = parse_html(fn.read_text(encoding="utf-8"), p["url"])
        if doc.sections:
            docs.append(doc)
    write_docs(docs, out_path)
    return docs


def write_docs(docs: list[Doc], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the gzip bytes identical across rebuilds of the same content
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
        for d in docs:
            gz.write((json.dumps(d.to_json(), ensure_ascii=False) + "\n").encode("utf-8"))


def load_docs(path: Path) -> list[Doc]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [Doc.from_json(json.loads(line)) for line in fh if line.strip()]
