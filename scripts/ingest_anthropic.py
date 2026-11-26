#!/usr/bin/env python3
"""Ingest Anthropic Interpretability research papers and Transformer Circuits archive.

Downloads:
1. All papers listed on https://www.anthropic.com/research/team/interpretability
   - Saves source.html, clean article.md, and metadata.json
   - Follows primary links to transformer-circuits.pub, alignment.anthropic.com,
     direct PDFs (assets.anthropic.com, etc.), and linked paper arXiv PDFs.
2. All remaining papers from https://transformer-circuits.pub/ (2021-present)
   - Saves under papers/anthropic/transformer-circuits/<year>-<slug>/

Uses async httpx with bounded concurrency, with automatic Playwright fallback
if a page fails static fetch or if --render-pdf is requested.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

console = Console()

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = REPO_ROOT / "papers" / "anthropic"
TC_DIR = PAPERS_DIR / "transformer-circuits"

ANTHROPIC_TEAM_URL = "https://www.anthropic.com/research/team/interpretability"
TC_INDEX_URL = "https://transformer-circuits.pub/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.rstrip("/") or "/"
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def extract_clean_markdown(html: str, base_url: str = "") -> tuple[str, dict[str, Any]]:
    """Extract metadata (title, date, description) and clean Markdown from HTML."""
    soup = BeautifulSoup(html, "lxml")

    # Metadata extraction
    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif h1 := soup.find("h1"):
        title = h1.get_text(" ", strip=True)

    # Clean trailing site branding
    title = re.sub(r"\s*[\\|–-]\s*Anthropic\s*$", "", title).strip()

    description = ""
    meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", property="og:description"
    )
    if meta_desc and meta_desc.get("content"):
        description = meta_desc["content"].strip()

    published_date = ""
    for meta_attr in [
        {"property": "article:published_time"},
        {"name": "citation_publication_date"},
        {"name": "dcterms.date"},
        {"name": "date"},
    ]:
        tag = soup.find("meta", attrs=meta_attr)
        if tag and tag.get("content"):
            published_date = tag["content"].strip()[:10]
            break

    if not published_date:
        time_tag = soup.find("time")
        if time_tag:
            published_date = (time_tag.get("datetime") or time_tag.get_text(strip=True))[:20]

    # Try to find date in JSON-LD
    if not published_date:
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "")
                if isinstance(data, dict) and data.get("datePublished"):
                    published_date = str(data["datePublished"])[:10]
                    break
            except Exception:
                pass

    # Fallback: look for Month DD, YYYY in early text
    if not published_date:
        body_head = soup.get_text(" ", strip=True)[:1500]
        m = re.search(
            r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
            r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
            r"\s+\d{1,2},?\s+20\d{2}\b",
            body_head,
        )
        if m:
            published_date = m.group(0)

    # Choose main content container
    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find("d-article")
        or soup.find("div", class_=re.compile(r"(article|post|content|prose)", re.I))
        or soup.body
        or soup
    )

    # Remove noise elements from a copy
    content_soup = BeautifulSoup(str(main), "lxml")
    for tag in content_soup.find_all(
        ["script", "style", "noscript", "svg", "nav", "footer", "header", "iframe", "button"]
    ):
        tag.decompose()

    markdown_text = md(
        str(content_soup),
        heading_style="ATX",
        bullets="-",
    )
    # Clean excessive blank lines
    markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text).strip()

    header = f"# {title}\n\n" if title and not markdown_text.startswith("# ") else ""
    meta_block = []
    if base_url:
        meta_block.append(f"- **Source**: {base_url}")
    if published_date:
        meta_block.append(f"- **Published**: {published_date}")
    if meta_block:
        full_md = f"{header}" + "\n".join(meta_block) + "\n\n---\n\n" + markdown_text + "\n"
    else:
        full_md = f"{header}{markdown_text}\n"

    return full_md, {
        "title": title,
        "description": description,
        "published_date": published_date,
        "word_count": len(markdown_text.split()),
    }


def find_primary_linked_resources(html: str, page_url: str) -> dict[str, list[str]]:
    """Find primary full-paper links (Transformer Circuits, alignment.anthropic.com, PDFs)."""
    soup = BeautifulSoup(html, "lxml")
    main = soup.find("article") or soup.find("main") or soup

    tc_links: list[str] = []
    alignment_links: list[str] = []
    pdf_links: list[str] = []
    arxiv_primary: list[str] = []

    seen: set[str] = set()
    for a in main.find_all("a", href=True):
        href = urljoin(page_url, a["href"].strip())
        if href in seen:
            continue
        seen.add(href)
        link_text = a.get_text(" ", strip=True).lower()
        parsed = urlparse(href)

        # Transformer Circuits full papers (exclude homepage)
        if parsed.netloc == "transformer-circuits.pub" and re.search(r"/20\d{2}/", parsed.path):
            clean = href.split("#")[0]
            if clean not in tc_links:
                tc_links.append(clean)

        # alignment.anthropic.com papers
        elif parsed.netloc == "alignment.anthropic.com" and re.search(r"/20\d{2}/", parsed.path):
            clean = href.split("#")[0]
            if clean not in alignment_links:
                alignment_links.append(clean)

        # Direct PDF links (especially Anthropic assets or "read the paper" links)
        elif parsed.path.lower().endswith(".pdf"):
            if "anthropic" in parsed.netloc or any(
                k in link_text for k in ["paper", "pdf", "full", "read", "technical", "report"]
            ):
                if href not in pdf_links:
                    pdf_links.append(href)

        # arXiv links explicitly marked as the paper itself (e.g. "Read the paper", "paper", "arXiv")
        elif "arxiv.org" in parsed.netloc and any(
            k in link_text
            for k in ["read the paper", "full paper", "our paper", "paper here", "read our paper", "arxiv"]
        ):
            m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", parsed.path)
            if m:
                pdf_url = f"https://arxiv.org/pdf/{m.group(1)}.pdf"
                if pdf_url not in arxiv_primary:
                    arxiv_primary.append(pdf_url)

    # Also check raw HTML for assets.anthropic.com PDFs (sometimes inside CTA buttons/JSON)
    for m in re.findall(r"https://assets\.anthropic\.com/[^\s\"'<>\\]+\.pdf", html):
        if m not in pdf_links:
            pdf_links.append(m)

    return {
        "transformer_circuits": tc_links,
        "alignment_blog": alignment_links,
        "pdfs": list(dict.fromkeys(pdf_links + arxiv_primary)),
    }


async def fetch_text(
    client: httpx.AsyncClient, url: str, sem: asyncio.Semaphore, use_playwright_fallback: bool = True
) -> tuple[str | None, str | None]:
    """Fetch HTML text via httpx, falling back to Playwright on 403/429/empty."""
    async with sem:
        try:
            resp = await client.get(url, follow_redirects=True, timeout=30.0)
            if resp.status_code == 200 and len(resp.text) > 500:
                return resp.text, None
            err = f"HTTP {resp.status_code} (len={len(resp.text)})"
        except Exception as exc:
            err = str(exc)

    if use_playwright_fallback:
        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                page = await browser.new_page()
                await page.goto(url, wait_until="networkidle", timeout=45000)
                content = await page.content()
                await browser.close()
                if len(content) > 500:
                    return content, None
        except Exception as pw_exc:
            err = f"{err} | Playwright fallback failed: {pw_exc}"

    return None, err


async def fetch_binary_pdf(
    client: httpx.AsyncClient, url: str, dest: Path, sem: asyncio.Semaphore
) -> tuple[bool, str | None]:
    """Download a PDF and verify its %PDF header."""
    async with sem:
        try:
            resp = await client.get(url, follow_redirects=True, timeout=60.0)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                dest.write_bytes(resp.content)
                return True, None
            return False, f"HTTP {resp.status_code}, content-type={resp.headers.get('content-type')}"
        except Exception as exc:
            return False, str(exc)


def parse_anthropic_team_index(html: str) -> list[dict[str, str]]:
    """Extract all interpretability research entries from the Anthropic team page."""
    soup = BeautifulSoup(html, "lxml")
    entries: list[dict[str, str]] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href.startswith("/research/") or href.startswith("/research/team"):
            continue
        slug = href.removeprefix("/research/").strip("/")
        if not slug or "/" in slug or slug in seen:
            continue
        seen.add(slug)
        text = " ".join(a.get_text(" ", strip=True).split())
        entries.append(
            {
                "slug": slug,
                "url": urljoin("https://www.anthropic.com", href),
                "link_text": text,
            }
        )
    return entries


def parse_transformer_circuits_index(html: str) -> list[dict[str, str]]:
    """Extract all paper entries from https://transformer-circuits.pub/."""
    soup = BeautifulSoup(html, "lxml")
    entries: list[dict[str, str]] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        full_url = urljoin(TC_INDEX_URL, href).split("#")[0]
        parsed = urlparse(full_url)
        if parsed.netloc != "transformer-circuits.pub":
            continue
        m = re.match(r"^/(20\d{2})/([^/]+)(?:/([^/]+))?$", parsed.path)
        if not m:
            continue
        year, folder, filename = m.group(1), m.group(2), m.group(3) or "index.html"
        norm = normalize_url(full_url)
        if norm in seen:
            continue
        seen.add(norm)

        slug = f"{year}-{slugify(folder)}"
        if filename and filename != "index.html":
            stem = Path(filename).stem
            slug = f"{slug}-{slugify(stem)}"

        title = " ".join(a.get_text(" ", strip=True).split())
        entries.append(
            {
                "slug": slug,
                "url": full_url,
                "year": year,
                "link_text": title,
            }
        )
    return entries


async def process_anthropic_paper(
    client: httpx.AsyncClient,
    entry: dict[str, str],
    sem: asyncio.Semaphore,
    force: bool,
    downloaded_tc_urls: set[str],
) -> dict[str, Any]:
    slug = entry["slug"]
    url = entry["url"]
    paper_dir = PAPERS_DIR / slug
    paper_dir.mkdir(parents=True, exist_ok=True)
    meta_path = paper_dir / "metadata.json"

    if meta_path.exists() and (paper_dir / "article.md").exists() and not force:
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        for u in existing.get("linked_resources", {}).get("transformer_circuits", []):
            downloaded_tc_urls.add(normalize_url(u))
        return existing

    errors: list[str] = []
    files: list[str] = []

    html, err = await fetch_text(client, url, sem)
    if err or not html:
        errors.append(f"source_fetch: {err}")
        meta = {
            "title": entry["link_text"] or slug,
            "org": "anthropic",
            "collection": "anthropic-interpretability-team",
            "slug": slug,
            "source_url": url,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "files": files,
            "errors": errors,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    (paper_dir / "source.html").write_text(html, encoding="utf-8")
    files.append("source.html")

    article_md, extracted = extract_clean_markdown(html, base_url=url)
    (paper_dir / "article.md").write_text(article_md, encoding="utf-8")
    files.append("article.md")

    linked = find_primary_linked_resources(html, url)

    # Download linked Transformer Circuits full papers
    tc_urls = linked["transformer_circuits"]
    for idx, tc_url in enumerate(tc_urls):
        downloaded_tc_urls.add(normalize_url(tc_url))
        tc_html, tc_err = await fetch_text(client, tc_url, sem)
        if tc_err or not tc_html:
            errors.append(f"tc_fetch({tc_url}): {tc_err}")
            continue
        suffix = ""
        if len(tc_urls) > 1:
            stem = Path(urlparse(tc_url).path).stem
            suffix = f"_{slugify(stem)}" if stem and stem != "index" else f"_{idx + 1}"
        html_name = f"full_paper{suffix}.html"
        md_name = f"full_paper{suffix}.md"
        (paper_dir / html_name).write_text(tc_html, encoding="utf-8")
        tc_md, _ = extract_clean_markdown(tc_html, base_url=tc_url)
        (paper_dir / md_name).write_text(tc_md, encoding="utf-8")
        files.extend([html_name, md_name])

    # Download linked alignment.anthropic.com papers
    for idx, al_url in enumerate(linked["alignment_blog"]):
        al_html, al_err = await fetch_text(client, al_url, sem)
        if al_err or not al_html:
            errors.append(f"alignment_fetch({al_url}): {al_err}")
            continue
        suffix = f"_{idx + 1}" if idx > 0 else ""
        html_name = f"alignment_paper{suffix}.html"
        md_name = f"alignment_paper{suffix}.md"
        (paper_dir / html_name).write_text(al_html, encoding="utf-8")
        al_md, _ = extract_clean_markdown(al_html, base_url=al_url)
        (paper_dir / md_name).write_text(al_md, encoding="utf-8")
        files.extend([html_name, md_name])

    # Download linked primary PDFs
    for idx, pdf_url in enumerate(linked["pdfs"]):
        pdf_name = "paper.pdf" if idx == 0 else f"paper_{idx + 1}.pdf"
        ok, pdf_err = await fetch_binary_pdf(client, pdf_url, paper_dir / pdf_name, sem)
        if ok:
            files.append(pdf_name)
        else:
            errors.append(f"pdf_fetch({pdf_url}): {pdf_err}")

    meta = {
        "title": extracted["title"] or entry["link_text"] or slug,
        "org": "anthropic",
        "collection": "anthropic-interpretability-team",
        "slug": slug,
        "published_date": extracted["published_date"],
        "description": extracted["description"],
        "source_url": url,
        "linked_resources": linked,
        "word_count": extracted["word_count"],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "files": sorted(set(files)),
        "errors": errors,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


async def process_tc_archive_paper(
    client: httpx.AsyncClient,
    entry: dict[str, str],
    sem: asyncio.Semaphore,
    force: bool,
) -> dict[str, Any]:
    slug = entry["slug"]
    url = entry["url"]
    paper_dir = TC_DIR / slug
    paper_dir.mkdir(parents=True, exist_ok=True)
    meta_path = paper_dir / "metadata.json"

    if meta_path.exists() and (paper_dir / "article.md").exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    files: list[str] = []

    html, err = await fetch_text(client, url, sem)
    if err or not html:
        errors.append(f"tc_fetch: {err}")
        meta = {
            "title": entry["link_text"] or slug,
            "org": "anthropic",
            "collection": "transformer-circuits",
            "slug": slug,
            "published_date": entry["year"],
            "source_url": url,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "files": files,
            "errors": errors,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    (paper_dir / "source.html").write_text(html, encoding="utf-8")
    files.append("source.html")

    article_md, extracted = extract_clean_markdown(html, base_url=url)
    (paper_dir / "article.md").write_text(article_md, encoding="utf-8")
    files.append("article.md")

    meta = {
        "title": extracted["title"] or entry["link_text"] or slug,
        "org": "anthropic",
        "collection": "transformer-circuits",
        "slug": slug,
        "published_date": extracted["published_date"] or entry["year"],
        "description": extracted["description"],
        "source_url": url,
        "linked_resources": {},
        "word_count": extracted["word_count"],
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "files": sorted(set(files)),
        "errors": errors,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


async def main_async(args: argparse.Namespace) -> None:
    sem = asyncio.Semaphore(args.concurrency)
    downloaded_tc_urls: set[str] = set()

    async with httpx.AsyncClient(headers=HEADERS) as client:
        console.print(f"[bold cyan]Fetching Anthropic Interpretability index:[/] {ANTHROPIC_TEAM_URL}")
        team_html, err = await fetch_text(client, ANTHROPIC_TEAM_URL, sem)
        if err or not team_html:
            raise RuntimeError(f"Failed to fetch {ANTHROPIC_TEAM_URL}: {err}")

        team_entries = parse_anthropic_team_index(team_html)
        console.print(f"Found [bold green]{len(team_entries)}[/] papers on Anthropic Interpretability team page.")

        results: list[dict[str, Any]] = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Downloading Anthropic team papers...", total=len(team_entries))

            async def _run_team(e: dict[str, str]) -> dict[str, Any]:
                res = await process_anthropic_paper(client, e, sem, args.force, downloaded_tc_urls)
                progress.advance(task)
                return res

            results = await asyncio.gather(*[_run_team(e) for e in team_entries])

        tc_results: list[dict[str, Any]] = []
        if not args.skip_transformer_circuits:
            console.print(f"\n[bold cyan]Fetching Transformer Circuits index:[/] {TC_INDEX_URL}")
            tc_html, tc_err = await fetch_text(client, TC_INDEX_URL, sem)
            if tc_err or not tc_html:
                console.print(f"[yellow]Warning:[/] Failed to fetch {TC_INDEX_URL}: {tc_err}")
            else:
                tc_entries = parse_transformer_circuits_index(tc_html)
                remaining_tc = [
                    e for e in tc_entries if normalize_url(e["url"]) not in downloaded_tc_urls
                ]
                console.print(
                    f"Found [bold green]{len(tc_entries)}[/] Transformer Circuits papers "
                    f"({len(tc_entries) - len(remaining_tc)} already linked above, "
                    f"downloading [bold]{len(remaining_tc)}[/] archive papers)."
                )
                with Progress(
                    SpinnerColumn(),
                    TextColumn("[progress.description]{task.description}"),
                    BarColumn(),
                    TaskProgressColumn(),
                    console=console,
                ) as progress:
                    task2 = progress.add_task(
                        "Downloading Transformer Circuits archive...", total=len(remaining_tc)
                    )

                    async def _run_tc(e: dict[str, str]) -> dict[str, Any]:
                        res = await process_tc_archive_paper(client, e, sem, args.force)
                        progress.advance(task2)
                        return res

                    tc_results = await asyncio.gather(*[_run_tc(e) for e in remaining_tc])

    total_pdfs = sum(
        sum(1 for f in r.get("files", []) if f.endswith(".pdf")) for r in results + tc_results
    )
    total_errors = sum(len(r.get("errors", [])) for r in results + tc_results)
    console.print(
        f"\n[bold green]Done![/] Anthropic team: {len(results)} | "
        f"Transformer Circuits archive: {len(tc_results)} | "
        f"PDFs downloaded: {total_pdfs} | Errors: {total_errors}"
    )
    if total_errors:
        for r in results + tc_results:
            if r.get("errors"):
                console.print(f"  [yellow]{r['slug']}[/]: {r['errors']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Anthropic interpretability research papers.")
    parser.add_argument("--concurrency", type=int, default=6, help="Max concurrent HTTP requests")
    parser.add_argument("--force", action="store_true", help="Re-download existing papers")
    parser.add_argument(
        "--skip-transformer-circuits",
        action="store_true",
        help="Only download papers listed directly on anthropic.com/research/team/interpretability",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
