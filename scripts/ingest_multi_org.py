#!/usr/bin/env python3
"""Ingest mechanistic interpretability papers from Google DeepMind, OpenAI,
Redwood Research, EleutherAI, and foundational academic/multi-lab works.

For each arXiv paper, downloads:
- paper.pdf (from arxiv.org/pdf/<id>.pdf)
- source.html (from arxiv.org/html/<id> when available, else arxiv.org/abs/<id>)
- article.md (clean extracted markdown + abstract + metadata)
- metadata.json (canonical provenance, demo links, local artifacts)

For web/blog papers (e.g., Distill.pub, OpenAI blog, DeepMind blog), downloads:
- source.html + article.md + metadata.json (with Playwright fallback if needed)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

console = Console()

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_ROOT = REPO_ROOT / "papers"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Curated cross-lab registry of landmark mechanistic interpretability papers
CURATED_PAPERS: list[dict[str, Any]] = [
    # --- Google DeepMind ---
    {
        "org": "deepmind",
        "collection": "deepmind-interpretability",
        "slug": "progress-measures-grokking",
        "title": "Progress measures for grokking via mechanistic interpretability",
        "published_date": "2023-01-12",
        "arxiv_id": "2301.05217",
        "demo_urls": [],
    },
    {
        "org": "deepmind",
        "collection": "deepmind-interpretability",
        "slug": "gated-sparse-autoencoders",
        "title": "Improving Dictionary Learning with Gated Sparse Autoencoders",
        "published_date": "2024-04-24",
        "arxiv_id": "2404.16014",
        "demo_urls": [],
    },
    {
        "org": "deepmind",
        "collection": "deepmind-interpretability",
        "slug": "jumprelu-sparse-autoencoders",
        "title": "Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders",
        "published_date": "2024-07-19",
        "arxiv_id": "2407.14435",
        "demo_urls": [],
    },
    {
        "org": "deepmind",
        "collection": "deepmind-interpretability",
        "slug": "gemma-scope",
        "title": "Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2",
        "published_date": "2024-08-09",
        "arxiv_id": "2408.05147",
        "demo_urls": ["https://www.neuronpedia.org/gemma-scope"],
    },
    {
        "org": "deepmind",
        "collection": "deepmind-interpretability",
        "slug": "negative-results-saes-downstream",
        "title": "Negative Results for Sparse Autoencoders on Downstream Tasks and Deprioritising SAE Research",
        "published_date": "2025-03-19",
        "web_url": "https://deepmindsafetyresearch.medium.com/negative-results-for-sparse-autoencoders-on-downstream-tasks-and-deprioritising-sae-research-6cadcfc125b9",
        "demo_urls": [],
    },
    # --- OpenAI ---
    {
        "org": "openai",
        "collection": "openai-interpretability",
        "slug": "language-models-explain-neurons",
        "title": "Language models can explain neurons in language models",
        "published_date": "2023-05-09",
        "web_url": "https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html",
        "demo_urls": ["https://openaipublic.blob.core.windows.net/neuron-explainer/neuron-viewer/index.html"],
    },
    {
        "org": "openai",
        "collection": "openai-interpretability",
        "slug": "scaling-evaluating-saes",
        "title": "Scaling and evaluating sparse autoencoders",
        "published_date": "2024-06-06",
        "arxiv_id": "2406.04093",
        "demo_urls": ["https://cdn.openai.com/papers/sparse-autoencoders.pdf"],
    },
    {
        "org": "openai",
        "collection": "openai-interpretability",
        "slug": "weight-sparse-transformers",
        "title": "Weight-sparse transformers have interpretable circuits",
        "published_date": "2025-11-13",
        "arxiv_id": "2511.13653",
        "demo_urls": ["https://github.com/openai/circuit_sparsity"],
    },
    # --- Redwood Research ---
    {
        "org": "redwood",
        "collection": "redwood-interpretability",
        "slug": "interpretability-in-the-wild-ioi",
        "title": "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small",
        "published_date": "2022-11-01",
        "arxiv_id": "2211.00593",
        "demo_urls": [],
    },
    {
        "org": "redwood",
        "collection": "redwood-interpretability",
        "slug": "acdc-automated-circuit-discovery",
        "title": "Towards Automated Circuit Discovery for Mechanistic Interpretability",
        "published_date": "2023-04-28",
        "arxiv_id": "2304.14997",
        "demo_urls": [],
    },
    {
        "org": "redwood",
        "collection": "redwood-interpretability",
        "slug": "transcoders-feature-circuits",
        "title": "Transcoders Find Interpretable LLM Feature Circuits",
        "published_date": "2024-06-17",
        "arxiv_id": "2406.11944",
        "demo_urls": [],
    },
    # --- EleutherAI ---
    {
        "org": "eleuther",
        "collection": "eleuther-interpretability",
        "slug": "saes-highly-interpretable-features",
        "title": "Sparse Autoencoders Find Highly Interpretable Features in Language Models",
        "published_date": "2023-09-15",
        "arxiv_id": "2309.08600",
        "demo_urls": [],
    },
    {
        "org": "eleuther",
        "collection": "eleuther-interpretability",
        "slug": "automatically-interpreting-millions-features",
        "title": "Automatically Interpreting Millions of Features in Large Language Models",
        "published_date": "2024-10-17",
        "arxiv_id": "2410.13928",
        "demo_urls": [],
    },
    # --- Foundational & Multi-Lab / Academic Landmarks ---
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "distill-zoom-in-circuits",
        "title": "Zoom In: An Introduction to Circuits",
        "published_date": "2020-03-10",
        "web_url": "https://distill.pub/2020/circuits/zoom-in/",
        "demo_urls": ["https://distill.pub/2020/circuits/zoom-in/"],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "rome-factual-associations",
        "title": "Locating and Editing Factual Associations in GPT (ROME)",
        "published_date": "2022-02-10",
        "arxiv_id": "2202.05262",
        "demo_urls": ["https://rome.baulab.info/"],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "othello-gpt-world-representations",
        "title": "Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task (Othello-GPT)",
        "published_date": "2022-10-24",
        "arxiv_id": "2210.13382",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "tuned-lens",
        "title": "Eliciting Latent Predictions from Transformers with the Tuned Lens",
        "published_date": "2023-03-14",
        "arxiv_id": "2303.08112",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "activation-patching-best-practices",
        "title": "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods",
        "published_date": "2023-09-27",
        "arxiv_id": "2309.16042",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "representation-engineering",
        "title": "Representation Engineering: A Top-Down Approach to AI Transparency",
        "published_date": "2023-10-02",
        "arxiv_id": "2310.01405",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "linear-representation-hypothesis",
        "title": "The Linear Representation Hypothesis and the Geometry of Large Language Models",
        "published_date": "2023-11-06",
        "arxiv_id": "2311.03658",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "sparse-feature-circuits",
        "title": "Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models",
        "published_date": "2024-03-28",
        "arxiv_id": "2403.19647",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "feature-absorption-saes",
        "title": "A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders",
        "published_date": "2024-09-22",
        "arxiv_id": "2409.14507",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "open-problems-mech-interp",
        "title": "Open Problems in Mechanistic Interpretability",
        "published_date": "2025-01-27",
        "arxiv_id": "2501.16496",
        "demo_urls": [],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "saebench",
        "title": "SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability",
        "published_date": "2025-03-12",
        "arxiv_id": "2503.09532",
        "demo_urls": ["https://www.neuronpedia.org/sae-bench/info"],
    },
    {
        "org": "foundational",
        "collection": "foundational-landmarks",
        "slug": "matryoshka-saes",
        "title": "Learning Multi-Level Features with Matryoshka Sparse Autoencoders",
        "published_date": "2025-03-22",
        "arxiv_id": "2503.17547",
        "demo_urls": [],
    },
]


def html_to_clean_md(html: str, title: str, source_url: str, published_date: str) -> tuple[str, int]:
    soup = BeautifulSoup(html, "lxml")
    main = (
        soup.find("article")
        or soup.find("d-article")
        or soup.find("main")
        or soup.find("div", class_=re.compile(r"(ltx_page_main|article|post|content|prose)", re.I))
        or soup.body
        or soup
    )
    content = BeautifulSoup(str(main), "lxml")
    for tag in content.find_all(["script", "style", "noscript", "svg", "nav", "footer", "header", "iframe", "button"]):
        tag.decompose()
    # Strip huge base64 data URIs from img tags to keep markdown lightweight & readable
    for img in content.find_all("img"):
        src = img.get("src", "")
        if src.startswith("data:"):
            img["src"] = "[embedded-image]"

    body_md = md(str(content), heading_style="ATX", bullets="-")
    body_md = re.sub(r"\n{3,}", "\n\n", body_md).strip()
    full_md = (
        f"# {title}\n\n"
        f"- **Source**: {source_url}\n"
        f"- **Published**: {published_date}\n\n"
        f"---\n\n"
        f"{body_md}\n"
    )
    return full_md, len(body_md.split())


async def fetch_html(client: httpx.AsyncClient, url: str, sem: asyncio.Semaphore) -> tuple[str | None, str | None]:
    async with sem:
        try:
            resp = await client.get(url, follow_redirects=True, timeout=30.0)
            if resp.status_code == 200 and len(resp.text) > 500:
                return resp.text, None
            return None, f"HTTP {resp.status_code}"
        except Exception as exc:
            return None, str(exc)


async def fetch_pdf(client: httpx.AsyncClient, url: str, dest: Path, sem: asyncio.Semaphore) -> tuple[bool, str | None]:
    async with sem:
        try:
            resp = await client.get(url, follow_redirects=True, timeout=60.0)
            if resp.status_code == 200 and resp.content[:4] == b"%PDF":
                dest.write_bytes(resp.content)
                return True, None
            return False, f"HTTP {resp.status_code} ({resp.headers.get('content-type')})"
        except Exception as exc:
            return False, str(exc)


async def ingest_one(
    client: httpx.AsyncClient,
    spec: dict[str, Any],
    sem: asyncio.Semaphore,
    force: bool,
) -> dict[str, Any]:
    org = spec["org"]
    slug = spec["slug"]
    paper_dir = PAPERS_ROOT / org / slug
    paper_dir.mkdir(parents=True, exist_ok=True)
    meta_path = paper_dir / "metadata.json"

    if meta_path.exists() and (paper_dir / "article.md").exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    files: list[str] = []
    word_count = 0
    abstract = ""
    authors: list[str] = []

    if arxiv_id := spec.get("arxiv_id"):
        abs_url = f"https://arxiv.org/abs/{arxiv_id}"
        html_url = f"https://arxiv.org/html/{arxiv_id}"
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        source_url = abs_url

        # 1. Download PDF
        ok, pdf_err = await fetch_pdf(client, pdf_url, paper_dir / "paper.pdf", sem)
        if ok:
            files.append("paper.pdf")
        else:
            errors.append(f"pdf({pdf_url}): {pdf_err}")

        # 2. Fetch abs page for clean metadata/abstract/authors
        abs_html, abs_err = await fetch_html(client, abs_url, sem)
        if abs_html:
            abs_soup = BeautifulSoup(abs_html, "lxml")
            meta_abs = abs_soup.find("meta", attrs={"name": "citation_abstract"})
            if meta_abs and meta_abs.get("content"):
                abstract = " ".join(meta_abs["content"].split())
            authors = [
                m["content"].strip()
                for m in abs_soup.find_all("meta", attrs={"name": "citation_author"})
                if m.get("content")
            ]

        # 3. Try arXiv HTML5 full text (much cleaner than PDF text extraction)
        full_html, html_err = await fetch_html(client, html_url, sem)
        if full_html and "No HTML for" not in full_html and "ltx_document" in full_html:
            (paper_dir / "source.html").write_text(full_html, encoding="utf-8")
            files.append("source.html")
            article_md, word_count = html_to_clean_md(
                full_html, spec["title"], html_url, spec["published_date"]
            )
            (paper_dir / "article.md").write_text(article_md, encoding="utf-8")
            files.append("article.md")
        elif abs_html:
            (paper_dir / "source.html").write_text(abs_html, encoding="utf-8")
            files.append("source.html")
            author_line = ", ".join(authors) if authors else "See PDF"
            fallback_md = (
                f"# {spec['title']}\n\n"
                f"- **Source**: {abs_url}\n"
                f"- **PDF**: `paper.pdf` ({pdf_url})\n"
                f"- **Published**: {spec['published_date']}\n"
                f"- **Authors**: {author_line}\n\n"
                f"## Abstract\n\n{abstract or 'See paper.pdf for full text.'}\n"
            )
            (paper_dir / "article.md").write_text(fallback_md, encoding="utf-8")
            files.append("article.md")
            word_count = len(fallback_md.split())
        else:
            errors.append(f"html({html_url}): {html_err}; abs: {abs_err}")
    else:
        source_url = spec["web_url"]
        page_html, page_err = await fetch_html(client, source_url, sem)
        if page_html:
            (paper_dir / "source.html").write_text(page_html, encoding="utf-8")
            files.append("source.html")
            article_md, word_count = html_to_clean_md(
                page_html, spec["title"], source_url, spec["published_date"]
            )
            (paper_dir / "article.md").write_text(article_md, encoding="utf-8")
            files.append("article.md")
        else:
            errors.append(f"web({source_url}): {page_err}")

    meta = {
        "title": spec["title"],
        "org": org,
        "collection": spec["collection"],
        "slug": slug,
        "published_date": spec["published_date"],
        "authors": authors,
        "abstract": abstract,
        "arxiv_id": spec.get("arxiv_id"),
        "source_url": source_url,
        "demo_urls": spec.get("demo_urls", []),
        "word_count": word_count,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "files": sorted(set(files)),
        "errors": errors,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


async def main_async(args: argparse.Namespace) -> None:
    sem = asyncio.Semaphore(args.concurrency)
    targets = [p for p in CURATED_PAPERS if not args.org or p["org"] == args.org]
    console.print(f"[bold cyan]Ingesting {len(targets)} cross-lab interpretability papers...[/]")

    async with httpx.AsyncClient(headers=HEADERS) as client:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Downloading papers...", total=len(targets))

            async def _run(p: dict[str, Any]) -> dict[str, Any]:
                res = await ingest_one(client, p, sem, args.force)
                progress.advance(task)
                return res

            results = await asyncio.gather(*[_run(p) for p in targets])

    pdfs = sum(1 for r in results if "paper.pdf" in r.get("files", []))
    errs = [r for r in results if r.get("errors")]
    console.print(
        f"\n[bold green]Done![/] Papers processed: {len(results)} | "
        f"PDFs downloaded: {pdfs} | Papers with errors: {len(errs)}"
    )
    for r in errs:
        console.print(f"  [yellow]{r['org']}/{r['slug']}[/]: {r['errors']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest DeepMind, OpenAI, Redwood, EleutherAI, and foundational mech interp papers.")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests (polite to arXiv)")
    parser.add_argument("--force", action="store_true", help="Re-download existing papers")
    parser.add_argument("--org", type=str, default="", help="Filter by org (deepmind, openai, redwood, eleuther, foundational)")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
