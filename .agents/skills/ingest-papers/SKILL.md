---
name: ingest-papers
description: Ingest interpretability research papers (HTML, Markdown, PDFs, metadata) from a research lab website, Transformer Circuits, or arXiv into papers/<org>/ and update catalog/.
---

# Ingest Papers Skill

Use this workflow when adding papers from a new organization (e.g., Google DeepMind, OpenAI, EleutherAI, Redwood Research, Apollo Research) or refreshing an existing org's archive.

## Steps

1. **Inspect the index page**:
   - Fetch the target research page with `httpx` / `curl` first.
   - If the page is client-side rendered (CSR) or dynamically paginated, use Playwright (`playwright.async_api`) to render the DOM and extract all paper links, titles, and dates.
2. **Write or update an idempotent scraper** in `scripts/ingest_<org>.py`:
   - Store each paper under `papers/<org>/<slug>/`.
   - Save `source.html`, clean extracted `article.md`, and `metadata.json`.
   - Follow primary outbound links to full technical papers (e.g., `transformer-circuits.pub`, `arxiv.org/pdf/...`, `alignment.anthropic.com`, direct `.pdf` links) and download them into the same paper folder (`full_paper.html`, `full_paper.md`, `paper.pdf`).
   - Use bounded concurrency (e.g., `asyncio.Semaphore(6)`) and polite User-Agent headers.
   - Skip already-downloaded files unless `--force` is passed.
3. **Handle edge cases**:
   - If any page returns 403/JS-challenge via `httpx`, automatically fall back to Playwright headless Chromium (and `page.pdf()` if a printable PDF is requested).
   - Log failures cleanly in `metadata.json` (`errors` field) rather than crashing the batch.
4. **Rebuild the master catalog**:
   - Run `uv run python scripts/build_catalog.py` to regenerate `catalog/index.json` and `catalog/INDEX.md`.
5. **Verify**:
   - Confirm file counts, non-empty markdown/PDFs, and report any failed URLs to the user.
