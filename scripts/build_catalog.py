#!/usr/bin/env python3
"""Build master catalog/index.json and catalog/INDEX.md from papers/, explainers/, and experiments/."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPERS_ROOT = REPO_ROOT / "papers"
EXPLAINERS_ROOT = REPO_ROOT / "explainers"
EXPERIMENTS_ROOT = REPO_ROOT / "experiments"
CATALOG_ROOT = REPO_ROOT / "catalog"


def discover_slugs(root: Path) -> set[str]:
    if not root.exists():
        return set()
    return {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")}


def load_papers() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not PAPERS_ROOT.exists():
        return records

    explainer_slugs = discover_slugs(EXPLAINERS_ROOT)
    experiment_slugs = discover_slugs(EXPERIMENTS_ROOT)

    for meta_path in sorted(PAPERS_ROOT.rglob("metadata.json")):
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        rel_dir = meta_path.parent.relative_to(REPO_ROOT).as_posix()
        slug = data.get("slug", meta_path.parent.name)

        # Verify actual files on disk
        actual_files = sorted(
            f.name for f in meta_path.parent.iterdir() if f.is_file() and f.name != "metadata.json"
        )
        data["local_dir"] = rel_dir
        data["files"] = actual_files
        data["has_pdf"] = any(f.endswith(".pdf") for f in actual_files)
        data["has_full_paper"] = any(f.startswith("full_paper") or f.startswith("alignment_paper") for f in actual_files)
        data["has_explainer"] = slug in explainer_slugs
        data["has_experiment"] = slug in experiment_slugs
        records.append(data)

    # Sort: collection (team first), then published_date desc, then title
    records.sort(
        key=lambda r: (
            0 if r.get("collection") == "anthropic-interpretability-team" else 1,
            str(r.get("published_date") or ""),
            r.get("title", ""),
        ),
        reverse=False,
    )
    # Within each collection, sort newest first
    team = sorted(
        [r for r in records if r.get("collection") == "anthropic-interpretability-team"],
        key=lambda r: (str(r.get("published_date") or ""), r.get("slug", "")),
        reverse=True,
    )
    others = sorted(
        [r for r in records if r.get("collection") != "anthropic-interpretability-team"],
        key=lambda r: (r.get("org", ""), str(r.get("published_date") or ""), r.get("slug", "")),
        reverse=True,
    )
    return team + others


def render_markdown(records: list[dict[str, Any]]) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total = len(records)
    pdfs = sum(1 for r in records if r["has_pdf"])
    full_papers = sum(1 for r in records if r["has_full_paper"])
    explainers = sum(1 for r in records if r["has_explainer"])
    experiments = sum(1 for r in records if r["has_experiment"])

    lines = [
        "# Interpretability Paper Catalog",
        "",
        f"> Auto-generated on `{now}` by `scripts/build_catalog.py`. Do not edit by hand.",
        "",
        f"- **Total papers archived**: {total}",
        f"- **Linked full technical papers**: {full_papers}",
        f"- **Native PDFs downloaded**: {pdfs}",
        f"- **Interactive HTML Explainers**: {explainers}",
        f"- **Code Replications / Experiments**: {experiments}",
        "",
    ]

    collections: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        key = f"{r.get('org', 'unknown').title()} — {r.get('collection', 'general')}"
        collections.setdefault(key, []).append(r)

    for section, items in collections.items():
        lines.append(f"## {section} ({len(items)})")
        lines.append("")
        lines.append("| Date | Title | Local Artifacts | Formats | Explainer | Code |")
        lines.append("| :--- | :--- | :--- | :--- | :---: | :---: |")
        for r in items:
            date = r.get("published_date") or "—"
            title = r.get("title", r["slug"]).replace("|", "\\|")
            src_url = r.get("source_url", "")
            title_cell = f"[{title}]({src_url})" if src_url else title

            local_dir = r["local_dir"]
            artifacts = []
            if "article.md" in r["files"]:
                artifacts.append(f"[article.md](../{local_dir}/article.md)")
            for f in r["files"]:
                if f.startswith("full_paper") and f.endswith(".md"):
                    artifacts.append(f"[{f}](../{local_dir}/{f})")
                elif f.startswith("alignment_paper") and f.endswith(".md"):
                    artifacts.append(f"[{f}](../{local_dir}/{f})")
                elif f.endswith(".pdf"):
                    artifacts.append(f"[{f}](../{local_dir}/{f})")
            artifacts_cell = ", ".join(artifacts) if artifacts else f"[folder](../{local_dir}/)"

            fmts = []
            if any(f.endswith(".html") for f in r["files"]):
                fmts.append("HTML")
            if any(f.endswith(".md") for f in r["files"]):
                fmts.append("MD")
            if r["has_pdf"]:
                fmts.append("PDF")
            fmt_cell = " · ".join(fmts) or "—"

            exp_cell = f"[View](../explainers/{r['slug']}/index.html)" if r["has_explainer"] else "—"
            code_cell = f"[Code](../experiments/{r['slug']}/)" if r["has_experiment"] else "—"

            lines.append(f"| {date} | {title_cell} | {artifacts_cell} | {fmt_cell} | {exp_cell} | {code_cell} |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    CATALOG_ROOT.mkdir(parents=True, exist_ok=True)
    records = load_papers()

    index_json = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_papers": len(records),
        "papers": records,
    }
    (CATALOG_ROOT / "index.json").write_text(json.dumps(index_json, indent=2), encoding="utf-8")
    (CATALOG_ROOT / "INDEX.md").write_text(render_markdown(records), encoding="utf-8")
    print(f"Catalog built: {len(records)} papers -> catalog/index.json & catalog/INDEX.md")


if __name__ == "__main__":
    main()
