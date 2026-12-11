from __future__ import annotations

from datetime import datetime
import re

import pandas as pd

MAX_HISTORY_ITEMS = 30


def _clean_str(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if str(value) == "<NA>":
        return ""
    return str(value).strip()


def _clean_year(value) -> str:
    text = _clean_str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_paper_record(row: dict, extra_meta: dict | None = None) -> dict:
    """Convert a retrieved or corpus row into a clean bookmark dict."""
    meta = extra_meta or {}
    pmid = _clean_str(row.get("pmid"))
    return {
        "pmid": pmid,
        "title": _clean_str(row.get("title") or meta.get("title")),
        "abstract": _clean_str(row.get("abstract") or meta.get("abstract")),
        "authors": _clean_str(row.get("authors") or meta.get("authors")),
        "journal": _clean_str(row.get("journal") or meta.get("journal")),
        "publication_year": _clean_year(
            row.get("publication_year") or meta.get("publication_year")
        ),
        "organ": _clean_str(row.get("organ") or meta.get("organ")) or "unknown",
        "evidence_type": _clean_str(
            row.get("evidence_type") or meta.get("evidence_type")
        ) or "unknown",
        "publication_types": _clean_str(
            row.get("publication_types") or meta.get("publication_types")
        ),
        "mesh_terms": _clean_str(row.get("mesh_terms") or meta.get("mesh_terms")),
        "keywords": _clean_str(row.get("keywords") or meta.get("keywords")),
        "doi": _clean_str(row.get("doi") or meta.get("doi")),
        "pmc_id": _clean_str(row.get("pmc_id") or meta.get("pmc_id")),
        "url": _clean_str(row.get("url") or meta.get("url"))
        or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "note": _clean_str(row.get("note")),
    }


def record_search_history(
    history: list[dict],
    query: str,
    organ_choice: str,
    shown_organ: str,
    evidence_filter: str,
    year_range: tuple[int, int] | None,
    n_papers: int,
    n_evidence: int,
) -> list[dict]:
    """Prepend a search event, collapsing consecutive identical runs."""
    entry = {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "query": query.strip(),
        "organ_choice": organ_choice,
        "shown_organ": shown_organ,
        "evidence_filter": evidence_filter,
        "year_range": list(year_range) if year_range else None,
        "n_papers": int(n_papers),
        "n_evidence": int(n_evidence),
    }

    if history:
        latest = history[0]
        if (
            latest.get("query") == entry["query"]
            and latest.get("organ_choice") == entry["organ_choice"]
            and latest.get("evidence_filter") == entry["evidence_filter"]
            and latest.get("year_range") == entry["year_range"]
        ):
            history[0] = entry
            return history[:MAX_HISTORY_ITEMS]

    return [entry, *history][:MAX_HISTORY_ITEMS]


def format_search_markdown(
    query: str,
    shown_organ: str,
    evidence: list[dict],
    papers: pd.DataFrame,
) -> str:
    """Build a downloadable Markdown research summary for the current search."""
    lines = [
        "# TransplantLens Evidence Summary",
        "",
        f"**Query:** {query}",
        f"**Organ focus:** {shown_organ}",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Extracted Evidence",
        "",
    ]

    if not evidence:
        lines.append("_No abstract sentences met the extraction threshold._")
    else:
        for i, item in enumerate(evidence, start=1):
            lines.append(
                f"{i}. {item['sentence']} "
                f"([PMID {item['pmid']}]({item.get('url', '')}), "
                f"score {item['sentence_score']:.2f})"
            )

    lines.extend(["", "## Retrieved PubMed Sources", ""])
    for rank, row in enumerate(papers.to_dict("records"), start=1):
        pmid = _clean_str(row.get("pmid"))
        year = _clean_year(row.get("publication_year"))
        journal = _clean_str(row.get("journal"))
        url = _clean_str(row.get("url"))
        lines.append(f"### {rank}. {_clean_str(row.get('title'))} ({year})")
        lines.append(
            f"- **PMID:** [{pmid}]({url}) | **Journal:** {journal} | "
            f"**Organ:** {_clean_str(row.get('organ'))} | "
            f"**Evidence tag:** {_clean_str(row.get('evidence_type'))}"
        )
        lines.append(f"- **Abstract:** {_clean_str(row.get('abstract'))}")
        lines.append("")

    lines.extend([
        "---",
        "_For research and educational use only. Extractive summary of PubMed abstracts, not clinical advice._",
    ])
    return "\n".join(lines)


def format_saved_markdown(saved_papers: list[dict]) -> str:
    """Build a downloadable Markdown reading list from saved papers."""
    lines = [
        "# TransplantLens Saved Reading List",
        "",
        f"**Exported:** {datetime.now().strftime('%Y-%m-%d %H:%M')} | **Papers:** {len(saved_papers)}",
        "",
    ]
    for i, paper in enumerate(saved_papers, start=1):
        lines.append(f"## {i}. {paper.get('title', '')} ({paper.get('publication_year', '')})")
        lines.append(
            f"- **PMID:** [{paper.get('pmid', '')}]({paper.get('url', '')}) | "
            f"**Journal:** {paper.get('journal', '')} | "
            f"**Organ:** {paper.get('organ', '')} | "
            f"**Evidence:** {paper.get('evidence_type', '')}"
        )
        if paper.get("authors"):
            lines.append(f"- **Authors:** {paper['authors']}")
        if paper.get("doi"):
            lines.append(f"- **DOI:** {paper['doi']}")
        if paper.get("note"):
            lines.append(f"- **Research Note:** {paper['note']}")
        lines.append(f"\n{paper.get('abstract', '')}\n")
    return "\n".join(lines)


def _bib_escape(text: str) -> str:
    return text.replace("{", "\\{").replace("}", "\\}").replace("\n", " ").strip()


def format_bibtex(papers: list[dict]) -> str:
    """Format a list of paper dicts as BibTeX entries."""
    entries = []
    for paper in papers:
        pmid = _clean_str(paper.get("pmid")) or "unknown"
        year = _clean_year(paper.get("publication_year"))
        authors_raw = _clean_str(paper.get("authors"))
        authors_bib = " and ".join(
            a.strip() for a in authors_raw.split(";") if a.strip()
        )
        first_author = re.sub(r"[^a-zA-Z0-9]", "", authors_raw.split(";")[0].split()[-1]) if authors_raw else "pubmed"
        cite_key = f"{first_author.lower()}{year}_{pmid}"

        fields = [
            f"  title = {{{_bib_escape(_clean_str(paper.get('title')))}}}",
        ]
        if authors_bib:
            fields.append(f"  author = {{{_bib_escape(authors_bib)}}}")
        if paper.get("journal"):
            fields.append(f"  journal = {{{_bib_escape(_clean_str(paper.get('journal')))}}}")
        if year:
            fields.append(f"  year = {{{year}}}")
        if paper.get("doi"):
            fields.append(f"  doi = {{{_bib_escape(_clean_str(paper.get('doi')))}}}")
        if paper.get("url"):
            fields.append(f"  url = {{{_clean_str(paper.get('url'))}}}")
        fields.append(f"  pmid = {{{pmid}}}")

        entries.append(f"@article{{{cite_key},\n" + ",\n".join(fields) + "\n}")

    return "\n\n".join(entries)
