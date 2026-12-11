from __future__ import annotations

import html
import re

import streamlit as st

EVIDENCE_LABELS = {
    "clinical_or_human": ("Clinical / Human", "badge-clinical"),
    "systematic_review": ("Systematic Review", "badge-review"),
    "review": ("Review", "badge-review"),
    "preclinical": ("Preclinical", "badge-preclinical"),
    "other": ("Other", "badge-neutral"),
}

ORGAN_LABELS = {
    "kidney": ("Kidney", "badge-kidney"),
    "liver": ("Liver", "badge-liver"),
    "multi-organ": ("Multi-Organ", "badge-multi"),
    "heart": ("Heart", "badge-neutral"),
    "pancreas": ("Pancreas", "badge-neutral"),
}

RETRIEVAL_LABELS = {
    "hybrid": ("Hybrid (BM25 + Semantic)", "badge-teal"),
    "bm25_only": ("Lexical (BM25)", "badge-neutral"),
    "semantic_only": ("Semantic (FAISS)", "badge-neutral"),
}


def inject_styles() -> None:
    """Inject adaptive biomedical styling that fits both dark and light themes."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }
        .tl-hero {
            background: linear-gradient(135deg, rgba(20, 184, 166, 0.14), rgba(59, 130, 246, 0.09));
            border: 1px solid rgba(20, 184, 166, 0.28);
            border-radius: 16px;
            padding: 1.4rem 1.65rem;
            margin-bottom: 1rem;
        }
        .tl-hero-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.7rem;
        }
        .tl-title {
            display: inline-flex;
            align-items: center;
            gap: 0.7rem;
            font-size: 2rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.15;
        }
        .tl-logo-svg {
            width: 42px;
            height: 42px;
            flex-shrink: 0;
            filter: drop-shadow(0 2px 8px rgba(20, 184, 166, 0.25));
        }
        .tl-disclaimer {
            font-size: 0.82rem;
            padding: 0.55rem 0.85rem;
            border-radius: 10px;
            background: rgba(245, 158, 11, 0.10);
            border: 1px solid rgba(245, 158, 11, 0.28);
            opacity: 0.95;
        }
        .tl-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
            margin-top: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .tl-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.25rem;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.10);
            white-space: nowrap;
        }
        .badge-teal {
            background: rgba(20, 184, 166, 0.14);
            border-color: rgba(20, 184, 166, 0.38);
            color: #2dd4bf;
        }
        .badge-kidney {
            background: rgba(56, 189, 248, 0.14);
            border-color: rgba(56, 189, 248, 0.35);
            color: #38bdf8;
        }
        .badge-liver {
            background: rgba(251, 146, 60, 0.14);
            border-color: rgba(251, 146, 60, 0.35);
            color: #fb923c;
        }
        .badge-multi {
            background: rgba(167, 139, 250, 0.15);
            border-color: rgba(167, 139, 250, 0.35);
            color: #a78bfa;
        }
        .badge-clinical {
            background: rgba(34, 197, 94, 0.14);
            border-color: rgba(34, 197, 94, 0.35);
            color: #4ade80;
        }
        .badge-review {
            background: rgba(96, 165, 250, 0.14);
            border-color: rgba(96, 165, 250, 0.35);
            color: #60a5fa;
        }
        .badge-preclinical {
            background: rgba(244, 114, 182, 0.14);
            border-color: rgba(244, 114, 182, 0.35);
            color: #f472b6;
        }
        .badge-neutral {
            background: rgba(148, 163, 184, 0.12);
            border-color: rgba(148, 163, 184, 0.28);
        }
        .tl-evidence-card {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 4px solid #14b8a6;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.5rem;
        }
        .tl-evidence-text {
            font-size: 1.02rem;
            line-height: 1.55;
            margin: 0 0 0.55rem 0;
        }
        .tl-evidence-source {
            font-size: 0.82rem;
            opacity: 0.82;
            margin-top: 0.35rem;
        }
        .tl-abstract-box {
            background: rgba(148, 163, 184, 0.05);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            line-height: 1.6;
            font-size: 0.94rem;
        }
        .tl-highlight {
            background: rgba(20, 184, 166, 0.22);
            border-bottom: 2px solid rgba(20, 184, 166, 0.65);
            padding: 0.05rem 0.2rem;
            border-radius: 4px;
        }
        .tl-history-card {
            background: rgba(148, 163, 184, 0.05);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.5rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 0.7rem 0.9rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.4rem;
            line-height: 1.25;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.84rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(corpus_count: int | None, saved_count: int) -> None:
    """Render the top hero banner with corpus and bookmark status pills."""
    corpus_pill = (
        f"{corpus_count:,} PubMed Abstracts"
        if corpus_count is not None
        else "PubMed Machine-Perfusion Corpus"
    )
    st.markdown(
        f"""
        <div class="tl-hero">
            <div class="tl-hero-top">
                <h1 class="tl-title">
                    <svg class="tl-logo-svg" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                        <rect x="2" y="2" width="60" height="60" rx="16" fill="#0D1B2A" stroke="#14B8A6" stroke-width="2.5"/>
                        <path d="M18 16V26C18 32.627 23.373 38 30 38C36.627 38 42 32.627 42 26V16" stroke="#2DD4BF" stroke-width="3.6" stroke-linecap="round"/>
                        <circle cx="18" cy="15" r="2.8" fill="#F1F5F9"/>
                        <circle cx="42" cy="15" r="2.8" fill="#F1F5F9"/>
                        <path d="M30 38V44C30 48.971 34.029 53 39 53C43.971 53 48 48.971 48 44V35" stroke="#2DD4BF" stroke-width="3.6" stroke-linecap="round"/>
                        <circle cx="48" cy="29" r="6" fill="#0F172A" stroke="#38BDF8" stroke-width="3"/>
                        <circle cx="48" cy="29" r="2.2" fill="#F1F5F9"/>
                    </svg>
                    <span>TransplantLens</span>
                </h1>
                <div class="tl-pill-row">
                    <span class="tl-badge badge-teal">{html.escape(corpus_pill)}</span>
                    <span class="tl-badge badge-kidney">Kidney &amp; Liver</span>
                    <span class="tl-badge badge-neutral">★ {saved_count} Saved</span>
                </div>
            </div>
            <div class="tl-disclaimer">
                <strong>Research &amp; Educational Use Only:</strong> Statements are extracted verbatim
                from PubMed abstracts and are not AI-generated medical advice or clinical decision support.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str, css_class: str = "badge-neutral") -> str:
    return f'<span class="tl-badge {css_class}">{html.escape(label)}</span>'


def format_paper_badges(row: dict) -> str:
    """Build HTML badge row for organ, evidence type, year, and retrieval source."""
    organ_raw = str(row.get("organ") or "").strip().lower()
    ev_raw = str(row.get("evidence_type") or "").strip().lower()
    src_raw = str(row.get("retrieval_source") or "").strip().lower()
    year_raw = str(row.get("publication_year") or "").strip()
    if year_raw.endswith(".0"):
        year_raw = year_raw[:-2]

    organ_label, organ_cls = ORGAN_LABELS.get(organ_raw, (organ_raw.title() or "Unknown", "badge-neutral"))
    ev_label, ev_cls = EVIDENCE_LABELS.get(ev_raw, (ev_raw or "Unknown", "badge-neutral"))

    badges = [
        badge_html(f"Organ: {organ_label}", organ_cls),
        badge_html(ev_label, ev_cls),
    ]
    if year_raw and year_raw not in ("nan", "<NA>", "None"):
        badges.append(badge_html(year_raw, "badge-neutral"))
    if src_raw in RETRIEVAL_LABELS:
        src_label, src_cls = RETRIEVAL_LABELS[src_raw]
        badges.append(badge_html(src_label, src_cls))

    return '<div class="tl-pill-row">' + "".join(badges) + "</div>"


def render_evidence_card(index: int, item: dict) -> None:
    """Render a styled evidence extraction card."""
    section = str(item.get("section") or "").strip().title()
    pills = [
        badge_html(f"#{index}", "badge-teal"),
        badge_html(f"PMID {item.get('pmid', '')}", "badge-neutral"),
        badge_html(f"Source rank #{item.get('paper_rank', '-')}", "badge-neutral"),
        badge_html(f"Relevance {float(item.get('sentence_score', 0)):.2f}", "badge-teal"),
    ]
    if section:
        pills.append(badge_html(section, "badge-review"))

    sentence_html = html.escape(str(item.get("sentence", "")))
    title_html = html.escape(str(item.get("title", "")))
    journal = html.escape(str(item.get("journal", "")))
    year = str(item.get("publication_year") or "").strip()
    if year.endswith(".0"):
        year = year[:-2]
    meta_line = f"{title_html}"
    if journal or year:
        meta_line += f" — <em>{journal}</em>" + (f" ({html.escape(year)})" if year and year != "<NA>" else "")

    st.markdown(
        f"""
        <div class="tl-evidence-card">
            <div class="tl-pill-row">{"".join(pills)}</div>
            <p class="tl-evidence-text">{sentence_html}</p>
            <div class="tl-evidence-source">{meta_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def highlight_abstract_html(abstract: str, snippets: list[str]) -> str:
    """Escape abstract text and highlight extracted evidence sentences inside it."""
    escaped_abstract = html.escape(abstract or "No abstract available.")
    for snippet in snippets:
        clean_snippet = (snippet or "").strip()
        if len(clean_snippet) < 20:
            continue
        escaped_snippet = html.escape(clean_snippet)
        pattern = re.compile(re.escape(escaped_snippet), re.IGNORECASE)
        escaped_abstract = pattern.sub(
            lambda m: f'<mark class="tl-highlight">{m.group(0)}</mark>',
            escaped_abstract,
            count=1,
        )
    return f'<div class="tl-abstract-box">{escaped_abstract}</div>'
