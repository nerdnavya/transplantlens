from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from uuid import uuid4

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
ICON_PATH = APP_DIR / "assets" / "icon.png"
INDEX_CONFIG_PATH = PROJECT_ROOT / "data" / "processed" / "faiss" / "index_config.json"
LABELED_PAPERS_PATH = PROJECT_ROOT / "data" / "processed" / "papers_labeled.csv"

for path in (APP_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from extractive_answer import AUTO, get_search_engine, infer_query_organ, retrieve_evidence  # noqa: E402
from storage import save_feedback  # noqa: E402
from ui_styles import (  # noqa: E402
    format_paper_badges,
    highlight_abstract_html,
    inject_styles,
    render_evidence_card,
    render_hero,
)
from workspace_store import (  # noqa: E402
    format_bibtex,
    format_saved_markdown,
    format_search_markdown,
    normalize_paper_record,
    record_search_history,
)

DEFAULT_QUERY = (
    "Which biomarkers are used to evaluate kidney graft viability "
    "during normothermic machine perfusion?"
)

EXAMPLES = [
    "How is lactate clearance used to assess liver viability during normothermic perfusion?",
    "Which biomarkers are used to evaluate kidney graft viability during normothermic machine perfusion?",
    "What research exists on ischemia reperfusion injury in kidney transplantation?",
    "How do hypothermic and normothermic machine perfusion compare for kidney preservation?",
]

EVIDENCE_FILTER_OPTIONS = [
    ("All", "All study types"),
    ("clinical_or_human", "Clinical / Human"),
    ("systematic_review", "Systematic Review"),
    ("review", "Review"),
    ("preclinical", "Preclinical"),
    ("other", "Other"),
]
EVIDENCE_FILTER_KEYS = [k for k, _ in EVIDENCE_FILTER_OPTIONS]
EVIDENCE_FILTER_LABELS = dict(EVIDENCE_FILTER_OPTIONS)

st.set_page_config(
    page_title="TransplantLens",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading retrieval and cross-encoder ranking models...")
def load_search_engine():
    return get_search_engine()


@st.cache_data
def get_corpus_count() -> int | None:
    """Return the indexed document count without loading retrieval models."""
    if INDEX_CONFIG_PATH.exists():
        try:
            config = json.loads(INDEX_CONFIG_PATH.read_text(encoding="utf-8"))
            count = config.get("num_documents")
            if isinstance(count, int):
                return count
        except (OSError, json.JSONDecodeError):
            pass

    if LABELED_PAPERS_PATH.exists():
        try:
            return len(pd.read_csv(LABELED_PAPERS_PATH, usecols=["pmid"]))
        except (OSError, ValueError):
            pass

    return None


@st.cache_data
def load_corpus_dataframe() -> pd.DataFrame:
    """Load processed paper metadata for enrichment and Corpus Explorer."""
    if not LABELED_PAPERS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(LABELED_PAPERS_PATH, dtype={"pmid": str}).fillna("")
    df["pmid"] = df["pmid"].astype(str).str.strip()
    df["year_num"] = pd.to_numeric(df.get("publication_year"), errors="coerce")
    return df


@st.cache_data
def get_corpus_lookup() -> dict[str, dict]:
    """Map PMID -> full metadata dict (authors, DOI, PMC ID, etc.)."""
    df = load_corpus_dataframe()
    if df.empty:
        return {}
    return {row["pmid"]: row for row in df.to_dict("records") if row.get("pmid")}


@st.cache_data
def get_year_bounds() -> tuple[int, int]:
    df = load_corpus_dataframe()
    if df.empty or "year_num" not in df.columns:
        return (1990, 2026)
    years = df["year_num"].dropna()
    if years.empty:
        return (1990, 2026)
    return (int(years.min()), int(years.max()))


def _configured_database_url() -> str | None:
    """Read DATABASE_URL from env or Streamlit secrets without failing if unconfigured."""
    env_url = os.environ.get("DATABASE_URL")
    if env_url:
        return env_url
    try:
        return st.secrets.get("DATABASE_URL")
    except Exception:
        return None


def init_session_state() -> None:
    min_year, max_year = get_year_bounds()
    defaults = {
        "feedback_session_id": str(uuid4()),
        "feedback_ratings": {},
        "saved_papers": {},
        "history": [],
        "active_tab": "search",
        "query": DEFAULT_QUERY,
        "organ_choice": "Auto-detect",
        "evidence_filter": "All",
        "year_range": (min_year, max_year),
        "top_k_papers": 5,
        "candidate_k": 30,
        "max_evidence_sentences": 5,
        "last_result": None,
        "trigger_search": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def toggle_save_paper(row: dict) -> None:
    pmid = str(row.get("pmid") or "").strip()
    if not pmid:
        return
    saved = st.session_state["saved_papers"]
    if pmid in saved:
        del saved[pmid]
        st.toast(f"Removed PMID {pmid} from saved papers.")
    else:
        extra_meta = get_corpus_lookup().get(pmid, {})
        saved[pmid] = normalize_paper_record(row, extra_meta=extra_meta)
        st.toast(f"Saved PMID {pmid} to reading list.")


def queue_example_search(text: str) -> None:
    st.session_state["query"] = text
    st.session_state["active_tab"] = "search"
    st.session_state["trigger_search"] = True


def queue_history_search(entry: dict) -> None:
    min_year, max_year = get_year_bounds()
    st.session_state["query"] = entry.get("query", DEFAULT_QUERY)
    st.session_state["organ_choice"] = entry.get("organ_choice", "Auto-detect")
    st.session_state["evidence_filter"] = entry.get("evidence_filter", "All")
    yr = entry.get("year_range")
    if isinstance(yr, list) and len(yr) == 2:
        st.session_state["year_range"] = (max(min_year, int(yr[0])), min(max_year, int(yr[1])))
    st.session_state["active_tab"] = "search"
    st.session_state["trigger_search"] = True


def queue_primary_search() -> None:
    st.session_state["active_tab"] = "search"
    st.session_state["trigger_search"] = True


def clear_history() -> None:
    st.session_state["history"] = []


def clear_saved_papers() -> None:
    st.session_state["saved_papers"] = {}


def update_paper_note(pmid: str, note_key: str) -> None:
    saved = st.session_state["saved_papers"]
    if pmid in saved:
        saved[pmid]["note"] = st.session_state.get(note_key, "").strip()
        st.toast(f"Updated note for PMID {pmid}.")


def rate_evidence_item(
    query: str,
    organ: str,
    pmid: str,
    sentence: str,
    rating: int,
) -> None:
    """Persist per-session evidence rating to hosted Postgres or local SQLite."""
    key = (query, pmid, sentence)
    st.session_state["feedback_ratings"][key] = rating
    try:
        save_feedback(
            session_id=st.session_state["feedback_session_id"],
            query=query,
            organ=organ,
            pmid=pmid,
            sentence=sentence,
            rating=rating,
            database_url=_configured_database_url(),
        )
        st.toast("Thanks for the feedback!")
    except Exception:
        st.toast("Rating saved for this session (feedback database unavailable).")


def escape_md(text: str) -> str:
    """Stop '$' from being rendered as LaTeX in st.markdown."""
    return str(text).replace("$", r"\$")


def _fmt_rank(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    try:
        return f"#{int(float(value))}"
    except (TypeError, ValueError):
        return "—"


def _fmt_float(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def execute_search() -> None:
    """Run hybrid retrieval + reranking + extractive selection and store results."""
    query = st.session_state["query"].strip()
    if not query:
        st.error("Please enter a research question.")
        return

    organ_choice = st.session_state["organ_choice"]
    evidence_filter = st.session_state["evidence_filter"]
    year_range = st.session_state["year_range"]
    top_k_papers = st.session_state["top_k_papers"]
    candidate_k = st.session_state["candidate_k"]
    max_evidence = st.session_state["max_evidence_sentences"]
    min_year, max_year = get_year_bounds()

    if organ_choice == "Auto-detect":
        organ_filter = AUTO
        detected = infer_query_organ(query)
        shown_organ = detected.title() if detected else "All"
    elif organ_choice == "All":
        organ_filter = None
        shown_organ = "All"
    else:
        organ_filter = organ_choice.lower()
        shown_organ = organ_choice

    post_filter_active = (
        evidence_filter != "All"
        or year_range != (min_year, max_year)
    )
    fetch_k = max(top_k_papers, min(candidate_k, 25)) if post_filter_active else top_k_papers

    try:
        engine = load_search_engine()
    except FileNotFoundError as exc:
        st.error(
            "Dataset or FAISS index files are missing. Run the data pipeline first "
            "(`fetch_pubmed_xml.py` -> `parse_pubmed_xml.py` -> `add_metadata_labels.py` "
            f"-> `build_faiss_index.py`).\n\nDetails: {exc}"
        )
        return

    with st.spinner("Retrieving, reranking, and extracting PubMed evidence..."):
        papers, evidence = retrieve_evidence(
            query=query,
            top_k_papers=fetch_k,
            candidate_k=candidate_k,
            max_evidence_sentences=max_evidence * 3 if post_filter_active else max_evidence,
            search_engine=engine,
            organ_filter=organ_filter,
        )

        empty_reason = None
        if papers.empty:
            mentioned = infer_query_organ(query)
            if mentioned in ("heart", "pancreas"):
                empty_reason = (
                    f"This prototype focuses on **kidney and liver** machine perfusion, "
                    f"so it has insufficient coverage for **{mentioned}**."
                )
            else:
                empty_reason = (
                    "Your question didn't match the **kidney and liver machine perfusion** "
                    "corpus closely enough. Try rephrasing or switching Organ filter to **All**."
                )
        elif post_filter_active:
            filtered = papers.copy()
            if evidence_filter != "All" and "evidence_type" in filtered.columns:
                filtered = filtered[
                    filtered["evidence_type"].astype(str).str.lower() == evidence_filter.lower()
                ]
            if "publication_year" in filtered.columns:
                yrs = pd.to_numeric(filtered["publication_year"], errors="coerce")
                filtered = filtered[yrs.between(year_range[0], year_range[1], inclusive="both")]

            papers = filtered.head(top_k_papers).reset_index(drop=True)
            if papers.empty:
                evidence = []
                empty_reason = (
                    "Papers matched your query, but none matched your active **Study type** "
                    "or **Publication year** filters. Try widening those filters."
                )
            else:
                rank_by_pmid = {
                    str(row["pmid"]): idx
                    for idx, row in enumerate(papers.to_dict("records"), start=1)
                }
                filtered_evidence = []
                for item in evidence:
                    pmid = str(item.get("pmid", ""))
                    if pmid in rank_by_pmid:
                        updated = dict(item)
                        updated["paper_rank"] = rank_by_pmid[pmid]
                        filtered_evidence.append(updated)
                evidence = filtered_evidence[:max_evidence]

    st.session_state["last_result"] = {
        "query": query,
        "organ_choice": organ_choice,
        "shown_organ": shown_organ,
        "evidence_filter": evidence_filter,
        "year_range": year_range,
        "papers": papers,
        "evidence": evidence,
        "empty_reason": empty_reason,
    }

    st.session_state["history"] = record_search_history(
        history=st.session_state["history"],
        query=query,
        organ_choice=organ_choice,
        shown_organ=shown_organ,
        evidence_filter=evidence_filter,
        year_range=year_range,
        n_papers=len(papers),
        n_evidence=len(evidence),
    )


def render_evidence_section(
    evidence: list[dict],
    papers: pd.DataFrame,
    query: str,
    organ: str,
) -> None:
    st.subheader("Extracted Evidence")
    st.caption(
        "Verbatim statements extracted from top-ranked PubMed abstracts—grounded directly "
        "in source text rather than generative synthesis."
    )

    if not evidence:
        st.warning(
            "Papers were retrieved, but no individual sentences exceeded the extraction "
            "relevance threshold. Review the retrieved abstracts below or rephrase your query."
        )
        return

    papers_by_pmid = {
        str(row.get("pmid", "")): row
        for row in papers.to_dict("records")
    }
    saved = st.session_state["saved_papers"]
    ratings = st.session_state["feedback_ratings"]

    for index, item in enumerate(evidence, start=1):
        pmid = str(item.get("pmid", ""))
        sentence = str(item.get("sentence", ""))
        render_evidence_card(index, item)

        current_rating = ratings.get((query, pmid, sentence))
        col_btn1, col_btn2, col_up, col_down, _ = st.columns([1.1, 1.05, 1.15, 0.95, 1.75])
        with col_btn1:
            if item.get("url"):
                st.link_button("PubMed ↗", item["url"], use_container_width=True)
        with col_btn2:
            is_saved = pmid in saved
            paper_row = papers_by_pmid.get(pmid, item)
            st.button(
                "★ Saved" if is_saved else "☆ Save",
                key=f"save_ev_{index}_{pmid}",
                on_click=toggle_save_paper,
                args=(paper_row,),
                use_container_width=True,
            )
        with col_up:
            st.button(
                "👍 Helpful ✓" if current_rating == 1 else "👍 Helpful",
                key=f"fb_up_{index}_{pmid}",
                on_click=rate_evidence_item,
                args=(query, organ, pmid, sentence, 1),
                use_container_width=True,
            )
        with col_down:
            st.button(
                "👎 Off ✓" if current_rating == -1 else "👎 Off",
                key=f"fb_down_{index}_{pmid}",
                on_click=rate_evidence_item,
                args=(query, organ, pmid, sentence, -1),
                use_container_width=True,
            )


def render_sources_section(papers: pd.DataFrame, evidence: list[dict]) -> None:
    st.subheader("Retrieved PubMed Sources")
    lookup = get_corpus_lookup()
    saved = st.session_state["saved_papers"]

    snippets_by_pmid: dict[str, list[str]] = {}
    for item in evidence:
        pmid = str(item.get("pmid", ""))
        snippets_by_pmid.setdefault(pmid, []).append(item.get("sentence", ""))

    for rank, row in enumerate(papers.to_dict("records"), start=1):
        pmid = str(row.get("pmid", "")).strip()
        meta = lookup.get(pmid, {})
        year = str(row.get("publication_year") or "").replace(".0", "")
        title = row.get("title", "Untitled")
        is_saved = pmid in saved
        star_prefix = "★ " if is_saved else ""

        with st.expander(f"{rank}. {star_prefix}{title} ({year})", expanded=(rank == 1)):
            st.markdown(format_paper_badges(row), unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cross-Encoder", _fmt_float(row.get("rerank_score"), 3))
            m2.metric("RRF Fusion", _fmt_float(row.get("rrf_score"), 4))
            m3.metric("BM25 Rank", _fmt_rank(row.get("bm25_rank")))
            m4.metric("Semantic Rank", _fmt_rank(row.get("semantic_rank")))

            authors = meta.get("authors") or row.get("authors") or ""
            doi = meta.get("doi") or row.get("doi") or ""
            journal = row.get("journal", "")

            info_bits = [f"**PMID:** `{pmid}`"]
            if journal:
                info_bits.append(f"**Journal:** {escape_md(journal)}")
            if doi:
                info_bits.append(f"**DOI:** `{doi}`")
            st.markdown(" · ".join(info_bits))

            if authors:
                st.caption(f"Authors: {authors}")
            if row.get("publication_types"):
                st.caption(f"Publication types: {row['publication_types']}")

            st.markdown("**Abstract** *(extracted evidence highlighted)*")
            st.markdown(
                highlight_abstract_html(row.get("abstract", ""), snippets_by_pmid.get(pmid, [])),
                unsafe_allow_html=True,
            )

            mesh = row.get("mesh_terms") or meta.get("mesh_terms")
            if mesh:
                st.caption(f"MeSH terms: {mesh}")

            st.write("")
            act1, act2, _ = st.columns([1.4, 1.3, 3.3])
            with act1:
                if row.get("url"):
                    st.link_button("View in PubMed ↗", row["url"], use_container_width=True)
            with act2:
                st.button(
                    "★ Saved in Library" if is_saved else "☆ Save Paper",
                    key=f"save_src_{rank}_{pmid}",
                    on_click=toggle_save_paper,
                    args=(row,),
                    use_container_width=True,
                )


def render_search_tab() -> None:
    st.text_area(
        "Ask a biomedical research question",
        key="query",
        height=96,
        placeholder="Example: How is lactate clearance used to assess liver viability during normothermic machine perfusion?",
    )

    col_go, col_hint = st.columns([2, 3])
    with col_go:
        st.button(
            "Search PubMed Evidence",
            type="primary",
            use_container_width=True,
            on_click=queue_primary_search,
        )
    with col_hint:
        st.caption(
            "Tip: Click any example in the sidebar or re-run a past search in **History** to run it automatically."
        )

    if st.session_state.get("trigger_search"):
        st.session_state["trigger_search"] = False
        execute_search()

    result = st.session_state.get("last_result")
    if result is None:
        st.info(
            "Click **Search PubMed Evidence** above or select an example question in the sidebar to begin."
        )
        return

    papers: pd.DataFrame = result["papers"]
    evidence: list[dict] = result["evidence"]

    if result.get("empty_reason"):
        st.warning(result["empty_reason"])
        return

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Retrieved Papers", len(papers))
    c2.metric("Extracted Evidence", len(evidence))
    c3.metric("Organ Focus", result["shown_organ"])
    c4.metric(
        "Study Filter",
        EVIDENCE_FILTER_LABELS.get(result["evidence_filter"], result["evidence_filter"]),
    )

    with st.expander("Export current search results", expanded=False):
        dl1, dl2, dl3 = st.columns(3)
        md_report = format_search_markdown(
            query=result["query"],
            shown_organ=result["shown_organ"],
            evidence=evidence,
            papers=papers,
        )
        dl1.download_button(
            "Download Markdown Summary (.md)",
            data=md_report,
            file_name="transplantlens_evidence.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            "Download Papers CSV (.csv)",
            data=papers.to_csv(index=False),
            file_name="transplantlens_papers.csv",
            mime="text/csv",
            use_container_width=True,
        )
        lookup = get_corpus_lookup()
        enriched = [
            normalize_paper_record(r, extra_meta=lookup.get(str(r.get("pmid", "")), {}))
            for r in papers.to_dict("records")
        ]
        dl3.download_button(
            "Download BibTeX (.bib)",
            data=format_bibtex(enriched),
            file_name="transplantlens_citations.bib",
            mime="application/x-bibtex",
            use_container_width=True,
        )

    st.write("")
    render_evidence_section(
        evidence,
        papers,
        query=result["query"],
        organ=result["shown_organ"],
    )
    st.divider()
    render_sources_section(papers, evidence)


def render_saved_tab() -> None:
    saved_dict: dict[str, dict] = st.session_state["saved_papers"]
    st.subheader(f"Saved Papers ({len(saved_dict)})")

    if not saved_dict:
        st.info(
            "You haven't saved any papers yet. Click **☆ Save paper** on any evidence card, "
            "retrieved source, or Corpus Explorer paper to build your reading list."
        )
        return

    saved_list = list(saved_dict.values())

    f1, f2, f3 = st.columns([2, 1, 1])
    search_filter = f1.text_input("Filter saved papers", placeholder="Search title, journal, PMID, or note...")
    organ_opts = ["All"] + sorted({p.get("organ", "unknown") for p in saved_list})
    organ_pick = f2.selectbox("Organ", organ_opts, key="saved_organ_filter")
    ev_opts = ["All"] + sorted({p.get("evidence_type", "unknown") for p in saved_list})
    ev_pick = f3.selectbox("Study type", ev_opts, key="saved_ev_filter")

    filtered = []
    q_low = search_filter.strip().lower()
    for p in saved_list:
        if organ_pick != "All" and p.get("organ") != organ_pick:
            continue
        if ev_pick != "All" and p.get("evidence_type") != ev_pick:
            continue
        if q_low:
            hay = " ".join([
                p.get("pmid", ""),
                p.get("title", ""),
                p.get("journal", ""),
                p.get("note", ""),
                p.get("authors", ""),
            ]).lower()
            if q_low not in hay:
                continue
        filtered.append(p)

    ex1, ex2, ex3, ex4 = st.columns([1.3, 1.3, 1.3, 1])
    ex1.download_button(
        "Export Reading List (.md)",
        data=format_saved_markdown(filtered),
        file_name="transplantlens_saved_papers.md",
        mime="text/markdown",
        use_container_width=True,
        disabled=not filtered,
    )
    ex2.download_button(
        "Export BibTeX (.bib)",
        data=format_bibtex(filtered),
        file_name="transplantlens_saved.bib",
        mime="application/x-bibtex",
        use_container_width=True,
        disabled=not filtered,
    )
    ex3.download_button(
        "Export CSV (.csv)",
        data=pd.DataFrame(filtered).to_csv(index=False) if filtered else "",
        file_name="transplantlens_saved.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=not filtered,
    )
    ex4.button("Clear all", on_click=clear_saved_papers, use_container_width=True)

    st.divider()
    if not filtered:
        st.warning("No saved papers match your current filters.")
        return

    for paper in reversed(filtered):
        pmid = paper.get("pmid", "")
        year = paper.get("publication_year", "")
        with st.expander(f"★ {paper.get('title', 'Untitled')} ({year}) — PMID {pmid}", expanded=False):
            st.markdown(format_paper_badges(paper), unsafe_allow_html=True)
            if paper.get("authors"):
                st.caption(f"Authors: {paper['authors']}")
            st.markdown(
                f"**Journal:** {escape_md(paper.get('journal', ''))} · "
                f"**Saved:** {paper.get('saved_at', '')}"
                + (f" · **DOI:** `{paper['doi']}`" if paper.get("doi") else "")
            )
            st.markdown(highlight_abstract_html(paper.get("abstract", ""), []), unsafe_allow_html=True)

            note_key = f"note_input_{pmid}"
            st.text_area(
                "Research note",
                value=paper.get("note", ""),
                key=note_key,
                height=72,
                placeholder="Add your takeaways, biomarker thresholds, or follow-up notes...",
            )
            b1, b2, b3, _ = st.columns([1.1, 1.2, 1.2, 2.5])
            b1.button(
                "Save note",
                key=f"save_note_btn_{pmid}",
                on_click=update_paper_note,
                args=(pmid, note_key),
                use_container_width=True,
            )
            if paper.get("url"):
                b2.link_button("PubMed ↗", paper["url"], use_container_width=True)
            b3.button(
                "Remove",
                key=f"remove_saved_{pmid}",
                on_click=toggle_save_paper,
                args=(paper,),
                use_container_width=True,
            )


def render_history_tab() -> None:
    history: list[dict] = st.session_state["history"]
    h1, h2 = st.columns([4, 1])
    h1.subheader(f"Search History ({len(history)})")
    if history:
        h2.button("Clear history", on_click=clear_history, use_container_width=True)

    if not history:
        st.info("Your search history will appear here automatically as you run queries.")
        return

    for idx, entry in enumerate(history):
        col_info, col_btn = st.columns([4.5, 1])
        with col_info:
            yr = entry.get("year_range")
            yr_text = f"{yr[0]}–{yr[1]}" if isinstance(yr, list) and len(yr) == 2 else "All years"
            ev_label = EVIDENCE_FILTER_LABELS.get(entry.get("evidence_filter", "All"), "All")
            st.markdown(
                f"""
                <div class="tl-history-card">
                    <strong>{escape_md(entry.get('query', ''))}</strong><br/>
                    <span style="font-size: 0.82rem; opacity: 0.82;">
                        {entry.get('timestamp', '')} · Organ: <strong>{entry.get('shown_organ', 'All')}</strong> ·
                        Study type: <strong>{ev_label}</strong> · Years: <strong>{yr_text}</strong> ·
                        Found {entry.get('n_papers', 0)} papers / {entry.get('n_evidence', 0)} evidence
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_btn:
            st.write("")
            st.button(
                "Re-run ↻",
                key=f"rerun_hist_{idx}_{entry.get('id', idx)}",
                on_click=queue_history_search,
                args=(entry,),
                use_container_width=True,
            )


def render_corpus_tab() -> None:
    df = load_corpus_dataframe()
    st.subheader("PubMed Corpus Explorer")
    if df.empty:
        st.error("Processed corpus (`data/processed/papers_labeled.csv`) not found.")
        return

    years = df["year_num"].dropna()
    yr_span = f"{int(years.min())}–{int(years.max())}" if not years.empty else "N/A"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Abstracts", f"{len(df):,}")
    k2.metric("Liver Papers", f"{int((df['organ'] == 'liver').sum()):,}")
    k3.metric("Kidney Papers", f"{int((df['organ'] == 'kidney').sum()):,}")
    k4.metric("Year Coverage", yr_span)

    ch1, ch2, ch3 = st.columns(3)
    with ch1:
        st.markdown("**Papers by Organ**")
        st.bar_chart(df["organ"].value_counts())
    with ch2:
        st.markdown("**Papers by Evidence Type**")
        st.bar_chart(df["evidence_type"].value_counts())
    with ch3:
        st.markdown("**Publications by Year**")
        yr_counts = years.astype(int).value_counts().sort_index()
        st.bar_chart(yr_counts)

    st.divider()
    st.markdown("**Browse & Bookmark Corpus Papers**")
    cf1, cf2, cf3 = st.columns([2, 1, 1])
    kw = cf1.text_input("Keyword filter", placeholder="e.g., lactate, flavin, D-HOPE, biomarker...")
    organ_pick = cf2.selectbox("Organ", ["All", "liver", "kidney", "multi-organ", "heart", "pancreas"], key="exp_organ")
    ev_pick = cf3.selectbox("Study type", EVIDENCE_FILTER_KEYS, format_func=lambda k: EVIDENCE_FILTER_LABELS[k], key="exp_ev")

    view = df.copy()
    if organ_pick != "All":
        view = view[view["organ"] == organ_pick]
    if ev_pick != "All":
        view = view[view["evidence_type"] == ev_pick]
    if kw.strip():
        mask = (
            view["title"].str.contains(kw.strip(), case=False, na=False)
            | view["abstract"].str.contains(kw.strip(), case=False, na=False)
        )
        view = view[mask]

    st.caption(f"Showing {min(len(view), 200)} of {len(view):,} matching papers")
    display_cols = ["pmid", "title", "organ", "evidence_type", "publication_year", "journal", "url"]
    st.dataframe(
        view[display_cols].head(200),
        use_container_width=True,
        hide_index=True,
        column_config={
            "url": st.column_config.LinkColumn("PubMed"),
            "publication_year": st.column_config.TextColumn("Year"),
        },
    )

    if not view.empty:
        pmids = view["pmid"].head(50).tolist()
        titles = {r["pmid"]: f"{r['pmid']} — {r['title'][:90]}" for r in view.head(50).to_dict("records")}
        selected_pmid = st.selectbox(
            "Inspect & bookmark a paper from the table",
            options=pmids,
            format_func=lambda p: titles.get(p, p),
        )
        row = view[view["pmid"] == selected_pmid].iloc[0].to_dict()
        saved = st.session_state["saved_papers"]
        is_saved = selected_pmid in saved
        st.markdown(format_paper_badges(row), unsafe_allow_html=True)
        st.markdown(highlight_abstract_html(row.get("abstract", ""), []), unsafe_allow_html=True)
        b1, b2, _ = st.columns([1.3, 1.3, 3.4])
        with b1:
            if row.get("url"):
                st.link_button("View in PubMed ↗", row["url"], use_container_width=True)
        with b2:
            st.button(
                "★ Saved in Library" if is_saved else "☆ Save Paper",
                key=f"corpus_save_{selected_pmid}",
                on_click=toggle_save_paper,
                args=(row,),
                use_container_width=True,
            )


def render_sidebar() -> None:
    min_year, max_year = get_year_bounds()
    with st.sidebar:
        st.header("Corpus Scope")
        corpus_count = get_corpus_count()
        if corpus_count is not None:
            st.write(f"Searching **{corpus_count:,} PubMed abstracts** focused on:")
        else:
            st.write("Searching PubMed abstracts focused on:")
        st.markdown(
            """
            - Kidney & liver machine perfusion
            - Organ viability assessment
            - Biomarkers & graft outcomes
            - Ischemia-reperfusion injury
            """
        )

        st.divider()
        st.header("Search & Filters")
        st.selectbox("Organ filter", ["Auto-detect", "All", "Kidney", "Liver"], key="organ_choice")
        st.selectbox(
            "Study type filter",
            options=EVIDENCE_FILTER_KEYS,
            format_func=lambda k: EVIDENCE_FILTER_LABELS[k],
            key="evidence_filter",
        )
        st.slider("Publication year range", min_year, max_year, key="year_range")
        st.slider("Final retrieved papers", 3, 10, key="top_k_papers")
        st.slider("Max evidence sentences", 3, 10, key="max_evidence_sentences")
        st.slider("Candidates before reranking", 10, 50, step=5, key="candidate_k")

        st.divider()
        st.header("Try an Example")
        for i, example in enumerate(EXAMPLES):
            st.button(
                example,
                key=f"example_{i}",
                on_click=queue_example_search,
                args=(example,),
                use_container_width=True,
            )

        history = st.session_state.get("history", [])
        if history:
            st.divider()
            st.header("Recent Searches")
            for i, entry in enumerate(history[:3]):
                label = entry.get("query", "")
                short = label if len(label) <= 58 else label[:55] + "..."
                st.button(
                    f"↻ {short}",
                    key=f"sidebar_hist_{i}",
                    on_click=queue_history_search,
                    args=(entry,),
                    use_container_width=True,
                )


def main() -> None:
    init_session_state()
    inject_styles()

    corpus_count = get_corpus_count()
    saved_count = len(st.session_state["saved_papers"])
    render_hero(corpus_count=corpus_count, saved_count=saved_count)
    render_sidebar()

    history_count = len(st.session_state["history"])
    nav_labels = {
        "search": "🔍 Evidence Search",
        "saved": f"★ Saved Papers ({saved_count})",
        "history": f"🕘 History ({history_count})",
        "corpus": "📊 Corpus Explorer",
    }
    st.segmented_control(
        "Workspace view",
        options=["search", "saved", "history", "corpus"],
        format_func=lambda k: nav_labels[k],
        key="active_tab",
        required=True,
        label_visibility="collapsed",
        width="stretch",
    )

    active = st.session_state["active_tab"]
    if active == "search":
        render_search_tab()
    elif active == "saved":
        render_saved_tab()
    elif active == "history":
        render_history_tab()
    else:
        render_corpus_tab()


if __name__ == "__main__":
    main()
