from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from extractive_answer import AUTO, get_search_engine, infer_query_organ, retrieve_evidence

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

st.set_page_config(page_title="TransplantLens", page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Loading retrieval and ranking models...")
def load_search_engine():
    return get_search_engine()


def set_query(text: str) -> None:
    st.session_state["query"] = text


def escape_md(text: str) -> str:
    """Stop '$' from being rendered as LaTeX in st.markdown."""
    return str(text).replace("$", r"\$")


def show_evidence(evidence: list[dict]) -> None:
    st.subheader("Extracted evidence")
    st.caption(
        "These statements are extracted directly from retrieved PubMed "
        "abstracts. They are not AI-generated medical conclusions."
    )

    if not evidence:
        st.warning(
            "Insufficient evidence in the retrieved PubMed corpus. "
            "Papers were found, but none contained sentences that matched "
            "the question closely enough. Try rephrasing or changing the organ filter."
        )
        return

    for index, item in enumerate(evidence, start=1):
        st.markdown(f"**{index}.** {escape_md(item['sentence'])}")
        st.caption(
            f"PMID: {item['pmid']} · "
            f"Source rank: {item['paper_rank']} · "
            f"Sentence score: {item['sentence_score']:.2f}"
        )
        if item.get("url"):
            st.link_button(f"Open PMID {item['pmid']} in PubMed", item["url"])
        st.divider()


def show_sources(papers: pd.DataFrame) -> None:
    st.subheader("Retrieved PubMed sources")

    for rank, row in enumerate(papers.to_dict("records"), start=1):
        with st.expander(f"{rank}. {row.get('title', '')} ({row.get('publication_year', '')})"):
            left, right = st.columns(2)

            with left:
                st.markdown(f"**PMID:** {row.get('pmid', '')}")
                st.markdown(f"**Journal:** {row.get('journal', '')}")
                st.markdown(f"**Organ:** {row.get('organ', 'Unknown')}")
                st.markdown(f"**Evidence tag:** {row.get('evidence_type', 'Unknown')}")

            with right:
                st.markdown(f"**Study type:** {row.get('publication_types', '')}")
                st.markdown(f"**Cross-encoder score:** {row['rerank_score']:.3f}")
                st.markdown(f"**Retrieval source:** {row.get('retrieval_source', 'Unknown')}")

            st.markdown("**Abstract**")
            st.write(row.get("abstract", ""))

            if row.get("url"):
                st.link_button("View paper in PubMed", row["url"])


def main():
    st.title("🔬 TransplantLens")
    st.markdown("### Hybrid evidence retrieval for kidney and liver machine-perfusion research")

    st.warning(
        "For research and educational use only. This tool does not provide "
        "medical advice, diagnoses, treatment guidance, or transplant "
        "suitability decisions."
    )

    with st.sidebar:
        st.header("Corpus scope")
        st.write("This prototype searches 1,493 PubMed abstracts focused on:")
        st.markdown(
            """
            - Kidney machine perfusion
            - Liver machine perfusion
            - Organ viability assessment
            - Biomarkers and graft outcomes
            - Ischemia-reperfusion injury
            """
        )

        st.divider()
        st.header("Search settings")

        organ_choice = st.selectbox("Organ filter", ["Auto-detect", "All", "Kidney", "Liver"], index=0)
        top_k_papers = st.slider("Final retrieved papers", 3, 10, 5)
        candidate_k = st.slider("Candidates before reranking", 10, 50, 30, step=5)

        st.divider()
        st.header("Try an example")
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example_{i}", on_click=set_query, args=(example,))

    if "query" not in st.session_state:
        st.session_state["query"] = DEFAULT_QUERY

    query = st.text_area(
        "Ask a research question",
        key="query",
        height=110,
        placeholder=(
            "Example: How is lactate clearance used to assess liver "
            "viability during normothermic machine perfusion?"
        ),
    )

    search_clicked = st.button("Search PubMed evidence", type="primary", use_container_width=True)

    if not search_clicked:
        return

    if not query.strip():
        st.error("Please enter a research question.")
        return

    if organ_choice == "Auto-detect":
        organ_filter = AUTO
        detected = infer_query_organ(query)
        shown_organ = detected.title() if detected else "All"
        if detected:
            st.info(f"Detected organ focus: **{detected.title()}**")
        else:
            st.info(
                "No single organ was detected in the question. "
                "Searching the full prototype corpus."
            )
    elif organ_choice == "All":
        organ_filter = None
        shown_organ = "All"
    else:
        organ_filter = organ_choice.lower()
        shown_organ = organ_choice

    with st.spinner("Retrieving, ranking, and extracting PubMed evidence..."):
        papers, evidence = retrieve_evidence(
            query=query,
            top_k_papers=top_k_papers,
            candidate_k=candidate_k,
            search_engine=load_search_engine(),
            organ_filter=organ_filter,
        )

        if papers.empty:
            mentioned = infer_query_organ(query)
            if mentioned in ("heart", "pancreas"):
                st.warning(
                    f"This prototype covers **kidney and liver** machine perfusion only, "
                    f"so it has no papers on the {mentioned}."
            )
            else:
                st.warning(
                    "This prototype covers **kidney and liver machine perfusion, "
                    "organ viability, biomarkers and ischemia-reperfusion injury**. "
                    "Your question doesn't seem to match that scope. "
                    "Try rephrasing, or choose the **All** organ filter."
            )
            return

    col1, col2, col3 = st.columns(3)
    col1.metric("Retrieved papers", len(papers))
    col2.metric("Extracted evidence", len(evidence))
    col3.metric("Organ filter", shown_organ)

    st.divider()
    show_evidence(evidence)

    st.divider()
    show_sources(papers)

    st.divider()
    st.caption(
        "Pipeline: PubMed XML ingestion → BM25 lexical retrieval → "
        "Sentence Transformer embeddings → FAISS semantic search → "
        "Reciprocal Rank Fusion → cross-encoder reranking → "
        "extractive evidence selection."
    )


if __name__ == "__main__":
    main()