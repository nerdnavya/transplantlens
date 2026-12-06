from pathlib import Path

import pandas as pd
from sentence_transformers import CrossEncoder

from hybrid_search import PubMedHybridSearch

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 512

# Adjust if your labeled file lives elsewhere (your tree shows it next to papers.csv).
LABELS_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "papers_labeled.csv"


def _clean(value) -> str:
    """Convert None/NaN to empty string."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (list, tuple, set)):
        return "; ".join(str(v) for v in value)
    return str(value).strip()


def _build_candidate_text(row: dict) -> str:
    title = _clean(row.get("title"))
    mesh = _clean(row.get("mesh_terms"))
    abstract = _clean(row.get("abstract"))

    parts = [title]
    if mesh:
        parts.append(f"Keywords: {mesh}")
    if abstract:
        parts.append(abstract)
    return ". ".join(p for p in parts if p)


class PubMedRerankSearch:
    def __init__(self):
        self.hybrid_search = PubMedHybridSearch()

        print(f"Loading cross-encoder reranker: {MODEL_NAME}")
        self.reranker = CrossEncoder(MODEL_NAME, max_length=MAX_LENGTH)

        self.paper_labels = self._load_labels()

        print("Reranked hybrid search is ready.")

    @staticmethod
    def _load_labels() -> pd.DataFrame:
        columns = ["pmid", "organ", "evidence_type"]
        if not LABELS_PATH.exists():
            print(f"Warning: {LABELS_PATH} not found; organ labels unavailable.")
            return pd.DataFrame(columns=columns)

        labels = pd.read_csv(LABELS_PATH, dtype={"pmid": str})
        keep = [c for c in columns if c in labels.columns]
        labels = labels[keep].copy()
        labels["pmid"] = labels["pmid"].astype(str).str.strip()
        return labels.drop_duplicates(subset="pmid")

    def _attach_labels(self, results: pd.DataFrame) -> pd.DataFrame:
        """Add any missing label columns (organ, evidence_type) by PMID."""
        if self.paper_labels.empty:
            return results

        missing = [
            c for c in ("organ", "evidence_type")
            if c not in results.columns and c in self.paper_labels.columns
        ]
        if not missing:
            return results

        return results.merge(
            self.paper_labels[["pmid", *missing]],
            on="pmid",
            how="left",
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 30,
        organ_filter: str | None = None,
    ) -> pd.DataFrame:
        candidates = self.hybrid_search.search(
            query=query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            organ_filter=organ_filter,
        )

        if candidates.empty:
            return candidates

        results = candidates.copy()
        results["pmid"] = results["pmid"].astype(str)
        results = self._attach_labels(results)

        # Filter BEFORE reranking so the cross-encoder only scores papers we keep.
        if organ_filter and organ_filter.strip().lower() not in ("", "all"):
            if "organ" in results.columns:
                organ = organ_filter.strip().lower()
                mask = (
                    results["organ"].fillna("").astype(str).str.strip().str.lower().eq(organ)
                )
                results = results[mask].copy()
            else:
                print("Warning: no organ labels available; organ filter not applied.")

        if results.empty:
            return results

        records = results.to_dict("records")
        query_pairs = [(query, _build_candidate_text(r)) for r in records]

        results["rerank_score"] = self.reranker.predict(
            query_pairs,
            batch_size=32,
            show_progress_bar=False,
        )

        results = results.sort_values(
            by="rerank_score",
            ascending=False,
        ).head(top_k)

        return results.reset_index(drop=True)


def _fmt_float(value, digits: int) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def print_results(query: str, results: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print(f"RERANKED HYBRID QUERY: {query}")
    print("=" * 100)

    if results.empty:
        print("No papers found.")
        return

    for rank, row in results.iterrows():
        abstract = _clean(row.get("abstract"))
        snippet = abstract[:450]
        suffix = "..." if len(abstract) > 450 else ""

        print(f"\n{rank + 1}. {_clean(row.get('title'))}")
        print(f"   PMID: {_clean(row.get('pmid'))}")
        print(f"   Cross-encoder score: {_fmt_float(row.get('rerank_score'), 4)}")
        print(
            f"   RRF score: {_fmt_float(row.get('rrf_score'), 5)} | "
            f"Source: {_clean(row.get('retrieval_source'))}"
        )
        print(
            f"   BM25 rank: {_clean(row.get('bm25_rank'))} | "
            f"Semantic rank: {_clean(row.get('semantic_rank'))}"
        )
        print(
            f"   Journal: {_clean(row.get('journal'))} "
            f"({_clean(row.get('publication_year'))})"
        )
        print(f"   Study type: {_clean(row.get('publication_types'))}")
        print(f"   PubMed: {_clean(row.get('url'))}")
        print(f"   Abstract: {snippet}{suffix}")


if __name__ == "__main__":
    search_engine = PubMedRerankSearch()

    test_queries = [
        "biomarkers for kidney graft viability during normothermic perfusion",
        "lactate assessment during liver machine perfusion",
        "comparison of hypothermic and normothermic machine perfusion",
        "ischemia reperfusion injury in kidney transplantation",
        "best pizza toppings in Naples",  # nonsense control for calibrating MIN_RERANK_SCORE
    ]

    for query in test_queries:
        results = search_engine.search(
            query=query,
            top_k=5,
            candidate_k=30,
            organ_filter=None,
        )
        print_results(query, results)
