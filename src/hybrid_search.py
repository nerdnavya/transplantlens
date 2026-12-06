import pandas as pd

from bm25_search import PubMedBM25Search
from semantic_search import PubMedSemanticSearch

RRF_K = 60

COLUMNS_TO_SHOW = [
    "pmid",
    "title",
    "abstract",
    "journal",
    "publication_year",
    "organ",
    "evidence_type",
    "publication_types",
    "mesh_terms",
    "keywords",
    "url",
    "bm25_score",
    "semantic_score",
    "bm25_rank",
    "semantic_rank",
    "rrf_score",
    "retrieval_source",
]


def _filter_by_organ(df: pd.DataFrame, organ_filter: str | None) -> pd.DataFrame:
    """Keep only rows whose 'organ' label equals organ_filter (case-insensitive)."""
    if df.empty or not organ_filter:
        return df

    organ = organ_filter.strip().lower()
    if organ in ("", "all"):
        return df

    if "organ" not in df.columns:
        print(
            "Warning: no 'organ' column in results; organ filter not applied. "
            "Make sure the search classes load papers_labeled.csv."
        )
        return df

    mask = df["organ"].fillna("").astype(str).str.strip().str.lower().eq(organ)
    return df[mask].copy()


def _rank_and_rows(df: pd.DataFrame) -> tuple[dict[str, int], dict[str, dict]]:
    """Map pmid -> 1-based rank and pmid -> row dict (first occurrence wins)."""
    ranks: dict[str, int] = {}
    rows: dict[str, dict] = {}

    if df.empty or "pmid" not in df.columns:
        return ranks, rows

    for rank, row in enumerate(df.to_dict("records"), start=1):
        pmid = str(row["pmid"])
        if pmid in ranks:
            continue
        ranks[pmid] = rank
        rows[pmid] = row

    return ranks, rows


class PubMedHybridSearch:
    def __init__(self):
        self.bm25_search = PubMedBM25Search()
        self.semantic_search = PubMedSemanticSearch()

        print("Hybrid search is ready.")

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 30,
        organ_filter: str | None = None,
    ) -> pd.DataFrame:
        if not query or not query.strip():
            raise ValueError("Please enter a non-empty search query.")

        bm25_results = self.bm25_search.search(
            query=query,
            top_k=candidate_k,
            organ_filter=organ_filter,
        )
            
            
        

        semantic_results = self.semantic_search.search(
            query=query,
            top_k=candidate_k,
            organ_filter=organ_filter,
        )

        # Filter BM25 before fusion so both lists cover the same organ and
        # RRF ranks are consistent (semantic search is already filtered).
        bm25_results = _filter_by_organ(bm25_results, organ_filter)

        bm25_ranks, bm25_rows = _rank_and_rows(bm25_results)
        semantic_ranks, semantic_rows = _rank_and_rows(semantic_results)

        rrf_scores: dict[str, float] = {}
        for ranks in (bm25_ranks, semantic_ranks):
            for pmid, rank in ranks.items():
                rrf_scores[pmid] = rrf_scores.get(pmid, 0.0) + 1 / (RRF_K + rank)

        combined_rows = []

        for pmid, rrf_score in rrf_scores.items():
            # Semantic fields first, BM25 fields override; both score columns
            # survive because they have different names.
            row_dict = {**semantic_rows.get(pmid, {}), **bm25_rows.get(pmid, {})}

            in_bm25 = pmid in bm25_ranks
            in_semantic = pmid in semantic_ranks

            row_dict["rrf_score"] = rrf_score
            row_dict["bm25_rank"] = bm25_ranks.get(pmid)
            row_dict["semantic_rank"] = semantic_ranks.get(pmid)
            row_dict["retrieval_source"] = (
                "hybrid" if in_bm25 and in_semantic
                else "bm25_only" if in_bm25
                else "semantic_only"
            )

            combined_rows.append(row_dict)

        results = pd.DataFrame(combined_rows)

        if results.empty:
            return results

        # Safety net: guarantees the final list matches the requested organ.
        results = _filter_by_organ(results, organ_filter)

        if results.empty:
            return results

        results = results.sort_values(
            by="rrf_score",
            ascending=False,
        ).head(top_k)

        existing_columns = [c for c in COLUMNS_TO_SHOW if c in results.columns]

        return results[existing_columns].reset_index(drop=True)


def _clean(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def print_results(query: str, results: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print(f"HYBRID QUERY: {query}")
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
        print(
            f"   RRF score: {float(row['rrf_score']):.5f} | "
            f"Source: {_clean(row.get('retrieval_source'))}"
        )
        print(
            f"   BM25 rank: {_clean(row.get('bm25_rank')) or '-'} | "
            f"Semantic rank: {_clean(row.get('semantic_rank')) or '-'}"
        )
        print(
            f"   Journal: {_clean(row.get('journal'))} "
            f"({_clean(row.get('publication_year'))})"
        )
        print(
            f"   Organ: {_clean(row.get('organ')) or 'unknown'} | "
            f"Evidence tag: {_clean(row.get('evidence_type')) or 'unknown'}"
        )
        print(f"   Study type: {_clean(row.get('publication_types'))}")
        print(f"   PubMed: {_clean(row.get('url'))}")
        print(f"   Abstract: {snippet}{suffix}")


if __name__ == "__main__":
    search_engine = PubMedHybridSearch()

    test_queries = [
        "biomarkers for kidney graft viability during normothermic perfusion",
        "lactate assessment during liver machine perfusion",
        "comparison of hypothermic and normothermic machine perfusion",
        "ischemia reperfusion injury in kidney transplantation",
    ]

    for query in test_queries:
        results = search_engine.search(
            query=query,
            top_k=5,
            candidate_k=30,
            organ_filter=None,
        )
        print_results(query, results)