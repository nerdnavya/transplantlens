from pathlib import Path
import json

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Anchor paths to the project root (parent of src/), not the caller's cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "faiss"

INDEX_FILE = INDEX_DIR / "papers.index"
METADATA_FILE = INDEX_DIR / "papers_metadata.csv"
CONFIG_FILE = INDEX_DIR / "index_config.json"

DISPLAY_COLUMNS = [
    "pmid",
    "title",
    "abstract",
    "journal",
    "publication_year",
    "organ",
    "evidence_type",
    "publication_types",
    "url",
    "semantic_score",
]


class PubMedSemanticSearch:
    def __init__(self):
        required_files = [INDEX_FILE, METADATA_FILE, CONFIG_FILE]

        missing_files = [
            file for file in required_files
            if not file.exists()
        ]

        if missing_files:
            missing_text = "\n".join(
                f"- {file.resolve()}"
                for file in missing_files
            )
            raise FileNotFoundError(
                f"Missing semantic-search files:\n{missing_text}"
            )

        config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))

        self.model_name = config["model_name"]
        self.model = SentenceTransformer(self.model_name)

        self.index = faiss.read_index(str(INDEX_FILE))
        self.df = pd.read_csv(METADATA_FILE).fillna("")

        if self.index.ntotal != len(self.df):
            raise ValueError(
                "FAISS index and metadata row count do not match. "
                f"Index has {self.index.ntotal} vectors, but metadata has "
                f"{len(self.df)} rows."
            )

        print(
            f"Semantic index loaded: {self.index.ntotal} papers | "
            f"Model: {self.model_name}"
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        organ_filter: str | None = None,
    ) -> pd.DataFrame:
        query = query.strip()

        if not query:
            raise ValueError("Please enter a non-empty search query.")

        if self.index.ntotal == 0:
            return pd.DataFrame(columns=DISPLAY_COLUMNS)

        search_k = min(max(top_k * 10, 50), self.index.ntotal)

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_embedding = np.asarray(query_embedding, dtype="float32")

        scores, indices = self.index.search(query_embedding, search_k)

        candidate_indices = indices[0]
        candidate_scores = scores[0]

        valid_mask = candidate_indices >= 0
        candidate_indices = candidate_indices[valid_mask]
        candidate_scores = candidate_scores[valid_mask]

        results = self.df.iloc[candidate_indices].copy()
        results["semantic_score"] = candidate_scores

        if organ_filter and organ_filter.lower() != "all":
            organ_filter = organ_filter.lower()

            results = results[
                results["organ"].str.lower().eq(organ_filter)
            ]

        results = results.sort_values(
            by="semantic_score",
            ascending=False,
        ).head(top_k)

        return results[DISPLAY_COLUMNS].reset_index(drop=True)


def print_results(query: str, results: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print(f"SEMANTIC QUERY: {query}")
    print("=" * 100)

    if results.empty:
        print("No matching papers found for this filter.")
        return

    for rank, row in results.iterrows():
        abstract = str(row["abstract"])
        snippet = abstract[:450]
        suffix = "..." if len(abstract) > 450 else ""

        print(f"\n{rank + 1}. {row['title']}")
        print(
            f"   PMID: {row['pmid']} | "
            f"Semantic score: {row['semantic_score']:.4f}"
        )
        print(
            f"   Journal: {row['journal']} "
            f"({row['publication_year']})"
        )
        print(
            f"   Organ: {row['organ']} | "
            f"Evidence: {row['evidence_type']}"
        )
        print(f"   Study type: {row['publication_types']}")
        print(f"   PubMed: {row['url']}")
        print(f"   Abstract: {snippet}{suffix}")


if __name__ == "__main__":
    search_engine = PubMedSemanticSearch()

    test_queries = [
        "biomarkers for kidney graft viability during normothermic perfusion",
        "lactate assessment during liver machine perfusion",
        "comparison of hypothermic and normothermic machine perfusion",
        "ischemia reperfusion injury in kidney transplantation",
    ]

    for query in test_queries:
        results = search_engine.search(query, top_k=5)
        print_results(query, results)
