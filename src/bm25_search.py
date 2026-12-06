from pathlib import Path
import re

import pandas as pd
from rank_bm25 import BM25Okapi

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
LABELED_FILE = PROCESSED_DIR / "papers_labeled.csv"
RAW_FILE = PROCESSED_DIR / "papers.csv"

DISPLAY_COLUMNS = [
    "pmid",
    "title",
    "abstract",
    "journal",
    "publication_year",
    "publication_types",
    "mesh_terms",
    "organ",
    "evidence_type",
    "url",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z0-9-]+\b", str(text).lower())


class PubMedBM25Search:
    def __init__(self, data_file: Path | None = None):
        if data_file is None:
            data_file = LABELED_FILE if LABELED_FILE.exists() else RAW_FILE
            if data_file == RAW_FILE:
                print(f"Warning: {LABELED_FILE.name} not found; using {RAW_FILE.name} (no organ labels).")

        if not data_file.exists():
            raise FileNotFoundError(f"Could not find dataset: {data_file.resolve()}")

        self.df = pd.read_csv(data_file, dtype={"pmid": str})

        text_cols = [c for c in DISPLAY_COLUMNS if c in self.df.columns and c != "publication_year"]
        self.df[text_cols] = self.df[text_cols].fillna("")

        if "publication_year" in self.df.columns:
            self.df["publication_year"] = pd.to_numeric(
                self.df["publication_year"], errors="coerce"
            ).astype("Int64")

        if "organ" in self.df.columns:
            self.df["organ"] = self.df["organ"].astype(str).str.strip().str.lower()

        if "search_text" not in self.df.columns:
            self.df["search_text"] = (
                self.df.get("title", "").astype(str) + " "
                + self.df.get("abstract", "").astype(str) + " "
                + self.df.get("mesh_terms", "").astype(str)
            )
        self.df["search_text"] = self.df["search_text"].fillna("")

        self.tokenized_corpus = [tokenize(t) for t in self.df["search_text"]]

        if len(self.df) == 0 or not any(self.tokenized_corpus):
            raise ValueError(
                f"Cannot build a BM25 index from an empty corpus - {data_file.name} "
                "has no rows with usable 'search_text'."
            )

        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.output_columns = [c for c in DISPLAY_COLUMNS if c in self.df.columns]

        print(f"BM25 index created for {len(self.df)} PubMed papers ({data_file.name}).")

    def search(
        self,
        query: str,
        top_k: int = 5,
        organ_filter: str | None = None,
    ) -> pd.DataFrame:
        query_tokens = tokenize(query)
        if not query_tokens:
            raise ValueError("Please enter a non-empty search query.")

        scores = pd.Series(self.bm25.get_scores(query_tokens), index=self.df.index)

        # Filter by organ BEFORE ranking so top_k is drawn from the right organ.
        if organ_filter and organ_filter.strip().lower() not in ("", "all"):
            if "organ" in self.df.columns:
                mask = self.df["organ"].eq(organ_filter.strip().lower())
                scores = scores[mask]
            else:
                print("Warning: no 'organ' column; BM25 organ filter not applied.")

        # Drop papers with no lexical match so they never enter rank fusion.
        scores = scores[scores > 0].sort_values(ascending=False).head(top_k)

        results = self.df.loc[scores.index, self.output_columns].copy()
        results["bm25_score"] = scores.values
        return results.reset_index(drop=True)


def print_results(query: str, results: pd.DataFrame) -> None:
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print("=" * 100)

    if results.empty:
        print("No relevant matches found for this query.")
        return

    for rank, row in results.iterrows():
        print(f"\n{rank + 1}. {row['title']}")
        print(f"   PMID: {row['pmid']} | BM25 score: {row['bm25_score']:.2f}")
        print(f"   Journal: {row['journal']} ({row['publication_year']})")
        print(f"   Organ: {row.get('organ', 'unknown')} | Evidence tag: {row.get('evidence_type', 'unknown')}")
        print(f"   Study type: {row['publication_types']}")
        print(f"   PubMed: {row['url']}")

        abstract = str(row["abstract"])
        suffix = "..." if len(abstract) > 450 else ""
        print(f"   Abstract: {abstract[:450]}{suffix}")


if __name__ == "__main__":
    search_engine = PubMedBM25Search()

    test_queries = [
        ("biomarkers for kidney graft viability during normothermic perfusion", "kidney"),
        ("lactate assessment during liver machine perfusion", "liver"),
        ("comparison of hypothermic and normothermic machine perfusion", None),
        ("ischemia reperfusion injury in kidney transplantation", "kidney"),
    ]

    for query, organ in test_queries:
        print_results(query, search_engine.search(query, top_k=5, organ_filter=organ))