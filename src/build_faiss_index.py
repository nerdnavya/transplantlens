from pathlib import Path
import json

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Anchor paths to the project root (parent of src/), not the caller's cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "papers_labeled.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "faiss"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INDEX_FILE = OUTPUT_DIR / "papers.index"
METADATA_FILE = OUTPUT_DIR / "papers_metadata.csv"
CONFIG_FILE = OUTPUT_DIR / "index_config.json"

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 32


def make_embedding_text(row: pd.Series) -> str:
    parts = [
        f"Title: {row['title']}",
        f"Abstract: {row['abstract']}",
        f"MeSH terms: {row['mesh_terms']}",
        f"Keywords: {row['keywords']}",
        f"Organ: {row['organ']}",
        f"Evidence type: {row['evidence_type']}",
    ]

    return "\n".join(
        part for part in parts
        if part.split(": ", 1)[-1].strip()
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find: {INPUT_FILE.resolve()}"
        )

    df = pd.read_csv(INPUT_FILE).fillna("")

    required_columns = [
        "pmid",
        "title",
        "abstract",
        "mesh_terms",
        "keywords",
        "organ",
        "evidence_type",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"papers_labeled.csv is missing columns: {missing}"
        )

    df["embedding_text"] = df.apply(make_embedding_text, axis=1)

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Creating embeddings for {len(df)} papers...")
    embeddings = model.encode(
        df["embedding_text"].tolist(),
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))
    df.to_csv(METADATA_FILE, index=False, encoding="utf-8")

    config = {
        "model_name": MODEL_NAME,
        "embedding_dimension": int(dimension),
        "num_documents": int(len(df)),
        "similarity_metric": "inner_product_on_normalized_vectors",
        "source_file": str(INPUT_FILE),
    }

    CONFIG_FILE.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\nFAISS index created successfully.")
    print(f"Documents indexed: {len(df)}")
    print(f"Embedding dimension: {dimension}")
    print(f"Index saved to: {INDEX_FILE.resolve()}")
    print(f"Metadata saved to: {METADATA_FILE.resolve()}")
    print(f"Config saved to: {CONFIG_FILE.resolve()}")


if __name__ == "__main__":
    main()
