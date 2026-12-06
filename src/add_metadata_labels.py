from pathlib import Path
import pandas as pd

# This script lives in src/, but data/ is one level up, at the project root.
INPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "papers.csv"
OUTPUT_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "papers_labeled.csv"

# Columns that go into the combined text used for organ/evidence-type inference.
# Only columns that actually exist in papers.csv are used, so this won't crash
# if your ingestion pipeline hasn't populated e.g. "keywords" yet.
TEXT_COLUMNS_FOR_INFERENCE = ["title", "abstract", "mesh_terms", "keywords"]


def infer_organ(text: str) -> str:
    text = str(text).lower()

    kidney_terms = ["kidney", "kidneys", "renal", "nephro", "nephric"]
    liver_terms = ["liver", "livers", "hepatic", "hepatocellular", "hepatobiliary"]
    heart_terms = ["heart", "hearts", "cardiac", "myocardial"]
    pancreas_terms = ["pancreas", "pancreatic"]

    matches = {
        "kidney": sum(term in text for term in kidney_terms),
        "liver": sum(term in text for term in liver_terms),
        "heart": sum(term in text for term in heart_terms),
        "pancreas": sum(term in text for term in pancreas_terms),
    }

    highest_score = max(matches.values())

    if highest_score == 0:
        return "other"

    winners = [
        organ for organ, score in matches.items()
        if score == highest_score
    ]

    return winners[0] if len(winners) == 1 else "multi-organ"


def infer_evidence_type(text: str, publication_types: str) -> str:
    text = str(text).lower()
    publication_types = str(publication_types).lower()
    combined = f"{text} {publication_types}"

    if any(term in combined for term in [
        "systematic review",
        "meta-analysis",
    ]):
        return "systematic_review"

    if "review" in publication_types:
        return "review"

    clinical_type_terms = [
        "clinical trial",
        "randomized controlled trial",
        "multicenter study",
        "multicentre study",
        "comparative study",
        "observational study",
        "case reports",
        "case report",
    ]

    human_text_terms = [
        "human livers",
        "human kidneys",
        "human donor",
        "human donors",
        "human graft",
        "human grafts",
        "patients",
        "patient ",
        "recipients",
        "recipient ",
        "deceased donor",
        "living donor",
        "transplant recipients",
    ]

    if (
        any(term in publication_types for term in clinical_type_terms)
        or any(term in text for term in human_text_terms)
    ):
        return "clinical_or_human"

    animal_terms = [
        "porcine",
        "pig ",
        "pigs",
        "swine",
        "murine",
        "mouse",
        "mice",
        "rat ",
        "rats",
        "animal model",
        "animal study",
    ]

    if any(term in text for term in animal_terms):
        return "preclinical"

    return "other"


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Could not find dataset: {INPUT_FILE.resolve()}")

    df = pd.read_csv(INPUT_FILE).fillna("")

    # Build combined_text only from columns that are actually present, so a
    # missing optional column (e.g. "keywords") doesn't crash the whole run.
    available_cols = [c for c in TEXT_COLUMNS_FOR_INFERENCE if c in df.columns]
    missing_cols = [c for c in TEXT_COLUMNS_FOR_INFERENCE if c not in df.columns]
    if missing_cols:
        print(f"Note: column(s) not found in papers.csv, skipping: {missing_cols}")
    if not available_cols:
        raise ValueError(
            f"None of {TEXT_COLUMNS_FOR_INFERENCE} are present in {INPUT_FILE.name}; "
            "cannot infer organ/evidence type."
        )

    combined_text = df[available_cols[0]].astype(str)
    for col in available_cols[1:]:
        combined_text = combined_text + " " + df[col].astype(str)

    df["organ"] = combined_text.map(infer_organ)

    pub_types_col = df["publication_types"] if "publication_types" in df.columns else ""
    df["evidence_type"] = [
        infer_evidence_type(text, pub_type)
        for text, pub_type in zip(combined_text, pub_types_col if isinstance(pub_types_col, pd.Series) else [pub_types_col] * len(df))
    ]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved labeled dataset: {OUTPUT_FILE.resolve()}")
    print("\nOrgan distribution:")
    print(df["organ"].value_counts().to_string())

    print("\nEvidence type distribution:")
    print(df["evidence_type"].value_counts().to_string())


if __name__ == "__main__":
    main()