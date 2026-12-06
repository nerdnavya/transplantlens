import re
from functools import lru_cache

import pandas as pd

from rerank_search import PubMedRerankSearch

MIN_RERANK_SCORE = 2.0
MAX_EVIDENCE_SENTENCES = 5
MAX_SENTENCES_PER_PAPER = 1
MIN_SENTENCE_SCORE = 4.0
AUTO = "auto"  # organ_filter value meaning "detect the organ from the query"

# Word-boundary patterns (so "adrenal" != "renal").
ORGAN_PATTERNS = {
    "kidney": re.compile(r"\b(?:kidneys?|renal|nephro\w*|nephric)\b"),
    "liver": re.compile(r"\b(?:livers?|hepatic|hepato\w*)\b"),
    "heart": re.compile(r"\b(?:hearts?|cardiac|myocardial)\b"),
    "pancreas": re.compile(r"\b(?:pancreas|pancreatic)\b"),
}

GENERIC_SENTENCE_PATTERNS = [
    r"\bis frequently (?:used|utilized|employed)\b",
    r"\bis nowadays frequently (?:used|utilized|employed)\b",
    r"\bis widely (?:used|utilized|employed)\b",
    r"\bis commonly (?:used|utilized|employed)\b",
    r"\bis increasingly used\b",
    r"\bare increasingly used\b",
    r"\bis considered an important\b",
    r"\bhas (?:become|emerged) (?:an? |increasingly )?(?:important|popular|promising)\b",
    r"\bplays an? important role\b",
    r"\bin recent years\b",
    r"\bthere is (?:growing|increasing) interest\b",
    r"\bremains a (?:major |significant )?challenge\b",
    r"\bhave gained (?:increasing )?attention\b",
    r"\binevitable\b",
    r"\bnecessary to have a chance\b",
    r"\bthere is a need to\b",
    r"\bremains? to be (?:established|determined|elucidated)\b",
    r"\b(?:is|are|remains?) (?:poorly|not well|incompletely) (?:defined|understood)\b",
    r"\bstill incompletely understood\b",
    r"^(?:we|this (?:study|article|review|paper)|here,? we)\s+"
    r"(?:aimed|aim|sought|investigat\w*|evaluat\w*|examin\w*|assess\w*|describe\w*)\b",
    r"\bthere is a lack of\b",
    r"^according to (?:these|this|the above)\b",
    r"\bhas focused on\b",
    r"\b(?:were|was) (?:assessed|recorded|collected)\.?$",
]

INFORMATIVE_TERMS = {
    "associated", "association", "assessed", "assessment", "biomarker",
    "biomarkers", "clearance", "clinical", "compared", "comparison",
    "criteria", "decrease", "decreased", "evaluate", "evaluated",
    "function", "graft", "improved", "increase", "increased", "marker",
    "measured", "outcome", "outcomes", "predict", "predicted",
    "predictive", "predicting", "recovery", "reduced", "risk",
    "survival", "threshold", "viability",
}

GENERIC_OPENERS = {"background", "introduction", "purpose", "objective", "review"}

IMPORTANT_QUERY_TERMS = {
    "kidney", "renal", "liver", "hepatic", "lactate", "biomarker",
    "biomarkers", "viability", "ischemia", "reperfusion", "hypothermic",
    "normothermic", "machine", "perfusion", "transplantation", "graft",
}

# Domain filler terms that alone do not make a sentence useful evidence.
GENERIC_QUERY_TERMS = {
    "machine", "perfusion", "normothermic", "hypothermic",
    "transplantation", "transplant", "organ", "organs", "nmp", "hmp",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
    "during", "may", "can", "has", "have", "was", "were", "will", "would",
    "after", "before", "between", "into", "using", "use", "than", "their",
}

SYNONYMS = {
    "renal": "kidney", "kidneys": "kidney", "nephric": "kidney",
    "hepatic": "liver", "livers": "liver",
    "cardiac": "heart", "hearts": "heart",
}

# Longer alternatives first so "purpose of review" wins over "purpose".
SECTION_RE = re.compile(
    r"^\s*(purpose of review|recent findings|background|introduction|"
    r"objectives?|aims?|purpose|methods?|design|setting|patients|"
    r"results?|findings|conclusions?|interpretation|summary)\s*:\s*",
    re.IGNORECASE,
    
)

SECTION_ADJUST = {
    "result": 0.75, "results": 0.75, "findings": 0.75,
    "recent findings": 0.5, "interpretation": 0.5,
    "conclusion": 0.75, "conclusions": 0.75,
    "background": -1.0, "introduction": -1.0, "purpose of review": -1.0,
    "objective": -1.0, "objectives": -1.0,
    "aim": -1.0, "aims": -1.0, "purpose": -1.0,
    "method": -0.5, "methods": -0.5,
    "design": -0.75, "setting": -0.75, "patients": -0.75,
}

# Wording that usually signals an actual finding rather than context.
FINDING_RE = re.compile(
    r"(?:\bp\s*[<=>]\s*0?\.\d+"
    r"|\b\d+(?:\.\d+)?\s*%"
    r"|\b(?:auc|odds ratio|hazard ratio|significantly|associated with|"
    r"predict(?:ed|s|ive|ing|ion)?|higher|lower|improved|reduced|"
    r"increased|decreased)\b)",
    re.IGNORECASE,
)

LOW_EVIDENCE_TYPES = ("case reports", "editorial", "comment", "letter")


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z0-9-]+\b", str(text).lower())


def canon(token: str) -> str:
    """Map synonyms (renal -> kidney) and strip simple plurals."""
    token = SYNONYMS.get(token, token)
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def content_terms(text: str) -> set[str]:
    """Canonical tokens with stopwords and very short tokens removed."""
    return {canon(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 2}


# Canonicalize the term sets once so they match content_terms() output.
INFORMATIVE_TERMS = {canon(t) for t in INFORMATIVE_TERMS}
IMPORTANT_QUERY_TERMS = {canon(t) for t in IMPORTANT_QUERY_TERMS}
GENERIC_QUERY_TERMS = {canon(t) for t in GENERIC_QUERY_TERMS}


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) >= 40]


def _safe_str(value) -> str:
    """Convert None/NaN/NA to empty string."""
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value)


def strip_section_label(sentence: str) -> tuple[str, str | None]:
    m = SECTION_RE.match(sentence)
    if not m:
        return sentence, None
    return sentence[m.end():].strip(), m.group(1).lower()


def publication_type_adjustment(publication_types) -> float:
    text = _safe_str(publication_types).lower()
    return -1.0 if any(t in text for t in LOW_EVIDENCE_TYPES) else 0.0


# --------------------------------------------------------------------------
# Organ logic
# --------------------------------------------------------------------------
def infer_query_organ(query: str) -> str | None:
    """Return the organ if exactly one is mentioned, else None."""
    text = str(query).lower()
    matched = [o for o, pat in ORGAN_PATTERNS.items() if pat.search(text)]
    return matched[0] if len(matched) == 1 else None


def mentions_organ(text: str, organ: str) -> bool:
    return bool(ORGAN_PATTERNS[organ].search(str(text).lower()))


def is_wrong_organ_text(text: str, query_organ: str | None) -> bool:
    """True if text clearly discusses a different organ without the query organ."""
    if not query_organ or query_organ not in ORGAN_PATTERNS:
        return False
    if mentions_organ(text, query_organ):
        return False
    return any(mentions_organ(text, o) for o in ORGAN_PATTERNS if o != query_organ)


# --------------------------------------------------------------------------
# Sentence scoring / filtering
# --------------------------------------------------------------------------
def is_generic_sentence(sentence: str, query: str) -> bool:
    lowered = sentence.lower()

    if any(re.search(p, lowered) for p in GENERIC_SENTENCE_PATTERNS):
        return True

    sentence_terms = content_terms(sentence)
    specific_query_terms = content_terms(query) - GENERIC_QUERY_TERMS

    # Reject short sentences that contain none of the query-specific terms.
    if specific_query_terms and not specific_query_terms & sentence_terms:
        if len(sentence_terms) < 12:
            return True

    return False


def sentence_relevance_score(query: str, sentence: str, title: str) -> float:
    query_terms = content_terms(query)
    sentence_terms = content_terms(sentence)
    title_terms = content_terms(title)

    if not query_terms & sentence_terms:
        return 0.0

    specific_query = query_terms - GENERIC_QUERY_TERMS
    specific_hits = specific_query & sentence_terms

    # Need at least two query-specific terms (or all, if the query has fewer).
    if specific_query and len(specific_hits) < min(2, len(specific_query)):
        return 0.0

    score = float(len(query_terms & sentence_terms))
    score += 0.25 * len(query_terms & title_terms)
    score += 0.6 * len(query_terms & IMPORTANT_QUERY_TERMS & sentence_terms)
    score += 0.5 * len(specific_hits)
    score += 0.35 * min(len(sentence_terms & INFORMATIVE_TERMS), 3)

    tokens = tokenize(sentence)
    if tokens and tokens[0] in GENERIC_OPENERS:
        score -= 0.75
    if len(sentence_terms) < 5:
        score -= 0.5
    if len(tokens) > 45:
        score -= 0.75

    return score


def normalize_for_duplicate_check(text: str) -> set[str]:
    return content_terms(text)


def sentence_is_too_similar(
    sentence: str,
    selected_sentences: list[str],
    threshold: float = 0.50,
) -> bool:
    current = normalize_for_duplicate_check(sentence)
    if not current:
        return True

    for other in selected_sentences:
        other_tokens = normalize_for_duplicate_check(other)
        if not other_tokens:
            continue
        union = len(current | other_tokens)
        if union and len(current & other_tokens) / union >= threshold:
            return True

    return False


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_search_engine() -> "PubMedRerankSearch":
    return PubMedRerankSearch()


def retrieve_evidence(
    query: str,
    top_k_papers: int = 5,
    candidate_k: int = 30,
    max_evidence_sentences: int | None = None,
    search_engine: "PubMedRerankSearch | None" = None,
    organ_filter: str | None = AUTO,  # AUTO = detect from query, None = all organs
) -> tuple[pd.DataFrame, list[dict]]:
    if max_evidence_sentences is None:
        max_evidence_sentences = MAX_EVIDENCE_SENTENCES

    query = (query or "").strip()
    if not query:
        return pd.DataFrame(), []

    if search_engine is None:
        search_engine = get_search_engine()

    auto_detect = organ_filter == AUTO
    effective_organ = infer_query_organ(query) if auto_detect else organ_filter

    papers = search_engine.search(
        query=query,
        top_k=top_k_papers,
        candidate_k=candidate_k,
        organ_filter=effective_organ,
    )

    # Fall back to unfiltered only when the organ was guessed, not chosen by the user.
    if papers.empty and effective_organ and auto_detect:
        effective_organ = None
        papers = search_engine.search(
            query=query,
            top_k=top_k_papers,
            candidate_k=candidate_k,
            organ_filter=None,
        )

    if papers.empty or "rerank_score" not in papers.columns:
        return papers, []

    max_score = papers["rerank_score"].max()
    if pd.isna(max_score) or max_score < MIN_RERANK_SCORE:
        return pd.DataFrame(), []

    evidence_candidates = []

    for paper_rank, row in enumerate(papers.to_dict("records"), start=1):
        abstract = _safe_str(row.get("abstract"))
        if not abstract:
            continue

        title = _safe_str(row.get("title"))
        rerank_score = row.get("rerank_score")
        rerank_score = 0.0 if pd.isna(rerank_score) else float(rerank_score)
        pub_adjust = publication_type_adjustment(row.get("publication_types"))

        scored_sentences = []
        for raw_sentence in split_sentences(abstract):
            sentence, section = strip_section_label(raw_sentence)
            if len(sentence) < 40:
                continue
            if is_wrong_organ_text(sentence, effective_organ):
                continue
            if is_generic_sentence(sentence, query):
                continue

            score = sentence_relevance_score(query, sentence, title)
            if score == 0.0:
                continue

            score += SECTION_ADJUST.get(section, 0.0)
            score += pub_adjust
            if FINDING_RE.search(sentence):
                score += 0.75
            if re.match(
                r"^(both|these|this|such|they|it|furthermore|moreover|however)\b",
                sentence,
                re.IGNORECASE,
):
                score -= 1.0
            if score < MIN_SENTENCE_SCORE:
                continue

            scored_sentences.append(
                {
                    "sentence": sentence,  # section label stripped
                    "section": section,
                    "sentence_score": score,
                    "paper_rank": paper_rank,
                    "pmid": _safe_str(row.get("pmid")),
                    "title": title,
                    "journal": _safe_str(row.get("journal")),
                    "publication_year": row.get("publication_year"),
                    "publication_types": row.get("publication_types"),
                    "url": _safe_str(row.get("url")),
                    "rerank_score": rerank_score,
                }
            )

        scored_sentences.sort(key=lambda item: item["sentence_score"], reverse=True)
        evidence_candidates.extend(scored_sentences[:MAX_SENTENCES_PER_PAPER])

    # Sentence relevance first; paper quality and rank only break near-ties.
    evidence_candidates.sort(
        key=lambda item: (
            round(item["sentence_score"], 3),
            item["rerank_score"],
            -item["paper_rank"],
        ),
        reverse=True,
    )

    selected: list[dict] = []
    selected_texts: list[str] = []

    for item in evidence_candidates:
        if len(selected) >= max_evidence_sentences:
            break
        if sentence_is_too_similar(item["sentence"], selected_texts):
            continue
        selected.append(item)
        selected_texts.append(item["sentence"])

    return papers, selected


# --------------------------------------------------------------------------
# Output (console)
# --------------------------------------------------------------------------
def print_evidence_answer(
    query: str,
    papers: pd.DataFrame,
    evidence: list[dict],
) -> None:
    print("\n" + "=" * 100)
    print("TRANSPLANTLENS — EXTRACTIVE EVIDENCE ANSWER")
    print("=" * 100)
    print(f"\nQuestion: {query}")

    if papers.empty:
        print("\nInsufficient evidence in the retrieved PubMed corpus.")
        print("No papers were retrieved for this question.")
        return

    if not evidence:
        print("\nInsufficient evidence in the retrieved PubMed corpus.")
        print(
            "Relevant papers may not contain sufficiently matching "
            "abstract sentences for this question."
        )
        return

    print("\nEvidence summary:")
    for number, item in enumerate(evidence, start=1):
        print(f"\n{number}. {item['sentence']}")
        print(
            f"   [PMID: {item['pmid']} | "
            f"Paper rank: {item['paper_rank']} | "
            f"Sentence score: {item['sentence_score']:.2f}]"
        )

    print("\n" + "-" * 100)
    print("Retrieved evidence sources:")

    for rank, (_, row) in enumerate(papers.iterrows(), start=1):
        print(f"\n{rank}. {row['title']}")
        print(f"   {row['journal']} ({row['publication_year']}) | PMID: {row['pmid']}")
        print(f"   Study type: {row['publication_types']}")
        print(f"   Cross-encoder relevance score: {row['rerank_score']:.4f}")
        print(f"   PubMed: {row['url']}")

    print("\nDisclaimer:")
    print(
        "For research and educational use only. This is an extractive "
        "summary of retrieved PubMed abstracts, not medical advice or "
        "clinical decision support."
    )


def main():
    # Load once — avoids reloading BM25/FAISS/cross-encoder per query.
    search_engine = get_search_engine()

    test_queries = [
        "lactate assessment during liver machine perfusion",
        "ischemia reperfusion injury in kidney transplantation",
        "biomarkers for kidney graft viability during normothermic perfusion",
        "best pizza toppings in Naples",  # control: should print "Insufficient evidence"
    ]

    for query in test_queries:
        papers, evidence = retrieve_evidence(
            query=query,
            top_k_papers=5,
            candidate_k=30,
            search_engine=search_engine,
        )
        print_evidence_answer(query=query, papers=papers, evidence=evidence)


if __name__ == "__main__":
    main()