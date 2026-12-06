"""Evaluate retrieve_evidence against saved queries.

Run from the project root:
    python src/evaluate_evidence.py                       # current threshold
    python src/evaluate_evidence.py --thresholds 3 4 5    # compare thresholds
    python src/evaluate_evidence.py --show                # print sentences to help labeling
"""
import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

import extractive_answer as ea  # noqa: E402

EVAL_FILE = SRC_DIR.parent / "data" / "evaluation" / "eval_queries.json"


def organ_arg(organ: str | None):
    organ = (organ or "auto").lower()
    if organ == "auto":
        return ea.AUTO
    if organ in ("all", "none"):
        return None
    return organ


def contains_any(text: str, snippets: list[str]) -> list[str]:
    low = text.lower()
    return [s for s in snippets if s.lower() in low]


def run_case(case: dict, engine, show: bool) -> dict:
    papers, evidence = ea.retrieve_evidence(
        query=case["query"],
        top_k_papers=5,
        candidate_k=30,
        search_engine=engine,
        organ_filter=organ_arg(case.get("organ")),
    )

    retrieved = set(papers["pmid"].astype(str)) if not papers.empty else set()
    sentences = [e["sentence"] for e in evidence]
    joined = " || ".join(sentences)

    relevant = set(map(str, case.get("relevant_pmids", [])))
    good = case.get("good_snippets", [])
    bad = case.get("bad_snippets", [])

    result = {
        "query": case["query"],
        "n_evidence": len(evidence),
        "recall": len(relevant & retrieved) / len(relevant) if relevant else None,
        "good_found": len(contains_any(joined, good)),
        "good_expected": len(good),
        "bad_found": len(contains_any(joined, bad)),
        "expect_empty": case.get("expect_empty", False),
        "empty_ok": (len(evidence) == 0) if case.get("expect_empty") else None,
    }

    if show:
        print(f"\n--- {case['query']}")
        for i, e in enumerate(evidence, 1):
            print(f"{i}. [{e['pmid']} | {e['sentence_score']:.2f}] {e['sentence']}")
        if not evidence:
            print("(no evidence)")
    return result


def summarize(results: list[dict], threshold: float) -> None:
    print(f"\n=== MIN_SENTENCE_SCORE = {threshold} ===")
    print(f"{'query':58} {'n':>3} {'recall':>7} {'good':>6} {'bad':>4}")
    for r in results:
        if r["expect_empty"]:
            status = "PASS" if r["empty_ok"] else "FAIL (returned evidence)"
            print(f"{r['query'][:57]:58} {r['n_evidence']:>3} {'-':>7} {'-':>6} {'-':>4}  off-topic: {status}")
            continue
        recall = f"{r['recall']:.2f}" if r["recall"] is not None else "-"
        good = f"{r['good_found']}/{r['good_expected']}"
        print(f"{r['query'][:57]:58} {r['n_evidence']:>3} {recall:>7} {good:>6} {r['bad_found']:>4}")

    scored = [r for r in results if not r["expect_empty"]]
    off = [r for r in results if r["expect_empty"]]
    ge = sum(r["good_expected"] for r in scored)
    gf = sum(r["good_found"] for r in scored)
    recalls = [r["recall"] for r in scored if r["recall"] is not None]

    print("-" * 80)
    print(f"Good-sentence recall : {gf}/{ge}" + (f" ({gf / ge:.0%})" if ge else ""))
    print(f"Bad sentences shown  : {sum(r['bad_found'] for r in scored)}  (want 0)")
    print(f"Avg paper recall     : {sum(recalls) / len(recalls):.2f}" if recalls else "Avg paper recall     : n/a")
    print(f"Avg evidence count   : {sum(r['n_evidence'] for r in scored) / max(len(scored), 1):.1f}")
    if off:
        print(f"Off-topic rejected   : {sum(bool(r['empty_ok']) for r in off)}/{len(off)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", type=float, nargs="*", help="MIN_SENTENCE_SCORE values to compare")
    parser.add_argument("--show", action="store_true", help="print selected sentences per query")
    parser.add_argument("--file", type=Path, default=EVAL_FILE)
    args = parser.parse_args()

    cases = json.loads(args.file.read_text(encoding="utf-8"))
    engine = ea.get_search_engine()

    thresholds = args.thresholds or [ea.MIN_SENTENCE_SCORE]
    original = ea.MIN_SENTENCE_SCORE
    try:
        for t in thresholds:
            ea.MIN_SENTENCE_SCORE = t  # retrieve_evidence reads this module global
            results = [run_case(c, engine, args.show) for c in cases]
            summarize(results, t)
    finally:
        ea.MIN_SENTENCE_SCORE = original


if __name__ == "__main__":
    main()