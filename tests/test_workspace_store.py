from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import workspace_store as ws  # noqa: E402


class TestWorkspaceStore(unittest.TestCase):
    def test_normalize_paper_record_cleans_fields(self):
        row = {
            "pmid": "12345678",
            "title": "Kidney viability biomarkers",
            "publication_year": "2024.0",
            "organ": "kidney",
            "evidence_type": "clinical_or_human",
            "journal": float("nan"),
        }
        rec = ws.normalize_paper_record(row, extra_meta={"authors": "Doe J; Smith A", "doi": "10.1000/test"})
        self.assertEqual(rec["pmid"], "12345678")
        self.assertEqual(rec["publication_year"], "2024")
        self.assertEqual(rec["journal"], "")
        self.assertEqual(rec["authors"], "Doe J; Smith A")
        self.assertEqual(rec["doi"], "10.1000/test")
        self.assertEqual(rec["url"], "https://pubmed.ncbi.nlm.nih.gov/12345678/")

    def test_record_search_history_collapses_consecutive_duplicates(self):
        hist = []
        hist = ws.record_search_history(hist, "lactate clearance", "Auto-detect", "Liver", "All", (2015, 2026), 5, 4)
        hist = ws.record_search_history(hist, "lactate clearance", "Auto-detect", "Liver", "All", (2015, 2026), 5, 4)
        self.assertEqual(len(hist), 1)

        hist = ws.record_search_history(hist, "kidney biomarkers", "Kidney", "Kidney", "clinical_or_human", (2018, 2026), 3, 2)
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["query"], "kidney biomarkers")

    def test_format_bibtex_and_markdown_exports(self):
        papers = [
            {
                "pmid": "34805491",
                "title": "Dual Lactate Clearance in {DCD} Livers",
                "authors": "Jane Doe; John Smith",
                "journal": "Transplantation Direct",
                "publication_year": "2021",
                "doi": "10.1097/test",
                "url": "https://pubmed.ncbi.nlm.nih.gov/34805491/",
                "organ": "liver",
                "evidence_type": "clinical_or_human",
                "abstract": "Lactate clearance predicted liver viability.",
                "note": "Important threshold.",
            }
        ]
        bib = ws.format_bibtex(papers)
        self.assertIn("@article{doe2021_34805491,", bib)
        self.assertIn("author = {Jane Doe and John Smith}", bib)
        self.assertIn(r"Dual Lactate Clearance in \{DCD\} Livers", bib)

        saved_md = ws.format_saved_markdown(papers)
        self.assertIn("Important threshold.", saved_md)
        self.assertIn("34805491", saved_md)

        search_md = ws.format_search_markdown(
            query="lactate clearance",
            shown_organ="Liver",
            evidence=[{"sentence": "Lactate cleared within 6h.", "pmid": "34805491", "url": "https://pubmed.ncbi.nlm.nih.gov/34805491/", "sentence_score": 7.5}],
            papers=pd.DataFrame(papers),
        )
        self.assertIn("Lactate cleared within 6h.", search_md)
        self.assertIn("research and educational use only", search_md.lower())


if __name__ == "__main__":
    unittest.main()
