import json
from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import extractive_answer as ea  # noqa: E402


class TestExtractiveHelpers(unittest.TestCase):
    def test_infer_query_organ(self):
        self.assertEqual(ea.infer_query_organ("renal graft viability during NMP"), "kidney")
        self.assertEqual(ea.infer_query_organ("hepatic lactate clearance during perfusion"), "liver")
        self.assertIsNone(ea.infer_query_organ("compare kidney and liver machine perfusion"))
        self.assertIsNone(ea.infer_query_organ("biomarkers during normothermic perfusion"))

    def test_is_wrong_organ_text(self):
        self.assertTrue(ea.is_wrong_organ_text("Hepatic bile production predicts liver graft viability.", "kidney"))
        self.assertFalse(ea.is_wrong_organ_text("Renal resistance and urinary NGAL predict kidney graft function.", "kidney"))
        self.assertFalse(ea.is_wrong_organ_text("Adrenal glands secrete cortisol.", "kidney"))

    def test_strip_section_label(self):
        text, sec = ea.strip_section_label("RESULTS: Lactate clearance significantly improved graft survival.")
        self.assertEqual(sec, "results")
        self.assertEqual(text, "Lactate clearance significantly improved graft survival.")

        plain, sec_none = ea.strip_section_label("Lactate clearance significantly improved graft survival.")
        self.assertIsNone(sec_none)
        self.assertEqual(plain, "Lactate clearance significantly improved graft survival.")

    def test_generic_sentence_and_dedup(self):
        self.assertTrue(
            ea.is_generic_sentence(
                "Normothermic machine perfusion is increasingly used in recent years.",
                "biomarkers for kidney graft viability",
            )
        )
        s1 = "Urinary NGAL and LDH biomarkers predicted kidney graft viability during normothermic perfusion."
        s2 = "Urinary NGAL and LDH biomarkers predict kidney graft viability during normothermic machine perfusion."
        self.assertTrue(ea.sentence_is_too_similar(s2, [s1]))

    def test_processed_corpus_and_faiss_metadata_sync(self):
        labeled_path = PROJECT_ROOT / "data" / "processed" / "papers_labeled.csv"
        config_path = PROJECT_ROOT / "data" / "processed" / "faiss" / "index_config.json"
        index_path = PROJECT_ROOT / "data" / "processed" / "faiss" / "papers.index"

        self.assertTrue(labeled_path.exists(), "papers_labeled.csv is missing")
        self.assertTrue(config_path.exists(), "index_config.json is missing")
        self.assertTrue(index_path.exists(), "papers.index is missing")

        df = pd.read_csv(labeled_path, usecols=["pmid"])
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["num_documents"], len(df))


if __name__ == "__main__":
    unittest.main()
