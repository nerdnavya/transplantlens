import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import storage  # noqa: E402


class TestFeedbackStorage(unittest.TestCase):
    def test_get_database_url_normalizes_postgres_scheme(self):
        self.assertEqual(
            storage.get_database_url("postgres://user:pass@host/db"),
            "postgresql://user:pass@host/db",
        )
        with patch.object(storage, "ENV_FILES", ()), patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(storage.get_database_url(None))

    def test_sqlite_feedback_upsert_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_feedback.db"
            with patch.object(storage, "ENV_FILES", ()), patch.dict(os.environ, {}, clear=True):
                storage.init_feedback_db(sqlite_path=db_file)

                # Two different visitors rating the same sentence don't overwrite each other.
                storage.save_feedback("sess-1", "lactate", "Liver", "34805491", "Lactate cleared.", 1, sqlite_path=db_file)
                storage.save_feedback("sess-2", "lactate", "Liver", "34805491", "Lactate cleared.", -1, sqlite_path=db_file)

                self.assertEqual(storage.get_session_feedback("sess-1", "lactate", sqlite_path=db_file), {("34805491", "Lactate cleared."): 1})
                self.assertEqual(storage.get_feedback_summary(sqlite_path=db_file), {"helpful": 1, "not_helpful": 1})

                # Same visitor changing their vote updates rather than duplicating.
                storage.save_feedback("sess-1", "lactate", "Liver", "34805491", "Lactate cleared.", -1, sqlite_path=db_file)
                self.assertEqual(storage.get_feedback_summary(sqlite_path=db_file), {"helpful": 0, "not_helpful": 2})


if __name__ == "__main__":
    unittest.main()
