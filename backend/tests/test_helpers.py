import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from helpers import clamp_report_count, file_extension, mask_key, safe_filename  # noqa: E402


class HelperTests(unittest.TestCase):
    def test_report_count_is_capped(self):
        self.assertEqual(clamp_report_count("50"), 5)  # was 50 before the fix
        self.assertEqual(clamp_report_count(3), 3)

    def test_report_count_rejects_bad_input(self):
        for bad in (None, "abc", 0, -2):
            with self.assertRaises(ValueError):
                clamp_report_count(bad)

    def test_safe_filename(self):
        self.assertEqual(safe_filename("../../etc/passwd"), "passwd")
        self.assertEqual(safe_filename("C:\\\\Users\\\\me\\\\report 2023.pdf"), "report 2023.pdf")
        self.assertEqual(safe_filename(""), "upload")

    def test_extension(self):
        self.assertEqual(file_extension("A.PDF"), "pdf")
        self.assertEqual(file_extension("noext"), "")

    def test_mask_key_never_shows_key(self):
        self.assertEqual(mask_key("sk-1234567890"), "<13 chars>")
        self.assertEqual(mask_key(None), "<none>")


class ConfigTests(unittest.TestCase):
    def test_reads_env(self):
        os.environ["PINECONE_INDEX"] = "test-index"
        import importlib

        import config

        importlib.reload(config)
        self.assertEqual(config.PINECONE_INDEX, "test-index")
        config.OPENAI_API_KEY = ""
        self.assertEqual(config.missing_keys("OPENAI_API_KEY"), ["OPENAI_API_KEY"])


if __name__ == "__main__":
    unittest.main()
