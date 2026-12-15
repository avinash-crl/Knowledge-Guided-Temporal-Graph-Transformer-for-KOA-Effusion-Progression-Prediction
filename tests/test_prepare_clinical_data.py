from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prepare_clinical_data import (
    build_cport_sas_program,
    discover_xpt_files,
    is_cport_archive,
)


class ClinicalPreparationTests(unittest.TestCase):
    def test_cport_header_is_detected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "AllClinical00.xpt"
            path.write_bytes(b"**COMPRESSED**".ljust(80, b" "))
            self.assertTrue(is_cport_archive(path))

    def test_discovery_is_case_insensitive_and_sorted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.XPT").write_bytes(b"x")
            (root / "A.xpt").write_bytes(b"x")
            self.assertEqual([p.name for p in discover_xpt_files(root)], ["A.xpt", "b.XPT"])

    def test_generated_program_uses_cimport_and_export(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "AllClinical00.xpt"
            source.write_bytes(b"**COMPRESSED**")
            program = build_cport_sas_program([source], root / "csv")
            self.assertIn("proc cimport", program.lower())
            self.assertIn("proc export", program.lower())
            self.assertIn("AllClinical00.xpt", program)


if __name__ == "__main__":
    unittest.main()
