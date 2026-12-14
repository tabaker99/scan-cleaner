"""Regression tests for the single-page cleanup stage."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import fitz


class EdgeArtifactTests(unittest.TestCase):
    def test_both_filters_on_sparse_page(self):
        """A page that skips vertical cleanup can still use slanted cleanup."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'sparse.pdf'
            output = Path(directory) / 'cleaned.pdf'
            with fitz.open() as document:
                page = document.new_page(width=396, height=612)
                page.insert_text((72, 72), 'Chapter 1')
                document.save(source)

            completed = subprocess.run(
                [
                    sys.executable, '-m', 'scan_cleaner.clean_scanned_pdf',
                    str(source), str(output), '--dpi', '72',
                    '--output-dpi', '72', '--remove-vertical-artifacts',
                    '--remove-slanted-edge-artifacts',
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('sparse-full-page', completed.stderr)
            with fitz.open(output) as document:
                self.assertEqual(len(document), 1)
                self.assertEqual(document[0].rect, fitz.Rect(0, 0, 396, 612))
