"""Tests for document upload validation."""

import unittest

from app import MAX_UPLOAD_BYTES, validate_upload


class UploadValidationTests(unittest.TestCase):
    def test_accepts_pdf_and_text_files_within_size_limit(self) -> None:
        self.assertIsNone(validate_upload("resume.PDF", 1024))
        self.assertIsNone(validate_upload("notes.txt", MAX_UPLOAD_BYTES))

    def test_rejects_unsupported_extensions_empty_files_and_oversize_files(
        self,
    ) -> None:
        self.assertIsNotNone(validate_upload("resume.docx", 1024))
        self.assertIsNotNone(validate_upload("empty.txt", 0))
        self.assertIsNotNone(
            validate_upload("large.pdf", MAX_UPLOAD_BYTES + 1)
        )


if __name__ == "__main__":
    unittest.main()
