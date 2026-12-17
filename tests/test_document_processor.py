"""Tests for candidate document text extraction and processing."""

import tempfile
import unittest
from pathlib import Path

import db
from document_processor import (
    DocumentProcessingError,
    clean_text,
    extract_text,
    process_candidate_documents,
    split_into_chunks,
)


class DocumentProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = db.DATABASE_PATH
        self.root = Path(self.temp_dir.name)
        db.DATABASE_PATH = self.root / "data" / "test.db"
        self.candidate_id = db.add_candidate("Alex")

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def add_text_document(
        self,
        candidate_id: int,
        filename: str,
        contents: str,
    ) -> int:
        path = self.root / filename
        path.write_text(contents, encoding="utf-8")
        return db.add_document(
            candidate_id,
            filename,
            str(path),
            "Resume",
        )

    def test_cleans_text_and_splits_with_overlap(self) -> None:
        self.assertEqual(clean_text("  Python\tSQL  \n\n\n AI  "), "Python SQL\n\nAI")

        chunks = split_into_chunks(
            "alpha beta gamma delta epsilon zeta",
            chunk_size=16,
            overlap=4,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 16 for chunk in chunks))
        self.assertTrue(
            any(
                chunks[index][-4:] == chunks[index + 1][:4]
                for index in range(len(chunks) - 1)
            )
        )

    def test_extracts_txt_and_rejects_empty_or_unsupported_files(self) -> None:
        text_path = self.root / "resume.txt"
        text_path.write_text("  Python   developer  ", encoding="utf-8")
        self.assertEqual(extract_text(text_path), "Python developer")

        empty_path = self.root / "empty.txt"
        empty_path.write_text("", encoding="utf-8")
        with self.assertRaises(DocumentProcessingError):
            extract_text(empty_path)

        with self.assertRaises(DocumentProcessingError):
            extract_text(self.root / "resume.docx")

    def test_processes_only_selected_candidate_and_skips_duplicates(self) -> None:
        other_candidate_id = db.add_candidate("Sam")
        first_document_id = self.add_text_document(
            self.candidate_id,
            "alex.txt",
            "Python systems engineer building reliable search tools.",
        )
        self.add_text_document(
            other_candidate_id,
            "sam.txt",
            "This information must remain with Sam only.",
        )

        results = process_candidate_documents(
            self.candidate_id,
            chunk_size=20,
            overlap=5,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "processed")
        stored_chunks = db.get_document_chunks(
            self.candidate_id,
            first_document_id,
        )
        self.assertEqual(len(stored_chunks), results[0].chunk_count)
        self.assertTrue(
            all(
                chunk["candidate_id"] == self.candidate_id
                and chunk["document_id"] == first_document_id
                for chunk in stored_chunks
            )
        )
        self.assertEqual(db.get_chunks(other_candidate_id), [])

        repeated_results = process_candidate_documents(self.candidate_id)
        self.assertEqual(repeated_results[0].status, "skipped")

    def test_reports_unreadable_pdf_and_file_read_errors(self) -> None:
        unreadable_pdf = self.root / "broken.pdf"
        unreadable_pdf.write_bytes(b"not a valid PDF")
        with self.assertRaises(DocumentProcessingError):
            extract_text(unreadable_pdf)

        missing_path = self.root / "missing.txt"
        db.add_document(
            self.candidate_id,
            "missing.txt",
            str(missing_path),
            "Resume",
        )
        db.add_document(
            self.candidate_id,
            "broken.pdf",
            str(unreadable_pdf),
            "Resume",
        )

        results = process_candidate_documents(self.candidate_id)

        self.assertEqual([result.status for result in results], ["failed", "failed"])

    def test_prevents_chunks_from_crossing_candidate_boundaries(self) -> None:
        other_candidate_id = db.add_candidate("Sam")
        document_id = db.add_document(
            self.candidate_id,
            "resume.txt",
            "uploads/resume.txt",
        )

        with self.assertRaises(db.DatabaseError):
            db.add_document_chunks(
                other_candidate_id,
                document_id,
                "resume.txt",
                ["Must not be stored for Sam."],
            )

    def test_rejects_invalid_chunk_configuration(self) -> None:
        with self.assertRaises(ValueError):
            split_into_chunks("text", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()
