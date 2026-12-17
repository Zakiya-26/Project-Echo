"""Tests for end-to-end candidate evaluation report generation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ai
import backend
import db
from rag import RetrievedChunk


class CandidateEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = db.DATABASE_PATH
        db.DATABASE_PATH = Path(self.temp_dir.name) / "data" / "test.db"
        self.candidate_id = db.add_candidate(
            "Alex Morgan",
            "Python, SQL",
            "Build data products",
        )
        self.document_id = db.add_document(
            self.candidate_id,
            "resume.pdf",
            "uploads/alex/resume.pdf",
        )
        self.chunks = [
            RetrievedChunk(
                chunk_id=8,
                candidate_id=self.candidate_id,
                document_id=self.document_id,
                source_filename="resume.pdf",
                chunk_text="Completed a Python analytics dashboard project.",
                score=0.8,
            )
        ]

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def test_generates_saves_and_returns_structured_evidence_report(self) -> None:
        sections = (
            "2. Technical Skills\nPython, SQL [Profile]\n\n"
            "3. Completed Projects\nPython analytics dashboard [1]\n\n"
            "4. Key Strengths\nData analysis [1]\n\n"
            "5. Recommended Job Roles\nData Analyst [Profile]\n\n"
            "6. Overall Summary\nExperienced with documented data tools."
        )
        with (
            patch(
                "backend.rag.retrieve_relevant_chunks",
                return_value=self.chunks,
            ) as retrieve,
            patch(
                "backend.ai.generate_evaluation_sections",
                return_value=sections,
            ) as generate,
        ):
            report = backend.generate_candidate_report(self.candidate_id)

        retrieve.assert_called_once_with(
            self.candidate_id,
            "Tell me everything about this candidate",
            top_k=10,
        )
        generate.assert_called_once()
        self.assertIn("CANDIDATE EVALUATION REPORT", report)
        self.assertIn("1. Candidate Name\nAlex Morgan", report)
        for heading in (
            "2. Technical Skills",
            "3. Completed Projects",
            "4. Key Strengths",
            "5. Recommended Job Roles",
            "6. Overall Summary",
            "7. Supporting Evidence",
        ):
            self.assertIn(heading, report)
        self.assertIn(
            "[1] resume.pdf: Completed a Python analytics dashboard project.",
            report,
        )
        saved_report = db.get_latest_evaluation(self.candidate_id)
        self.assertEqual(saved_report["report"], report)

    def test_unknown_candidate_does_not_call_ai_or_retrieval(self) -> None:
        with (
            patch("backend.rag.retrieve_relevant_chunks") as retrieve,
            patch("backend.ai.generate_evaluation_sections") as generate,
        ):
            with self.assertRaises(backend.CandidateNotFoundError):
                backend.generate_candidate_report(-1)

        retrieve.assert_not_called()
        generate.assert_not_called()

    def test_report_context_cannot_mix_candidates(self) -> None:
        other_candidate_id = db.add_candidate("Sam")
        other_candidate_chunk = RetrievedChunk(
            chunk_id=9,
            candidate_id=other_candidate_id,
            document_id=None,
            source_filename="other.txt",
            chunk_text="Different candidate data.",
            score=0.5,
        )

        with self.assertRaises(ValueError):
            ai.generate_evaluation_sections(
                db.get_candidate(self.candidate_id),
                [other_candidate_chunk],
            )

    def test_empty_profile_information_returns_missing_sections(self) -> None:
        candidate_id = db.add_candidate("Taylor")
        profile = db.get_candidate(candidate_id)

        with patch("ai._request_gemini_response") as request:
            sections = ai.generate_evaluation_sections(profile, [])

        self.assertIn(
            "2. Technical Skills\nNot documented in provided information.",
            sections,
        )
        self.assertIn("6. Overall Summary", sections)
        request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
