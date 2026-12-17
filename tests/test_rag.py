"""Tests for candidate-scoped lexical retrieval."""

import tempfile
import unittest
from pathlib import Path

import db
from rag import retrieve_relevant_chunks


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = db.DATABASE_PATH
        db.DATABASE_PATH = Path(self.temp_dir.name) / "data" / "test.db"
        self.candidate_id = db.add_candidate("Alex")
        self.other_candidate_id = db.add_candidate("Sam")

        self.resume_id = db.add_document(
            self.candidate_id,
            "resume.pdf",
            "uploads/alex/resume.pdf",
        )
        db.add_document_chunks(
            self.candidate_id,
            self.resume_id,
            "resume.pdf",
            [
                "Built a Python search application for research teams.",
                "Used Python tools to support application users.",
                "Managed interview schedules and recruiter feedback.",
                "Earned a Certificate in cloud security.",
            ],
        )
        db.add_chunk(
            self.candidate_id,
            "resume.pdf",
            (
                "PROJECTS\nSmartDesk - IT Helpdesk Management System\n"
                "- Built and deployed a live IT helpdesk web application."
            ),
            self.resume_id,
        )

        other_resume_id = db.add_document(
            self.other_candidate_id,
            "sam_resume.pdf",
            "uploads/sam/resume.pdf",
        )
        db.add_document_chunks(
            self.other_candidate_id,
            other_resume_id,
            "sam_resume.pdf",
            ["Built a Python search application for mobile devices."],
        )

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def test_returns_relevant_chunks_with_source_and_candidate_scope(self) -> None:
        results = retrieve_relevant_chunks(
            self.candidate_id,
            "Which Python search application did the candidate build?",
            top_k=2,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].source_filename, "resume.pdf")
        self.assertIn("Python search application", results[0].chunk_text)
        self.assertGreater(results[0].score, results[1].score)
        self.assertTrue(
            all(result.candidate_id == self.candidate_id for result in results)
        )

    def test_returns_no_chunks_when_no_relevant_match_exists(self) -> None:
        results = retrieve_relevant_chunks(
            self.candidate_id,
            "Quantum geology and ocean temperatures",
        )
        self.assertEqual(results, [])

    def test_project_and_certificate_questions_return_only_matching_chunks(self) -> None:
        project_results = retrieve_relevant_chunks(
            self.candidate_id,
            "What projects has the candidate completed?",
        )
        certificate_results = retrieve_relevant_chunks(
            self.candidate_id,
            "What certificates does the candidate have?",
        )

        self.assertEqual(len(project_results), 1)
        self.assertIn("SmartDesk", project_results[0].chunk_text)
        self.assertEqual(len(certificate_results), 1)
        self.assertIn("Certificate", certificate_results[0].chunk_text)
        self.assertNotIn(
            project_results[0].chunk_id,
            {chunk.chunk_id for chunk in certificate_results},
        )

    def test_broad_questions_return_up_to_five_candidate_chunks(self) -> None:
        for index in range(3):
            db.add_chunk(
                self.candidate_id,
                "portfolio.txt",
                f"Additional candidate detail {index}.",
            )

        for question in (
            "Tell me everything",
            "about this candidate",
            "summarize",
        ):
            with self.subTest(question=question):
                results = retrieve_relevant_chunks(self.candidate_id, question)
                self.assertEqual(len(results), 5)
                self.assertTrue(
                    all(
                        result.candidate_id == self.candidate_id
                        for result in results
                    )
                )

    def test_singular_and_plural_certificate_queries_match_same_chunks(self) -> None:
        plural_results = retrieve_relevant_chunks(
            self.candidate_id,
            "certificates",
        )
        singular_results = retrieve_relevant_chunks(
            self.candidate_id,
            "certificate",
        )

        self.assertTrue(plural_results)
        self.assertEqual(
            [result.chunk_id for result in plural_results],
            [result.chunk_id for result in singular_results],
        )

    def test_returns_empty_list_for_candidate_without_chunks(self) -> None:
        new_candidate_id = db.add_candidate("Taylor")
        self.assertEqual(
            retrieve_relevant_chunks(new_candidate_id, "Python"),
            [],
        )

    def test_validates_top_k_and_relevance_threshold(self) -> None:
        with self.assertRaises(ValueError):
            retrieve_relevant_chunks(self.candidate_id, "Python", top_k=0)
        with self.assertRaises(ValueError):
            retrieve_relevant_chunks(self.candidate_id, "Python", min_score=1.1)


if __name__ == "__main__":
    unittest.main()
