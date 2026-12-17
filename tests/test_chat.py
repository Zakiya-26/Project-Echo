"""Tests for the recruiter chat workflow."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ai
import backend
import db
from rag import RetrievedChunk


class RecruiterChatTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = db.DATABASE_PATH
        db.DATABASE_PATH = Path(self.temp_dir.name) / "data" / "test.db"
        self.candidate_id = db.add_candidate("Alex")
        self.other_candidate_id = db.add_candidate("Sam")

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def test_retrieves_answers_and_saves_candidate_scoped_chat_with_evidence(
        self,
    ) -> None:
        chunks = [
            RetrievedChunk(
                chunk_id=12,
                candidate_id=self.candidate_id,
                document_id=4,
                source_filename="resume.pdf",
                chunk_text="Built a Python search application.",
                score=0.76,
            )
        ]
        response = ai.CandidateAnswer(
            answer="Built a Python search application. [1]\n\nEvidence: [1] resume.pdf",
            evidence=(
                ai.Evidence(
                    source_id="[1]",
                    filename="resume.pdf",
                    chunk_text="Built a Python search application.",
                ),
            ),
        )

        with (
            patch(
                "backend.rag.retrieve_relevant_chunks",
                return_value=chunks,
            ) as retrieve,
            patch("backend.ai.answer_question", return_value=response) as generate,
        ):
            result = backend.submit_chat_question(
                self.candidate_id,
                "What Python project was built?",
            )

        retrieve.assert_called_once_with(
            self.candidate_id,
            "What Python project was built?",
        )
        generate.assert_called_once_with(
            self.candidate_id,
            "What Python project was built?",
            chunks,
        )
        self.assertEqual(result, response)

        history = db.get_chat_history(self.candidate_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["question"], "What Python project was built?")
        self.assertEqual(history[0]["answer"], response.answer)
        saved_sources = json.loads(history[0]["source"])
        self.assertEqual(saved_sources[0]["filename"], "resume.pdf")
        self.assertEqual(
            saved_sources[0]["chunk_text"],
            "Built a Python search application.",
        )
        self.assertEqual(db.get_chat_history(self.other_candidate_id), [])

    def test_saves_no_information_answer_without_evidence(self) -> None:
        response = ai.CandidateAnswer(ai.UNAVAILABLE_ANSWER, ())

        with (
            patch(
                "backend.rag.retrieve_relevant_chunks",
                return_value=[],
            ) as retrieve,
            patch("backend.ai.answer_question", return_value=response),
        ):
            backend.submit_chat_question(
                self.candidate_id,
                "What are their hobbies?",
            )

        retrieve.assert_called_once_with(
            self.candidate_id,
            "What are their hobbies?",
        )
        history = db.get_chat_history(self.candidate_id)
        self.assertEqual(history[0]["answer"], ai.UNAVAILABLE_ANSWER)
        self.assertEqual(json.loads(history[0]["source"]), [])

    def test_clear_chat_removes_only_selected_candidate_history(self) -> None:
        db.save_chat(self.candidate_id, "Question", "Answer")
        db.save_chat(self.other_candidate_id, "Other question", "Other answer")

        deleted_count = db.clear_chat_history(self.candidate_id)

        self.assertEqual(deleted_count, 1)
        self.assertEqual(db.get_chat_history(self.candidate_id), [])
        self.assertEqual(len(db.get_chat_history(self.other_candidate_id)), 1)


if __name__ == "__main__":
    unittest.main()
