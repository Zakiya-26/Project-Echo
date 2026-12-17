"""Tests for the Project ECHO FastAPI routes."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import ai
import api
import db
from backend import CandidateNotFoundError


client = TestClient(api.app)


class CandidateEndpointTests(unittest.TestCase):
    def test_returns_candidate_profile(self) -> None:
        candidate = {
            "id": 5,
            "name": "Alex",
            "skills": "Python, SQL",
            "goals": "Build data products",
        }
        with patch("api.db.get_candidate", return_value=candidate):
            response = client.get("/candidate/5")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), candidate)

    def test_returns_404_for_missing_candidate(self) -> None:
        with patch("api.db.get_candidate", return_value=None):
            response = client.get("/candidate/999")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Candidate not found.")

    def test_rejects_non_positive_candidate_id(self) -> None:
        with patch("api.db.get_candidate") as get_candidate:
            response = client.get("/candidate/0")

        self.assertEqual(response.status_code, 422)
        get_candidate.assert_not_called()


class ChatEndpointTests(unittest.TestCase):
    def test_rejects_missing_or_blank_question(self) -> None:
        missing_question = client.post("/chat", json={"candidate_id": 1})
        blank_question = client.post(
            "/chat",
            json={"candidate_id": 1, "question": "   "},
        )

        self.assertEqual(missing_question.status_code, 422)
        self.assertEqual(blank_question.status_code, 422)

    def test_returns_answer_and_evidence_sources(self) -> None:
        response_data = ai.CandidateAnswer(
            answer="Built a Python search tool [1].",
            evidence=(
                ai.Evidence(
                    source_id="[1]",
                    filename="resume.pdf",
                    chunk_text="Built a Python search tool.",
                ),
            ),
        )
        with patch("api.submit_chat_question", return_value=response_data) as chat:
            response = client.post(
                "/chat",
                json={
                    "candidate_id": 5,
                    "question": "  What did they build?  ",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "answer": "Built a Python search tool [1].",
                "evidence": [
                    {
                        "source_id": "[1]",
                        "filename": "resume.pdf",
                        "text": "Built a Python search tool.",
                    }
                ],
            },
        )
        chat.assert_called_once_with(5, "What did they build?")

    def test_maps_chat_service_errors_to_http_statuses(self) -> None:
        with patch(
            "api.submit_chat_question",
            side_effect=CandidateNotFoundError(),
        ):
            missing_candidate = client.post(
                "/chat",
                json={"candidate_id": 99, "question": "What skills?"},
            )
        self.assertEqual(missing_candidate.status_code, 404)

        with patch(
            "api.submit_chat_question",
            side_effect=ai.AIServiceError("provider internals"),
        ):
            unavailable = client.post(
                "/chat",
                json={"candidate_id": 5, "question": "What skills?"},
            )
        self.assertEqual(unavailable.status_code, 503)
        self.assertEqual(
            unavailable.json()["detail"],
            "AI service is currently unavailable.",
        )
        self.assertNotIn("provider internals", unavailable.text)

        with patch(
            "api.submit_chat_question",
            side_effect=db.DatabaseError("database internals"),
        ):
            database_failure = client.post(
                "/chat",
                json={"candidate_id": 5, "question": "What skills?"},
            )
        self.assertEqual(database_failure.status_code, 500)
        self.assertNotIn("database internals", database_failure.text)


class ReportEndpointTests(unittest.TestCase):
    def test_returns_generated_report(self) -> None:
        with patch(
            "api.generate_candidate_report",
            return_value="CANDIDATE EVALUATION REPORT",
        ) as generate:
            response = client.post("/report/5")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "candidate_id": 5,
                "report": "CANDIDATE EVALUATION REPORT",
            },
        )
        generate.assert_called_once_with(5)

    def test_maps_missing_candidate_and_ai_error(self) -> None:
        with patch(
            "api.generate_candidate_report",
            side_effect=CandidateNotFoundError(),
        ):
            missing_candidate = client.post("/report/99")
        self.assertEqual(missing_candidate.status_code, 404)

        with patch(
            "api.generate_candidate_report",
            side_effect=ai.AIConfigurationError("missing key"),
        ):
            unavailable = client.post("/report/5")
        self.assertEqual(unavailable.status_code, 503)
        self.assertNotIn("missing key", unavailable.text)

    def test_rejects_invalid_report_id(self) -> None:
        response = client.post("/report/-1")
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
