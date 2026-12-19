"""Tests for context-grounded Groq answer generation."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APIError, APIStatusError, APITimeoutError

from ai import (
    AIConfigurationError,
    AIServiceError,
    UNAVAILABLE_ANSWER,
    _get_ai_client,
    answer_question,
    evidence_excerpt,
    generate_evaluation_sections,
)
from rag import RetrievedChunk


class GroqAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            RetrievedChunk(
                chunk_id=10,
                candidate_id=7,
                document_id=2,
                source_filename="resume.pdf",
                chunk_text="Built a Python search application for research teams.",
                score=0.82,
            )
        ]

    def _client(self, response=None, side_effect=None):
        create = Mock(
            return_value=response,
            side_effect=side_effect,
        )
        return (
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=create)
                )
            ),
            create,
        )

    def _completion(self, content: str) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content)
                )
            ]
        )

    def _api_error(self, code: int, message: str) -> APIStatusError:
        request = httpx.Request("POST", "https://api.groq.com/openai/v1")
        return APIStatusError(
            message,
            response=httpx.Response(code, request=request),
            body=None,
        )

    def test_returns_exact_fallback_without_calling_api_when_context_is_empty(
        self,
    ) -> None:
        with patch("ai._get_ai_client") as get_client:
            response = answer_question(7, "What projects?", [])

        self.assertEqual(response.answer, UNAVAILABLE_ANSWER)
        self.assertEqual(response.evidence, ())
        get_client.assert_not_called()

    def test_returns_bulleted_fallback_when_certificate_data_is_missing(self) -> None:
        response = answer_question(7, "What certificates does this candidate have?", [])
        self.assertEqual(response.answer, "- Not available in provided data")

    def test_sends_question_and_sources_to_groq(self) -> None:
        client, create = self._client(
            self._completion("The candidate built a Python search application [1].")
        )

        with patch("ai._get_ai_client", return_value=(client, "test-model")):
            response = answer_question(
                7,
                "What Python project did the candidate build?",
                self.chunks,
            )

        request = create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(request["max_completion_tokens"], 512)
        self.assertEqual(request["messages"][0]["role"], "user")
        self.assertIn(
            "Always answer in short bullet points",
            request["messages"][0]["content"],
        )
        self.assertIn(
            "What Python project did the candidate build?",
            request["messages"][0]["content"],
        )
        self.assertIn("resume.pdf", request["messages"][0]["content"])
        self.assertIn("[1]", request["messages"][0]["content"])
        self.assertEqual(
            response.answer,
            "The candidate built a Python search application [1].",
        )
        self.assertEqual(response.evidence[0].filename, "resume.pdf")

    def test_returns_only_cited_relevant_excerpt_as_evidence(self) -> None:
        chunks = [
            RetrievedChunk(
                chunk_id=20,
                candidate_id=7,
                document_id=2,
                source_filename="resume.pdf",
                chunk_text=(
                    "Alex | alex@example.com\n"
                    "GitHub: github.com/alex\n\n"
                    "PROJECTS\nSmartDesk - IT Helpdesk Management System\n"
                    f"- {'Built and deployed a live IT helpdesk application. ' * 10}"
                ),
                score=0.8,
            ),
            RetrievedChunk(
                chunk_id=21,
                candidate_id=7,
                document_id=3,
                source_filename="certificate.pdf",
                chunk_text="Earned a cloud certificate.",
                score=0.4,
            ),
        ]
        client, _ = self._client(
            self._completion("Completed the SmartDesk project [1].")
        )

        with patch("ai._get_ai_client", return_value=(client, "test-model")):
            response = answer_question(
                7,
                "What projects has the candidate completed?",
                chunks,
            )

        self.assertEqual(len(response.evidence), 1)
        self.assertEqual(response.evidence[0].filename, "resume.pdf")
        self.assertIn("SmartDesk", response.evidence[0].chunk_text)
        self.assertNotIn("certificate", response.evidence[0].chunk_text.casefold())
        self.assertNotIn("alex@example.com", response.evidence[0].chunk_text)
        self.assertNotIn("github", response.evidence[0].chunk_text.casefold())
        self.assertLessEqual(len(response.evidence[0].chunk_text), 300)
        self.assertTrue(response.evidence[0].chunk_text.endswith("..."))

    def test_certificate_excerpt_excludes_unrelated_lines(self) -> None:
        excerpt = evidence_excerpt(
            "What Certificates does the candidate have?",
            (
                "MD Zakiya Banu has Juniper Certificate.\n"
                "She has skills in Core Java and Data Structures.\n"
                "Her career goal is Software Developer."
            ),
        )

        self.assertEqual(excerpt, "MD Zakiya Banu has Juniper Certificate.")

    def test_top_three_skills_answer_is_rendered_as_three_bullets(self) -> None:
        client, create = self._client(
            self._completion(
                "- **Skill:** Python [1]\n"
                "- **Skill:** SQL [1]\n"
                "- **Skill:** FastAPI [1]"
            )
        )

        with patch("ai._get_ai_client", return_value=(client, "test-model")):
            response = answer_question(
                7,
                "What are the candidate's top 3 skills?",
                self.chunks,
            )

        bullets = [
            line for line in response.answer.splitlines()
            if line.startswith("- ")
        ]
        self.assertEqual(len(bullets), 3)
        self.assertIn("Always answer in short bullet points", (
            create.call_args.kwargs["messages"][0]["content"]
        ))

    def test_rejects_context_from_another_candidate(self) -> None:
        wrong_candidate_chunk = RetrievedChunk(
            chunk_id=11,
            candidate_id=8,
            document_id=3,
            source_filename="other_resume.pdf",
            chunk_text="Other candidate's information.",
            score=0.5,
        )

        with patch("ai._get_ai_client") as get_client:
            with self.assertRaises(ValueError):
                answer_question(7, "What skills?", [wrong_candidate_chunk])

        get_client.assert_not_called()

    def test_raises_clear_error_when_api_key_is_missing(self) -> None:
        with (
            patch("ai.load_dotenv"),
            patch.dict(os.environ, {"GROQ_API_KEY": ""}),
        ):
            with self.assertRaises(AIConfigurationError):
                answer_question(7, "What projects?", self.chunks)

    def test_creates_groq_client_with_configured_model(self) -> None:
        with (
            patch("ai.load_dotenv"),
            patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "test-key",
                    "GROQ_MODEL": "test-model",
                },
            ),
            patch("ai.OpenAI") as create_client,
        ):
            client, model = _get_ai_client()

        self.assertIs(client, create_client.return_value)
        self.assertEqual(model, "test-model")
        self.assertEqual(create_client.call_args.kwargs["api_key"], "test-key")
        self.assertEqual(
            create_client.call_args.kwargs["base_url"],
            "https://api.groq.com/openai/v1",
        )
        self.assertEqual(create_client.call_args.kwargs["max_retries"], 0)

    def test_uses_groq_default_model_when_not_configured(self) -> None:
        with (
            patch("ai.load_dotenv"),
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=True),
            patch("ai.OpenAI"),
        ):
            _, model = _get_ai_client()

        self.assertEqual(model, "llama-3.3-70b-versatile")

    def test_reports_groq_api_errors(self) -> None:
        client, _ = self._client(
            side_effect=self._api_error(400, "request failed")
        )

        with patch("ai._get_ai_client", return_value=(client, "test-model")):
            with self.assertRaises(AIServiceError):
                answer_question(7, "What projects?", self.chunks)

    def test_retries_gateway_timeout_and_reports_retry_status(self) -> None:
        completion = self._completion("Built a Python search app [1].")
        client, create = self._client(
            side_effect=[
                self._api_error(504, "gateway timeout"),
                completion,
            ]
        )
        on_retry = Mock()

        with (
            patch("ai._get_ai_client", return_value=(client, "test-model")),
            patch("ai.time.sleep"),
        ):
            response = answer_question(
                7,
                "What projects?",
                self.chunks,
                on_retry=on_retry,
            )

        self.assertTrue(response.answer.startswith("Built a Python search app"))
        self.assertEqual(create.call_count, 2)
        on_retry.assert_called_once_with(1)

    def test_retries_groq_503_response(self) -> None:
        completion = self._completion("Built a Python search app [1].")
        client, create = self._client(
            side_effect=[
                self._api_error(503, "service unavailable"),
                completion,
            ]
        )
        on_retry = Mock()

        with (
            patch("ai._get_ai_client", return_value=(client, "test-model")),
            patch("ai.time.sleep"),
        ):
            response = answer_question(
                7,
                "What projects?",
                self.chunks,
                on_retry=on_retry,
            )

        self.assertIn("[1]", response.answer)
        self.assertEqual(create.call_count, 2)
        on_retry.assert_called_once_with(1)
        self.assertEqual(
            [
                call.kwargs["model"]
                for call in create.call_args_list
            ],
            ["test-model", "test-model"],
        )
        self.assertEqual(
            create.call_args_list[0].kwargs["max_completion_tokens"],
            512,
        )

    def test_uses_low_reasoning_for_gpt_oss(self) -> None:
        client, create = self._client(
            self._completion("Built a Python search application [1].")
        )

        with patch(
            "ai._get_ai_client",
            return_value=(client, "openai/gpt-oss-20b"),
        ):
            answer_question(7, "What projects?", self.chunks)

        self.assertEqual(
            create.call_args.kwargs["reasoning_effort"],
            "low",
        )

    def test_retries_three_times_then_returns_a_friendly_error(self) -> None:
        client, create = self._client(
            side_effect=self._api_error(503, "service unavailable")
        )
        on_retry = Mock()

        with (
            patch("ai._get_ai_client", return_value=(client, "test-model")),
            patch("ai.time.sleep"),
        ):
            with self.assertRaisesRegex(
                AIServiceError,
                "Groq is temporarily unavailable",
            ):
                answer_question(
                    7,
                    "What projects?",
                    self.chunks,
                    on_retry=on_retry,
                )

        self.assertEqual(create.call_count, 4)
        self.assertEqual(on_retry.call_count, 3)
        self.assertEqual(
            [call.kwargs["model"] for call in create.call_args_list],
            [
                "test-model",
                "test-model",
                "test-model",
                "test-model",
            ],
        )

    def test_reports_empty_model_responses(self) -> None:
        client, _ = self._client(SimpleNamespace(choices=[]))

        with patch("ai._get_ai_client", return_value=(client, "test-model")):
            with self.assertLogs("ai", level="ERROR") as captured:
                with self.assertRaises(AIServiceError):
                    answer_question(7, "What projects?", self.chunks)

        self.assertIn("Groq returned no choices", captured.output[0])

    def test_logs_empty_message_content_and_finish_reason(self) -> None:
        completion = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=""),
                    finish_reason="length",
                )
            ]
        )
        client, _ = self._client(completion)

        with patch("ai._get_ai_client", return_value=(client, "test-model")):
            with self.assertLogs("ai", level="ERROR") as captured:
                with self.assertRaises(AIServiceError):
                    answer_question(7, "What projects?", self.chunks)

        self.assertIn("finish_reason=length", captured.output[0])

    def test_builds_report_prompt_from_profile_and_candidate_evidence(self) -> None:
        profile = {
            "id": 7,
            "name": "Alex",
            "skills": "Python, SQL",
            "goals": "Build data products",
        }
        with patch(
            "ai._request_ai_response",
            return_value="2. Technical Skills\nPython, SQL [Profile]",
        ) as request:
            sections = generate_evaluation_sections(profile, self.chunks)

        self.assertIn("2. Technical Skills", sections)
        prompt = request.call_args.args[1]
        self.assertIn("Python, SQL", prompt)
        self.assertIn("resume.pdf", prompt)
        self.assertIn("Completed Projects", request.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
