"""Smoke tests for the Project ECHO Streamlit navigation."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ai
import db
from streamlit.testing.v1 import AppTest


class StreamlitDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.original_database_path = db.DATABASE_PATH
        db.DATABASE_PATH = self.root / "data" / "dashboard.db"
        db.add_candidate(
            "Dashboard Test Candidate",
            "Python, SQLite",
            "Build useful software",
        )

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def test_dashboard_and_workspace_pages_render(self) -> None:
        pages = (
            "Dashboard / Home",
            "Candidate Registration",
            "Candidate Directory",
            "Document Upload",
            "Recruiter AI Chat",
            "Candidate Evaluation Report",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app_test.exception)
        self.assertEqual(app_test.sidebar.radio[0].value, pages[0])

        for page in pages[1:]:
            with self.subTest(page=page):
                app_test.sidebar.radio[0].set_value(page).run(timeout=30)
                self.assertFalse(app_test.exception)
                self.assertEqual(app_test.sidebar.radio[0].value, page)

    def test_candidate_registration_form_saves_profile(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        app_test.sidebar.radio[0].set_value("Candidate Registration").run(
            timeout=30
        )
        app_test.text_input[0].set_value("Casey Example")
        app_test.text_area[0].set_value("Python, SQL")
        app_test.text_area[1].set_value("Build reliable data products")
        app_test.form_submit_button[0].click().run(timeout=30)

        self.assertFalse(app_test.exception)
        candidates = db.get_all_candidates()
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates[0]["name"], "Casey Example")
        self.assertEqual(candidates[0]["skills"], "Python, SQL")
        self.assertEqual(
            candidates[0]["goals"],
            "Build reliable data products",
        )

    def test_document_upload_page_stores_pdf_and_txt_files(self) -> None:
        source_app = Path(__file__).resolve().parents[1] / "app.py"
        temporary_app = self.root / "app.py"
        shutil.copyfile(source_app, temporary_app)
        app_test = AppTest.from_file(str(temporary_app)).run(timeout=30)
        app_test.sidebar.radio[0].set_value("Document Upload").run(timeout=30)
        app_test.file_uploader[0].set_value(
            [
                ("resume.pdf", b"%PDF-1.4 test resume", "application/pdf"),
                ("notes.txt", b"Python, SQL", "text/plain"),
            ]
        ).run(timeout=30)

        upload_button = next(
            button
            for button in app_test.button
            if button.label == "Upload documents"
        )
        upload_button.click().run(timeout=30)

        self.assertFalse(app_test.exception)
        documents = db.get_documents(1)
        self.assertEqual(
            {document["filename"] for document in documents},
            {"resume.pdf", "notes.txt"},
        )
        for document in documents:
            saved_path = self.root / document["filepath"]
            self.assertTrue(saved_path.exists())
            self.assertGreater(saved_path.stat().st_size, 0)

    def test_chat_evidence_is_rendered_as_source_bullets(self) -> None:
        db.save_chat(
            1,
            "What skills?",
            "- **Skill:** Python [1]",
            json.dumps(
                [
                    {
                        "source_id": "[1]",
                        "filename": "resume.pdf",
                        "chunk_text": "The candidate uses Python.",
                    },
                    {
                        "source_id": "[2]",
                        "filename": "portfolio.txt",
                        "chunk_text": "The candidate built a search tool.",
                    },
                ]
            ),
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        app_test.sidebar.radio[0].set_value("Recruiter AI Chat").run(timeout=30)

        self.assertFalse(app_test.exception)
        rendered_markdown = [element.value for element in app_test.markdown]
        self.assertIn(
            "- **[1] resume.pdf:** The candidate uses Python.",
            rendered_markdown,
        )
        self.assertIn(
            "- **[2] portfolio.txt:** The candidate built a search tool.",
            rendered_markdown,
        )

    def test_top_three_skills_are_displayed_as_three_chat_bullets(self) -> None:
        answer = ai.CandidateAnswer(
            answer=(
                "- **Skill:** Python [1]\n"
                "- **Skill:** SQL [1]\n"
                "- **Skill:** FastAPI [1]"
            ),
            evidence=(),
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        with patch("backend.submit_chat_question", return_value=answer):
            app_test = AppTest.from_file(str(app_path)).run(timeout=30)
            app_test.sidebar.radio[0].set_value("Recruiter AI Chat").run(
                timeout=30
            )
            app_test.chat_input[0].set_value(
                "What are the candidate's top 3 skills?"
            ).run(timeout=30)

        self.assertFalse(app_test.exception)
        answer_markdown = next(
            element.value
            for element in app_test.markdown
            if "FastAPI [1]" in element.value
        )
        self.assertEqual(
            sum(line.startswith("- **Skill:**") for line in answer_markdown.splitlines()),
            3,
        )


if __name__ == "__main__":
    unittest.main()
