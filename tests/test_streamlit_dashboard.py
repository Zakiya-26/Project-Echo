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
            pin="1234",
        )

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def choose_role(self, app_test: AppTest, role: str) -> None:
        """Select a workspace from the application home screen."""
        app_test.button(key=f"select_role_{role}").click().run(timeout=30)

    def test_dashboard_and_workspace_pages_render(self) -> None:
        candidate_pages = (
            "Candidate Registration",
            "My Profile - Edit/Delete",
            "My Document Upload",
        )
        recruiter_pages = (
            "Candidate Directory",
            "Recruiter AI Chat",
            "Candidate Evaluation Report",
        )
        admin_pages = (
            "Overview Dashboard",
            "All Candidates List",
            "Document Management",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.assertFalse(app_test.exception)
        self.assertFalse(app_test.sidebar.radio)
        self.assertTrue(
            any(
                "Project ECHO - AI-Powered Candidate Digital Twin" in element.value
                for element in app_test.markdown
            )
        )

        self.choose_role(app_test, "candidate")
        self.assertEqual(app_test.sidebar.radio[0].options, list(candidate_pages))
        for page in candidate_pages[1:]:
            app_test.sidebar.radio[0].set_value(page).run(timeout=30)
            self.assertFalse(app_test.exception)
            self.assertEqual(app_test.sidebar.radio[0].value, page)

        app_test.button(key="switch_role_home").click().run(timeout=30)
        self.choose_role(app_test, "recruiter")
        self.assertEqual(app_test.sidebar.radio[0].options, list(recruiter_pages))
        for page in recruiter_pages:
            app_test.sidebar.radio[0].set_value(page).run(timeout=30)
            self.assertFalse(app_test.exception)
            self.assertEqual(app_test.sidebar.radio[0].value, page)

        app_test.button(key="switch_role_home").click().run(timeout=30)
        self.choose_role(app_test, "admin")
        self.assertEqual(app_test.sidebar.radio[0].options, list(admin_pages))
        for page in admin_pages:
            app_test.sidebar.radio[0].set_value(page).run(timeout=30)
            self.assertFalse(app_test.exception)
            self.assertEqual(app_test.sidebar.radio[0].value, page)

    def test_candidate_lists_use_display_serial_without_changing_candidate_ids(
        self,
    ) -> None:
        candidate_ids = [1]
        for index in range(2, 7):
            candidate_ids.append(
                db.add_candidate(f"Candidate {index}", "Python", "Build software")
            )
        db.delete_candidate(candidate_ids[3])
        db.delete_candidate(candidate_ids[4])
        expected_candidate_ids = [1, 2, 3, 6]

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "recruiter")
        app_test.sidebar.radio[0].set_value("Candidate Directory").run(timeout=30)

        directory_table = app_test.dataframe[0].value
        self.assertEqual(
            list(directory_table.columns[:2]),
            ["S.No", "Candidate ID"],
        )
        self.assertEqual(list(directory_table["S.No"]), [1, 2, 3, 4])
        self.assertEqual(
            list(directory_table["Candidate ID"]),
            expected_candidate_ids,
        )
        candidate_selector = app_test.selectbox(key="directory_candidate")
        self.assertEqual(candidate_selector.value, 1)
        self.assertEqual(
            [label.rsplit("ID: ", 1)[1].rstrip(")") for label in candidate_selector.options],
            ["1", "2", "3", "6"],
        )

        app_test.button(key="switch_role_home").click().run(timeout=30)
        self.choose_role(app_test, "admin")
        app_test.sidebar.radio[0].set_value("All Candidates List").run(timeout=30)

        admin_table = app_test.dataframe[0].value
        self.assertEqual(
            list(admin_table.columns[:2]),
            ["S.No", "Candidate ID"],
        )
        self.assertEqual(list(admin_table["S.No"]), [1, 2, 3, 4])
        self.assertEqual(
            list(admin_table["Candidate ID"]),
            expected_candidate_ids,
        )

    def test_candidate_registration_form_saves_profile(self) -> None:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.text_input[0].set_value("Casey Example")
        app_test.text_input(key="candidate_phone").set_value("555-0100")
        app_test.text_input(key="candidate_pin").set_value("4821")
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
        self.assertEqual(db.get_candidate_phone(candidates[0]["id"]), "5550100")
        self.assertTrue(db.verify_candidate_pin(candidates[0]["id"], "4821"))

    def test_my_profile_wrong_pin_does_not_show_edit_fields(self) -> None:
        candidate_id = db.add_candidate(
            "Private Candidate",
            "Python",
            "Build tools",
            pin="4821",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Profile - Edit/Delete").run(
            timeout=30
        )
        app_test.number_input(key="my_profile_candidate_id").set_value(
            candidate_id
        ).run(timeout=30)
        app_test.text_input(key="my_profile_pin").set_value("0000")
        unlock_button = next(
            button
            for button in app_test.form_submit_button
            if button.label == "Unlock My Profile"
        )
        unlock_button.click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertEqual(
            app_test.error[0].value,
            "Wrong ID or PIN. You cannot edit others' details.",
        )
        self.assertFalse(
            any(
                element.key.startswith("my_profile_name_")
                for element in app_test.text_input
            )
        )

    def open_forgot_pin_form(self, candidate_id: int) -> AppTest:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Profile - Edit/Delete").run(
            timeout=30
        )
        app_test.number_input(key="my_profile_candidate_id").set_value(
            candidate_id
        ).run(timeout=30)
        app_test.button(key="forgot_pin_button").click().run(timeout=30)
        return app_test

    def test_forgot_pin_resets_pin_when_registered_phone_matches(self) -> None:
        candidate_id = db.add_candidate(
            "Protected Candidate",
            "Python",
            "Build tools",
            pin="1234",
            phone="555-0100",
        )
        app_test = self.open_forgot_pin_form(candidate_id)
        self.assertEqual(
            app_test.number_input(key="forgot_pin_candidate_id").value,
            candidate_id,
        )
        app_test.text_input(key="forgot_pin_phone").set_value("(555) 0100")
        app_test.text_input(key="forgot_pin_new").set_value("4821")
        app_test.text_input(key="forgot_pin_confirm").set_value("4821")
        app_test.form_submit_button[0].click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertTrue(db.verify_candidate_pin(candidate_id, "4821"))
        self.assertFalse(db.verify_candidate_pin(candidate_id, "1234"))
        self.assertTrue(
            any(
                "PIN reset successful, please login with new PIN" in element.value
                for element in app_test.success
            )
        )

    def test_forgot_pin_rejects_mismatched_registered_phone(self) -> None:
        candidate_id = db.add_candidate(
            "Protected Candidate",
            "Python",
            "Build tools",
            pin="1234",
            phone="555-0100",
        )
        app_test = self.open_forgot_pin_form(candidate_id)
        app_test.text_input(key="forgot_pin_phone").set_value("555-0199")
        app_test.text_input(key="forgot_pin_new").set_value("4821")
        app_test.text_input(key="forgot_pin_confirm").set_value("4821")
        app_test.form_submit_button[0].click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertEqual(app_test.error[-1].value, "Phone does not match")
        self.assertTrue(db.verify_candidate_pin(candidate_id, "1234"))
        self.assertFalse(db.verify_candidate_pin(candidate_id, "4821"))

    def test_forgot_pin_also_works_for_legacy_profile_without_pin(self) -> None:
        candidate_id = db.add_candidate(
            "Legacy Candidate",
            "Python",
            "Build tools",
            phone="555-0101",
        )
        app_test = self.open_forgot_pin_form(candidate_id)
        app_test.text_input(key="forgot_pin_phone").set_value("5550101")
        app_test.text_input(key="forgot_pin_new").set_value("9876")
        app_test.text_input(key="forgot_pin_confirm").set_value("9876")
        app_test.form_submit_button[0].click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertTrue(db.verify_candidate_pin(candidate_id, "9876"))
        self.assertTrue(
            any(
                "PIN reset successful, please login with new PIN" in element.value
                for element in app_test.success
            )
        )

    def test_my_profile_legacy_candidate_can_set_pin_and_edit_details(self) -> None:
        candidate_id = db.add_candidate(
            "Legacy Candidate",
            "Python",
            "Build tools",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Profile - Edit/Delete").run(
            timeout=30
        )
        app_test.number_input(key="my_profile_candidate_id").set_value(
            candidate_id
        ).run(timeout=30)

        self.assertTrue(
            any(
                "No PIN set for this old profile. Set a new PIN now:"
                in element.value
                for element in app_test.markdown
            )
        )
        app_test.text_input(key="my_profile_new_pin").set_value("4821")
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Set PIN & Unlock"
        ).click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertTrue(db.verify_candidate_pin(candidate_id, "4821"))
        app_test.text_input(key=f"my_profile_name_{candidate_id}").set_value(
            "Updated Legacy Candidate"
        )
        app_test.text_area(key=f"my_profile_skills_{candidate_id}").set_value(
            "Python, SQL"
        )
        app_test.text_area(key=f"my_profile_goals_{candidate_id}").set_value(
            "Build reliable tools"
        )
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Update My Details"
        ).click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertEqual(
            db.get_candidate(candidate_id)["name"],
            "Updated Legacy Candidate",
        )
        self.assertTrue(db.verify_candidate_pin(candidate_id, "4821"))

    def test_my_profile_unlock_updates_candidate_details(self) -> None:
        candidate_id = db.add_candidate(
            "Private Candidate",
            "Python",
            "Build tools",
            pin="4821",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Profile - Edit/Delete").run(
            timeout=30
        )
        app_test.number_input(key="my_profile_candidate_id").set_value(
            candidate_id
        )
        app_test.text_input(key="my_profile_pin").set_value("4821")
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Unlock My Profile"
        ).click().run(timeout=30)

        app_test.text_input(key=f"my_profile_name_{candidate_id}").set_value(
            "Updated Candidate"
        )
        app_test.text_area(key=f"my_profile_skills_{candidate_id}").set_value(
            "Python, SQL"
        )
        app_test.text_area(key=f"my_profile_goals_{candidate_id}").set_value(
            "Build reliable products"
        )
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Update My Details"
        ).click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertEqual(db.get_candidate(candidate_id)["name"], "Updated Candidate")
        self.assertEqual(db.get_candidate(candidate_id)["skills"], "Python, SQL")
        self.assertTrue(db.verify_candidate_pin(candidate_id, "4821"))
        self.assertTrue(
            any(
                "Your details were updated successfully." in element.value
                for element in app_test.success
            )
        )

    def test_my_profile_unlocked_candidate_can_delete_own_profile(self) -> None:
        candidate_id = db.add_candidate(
            "Private Candidate",
            "Python",
            "Build tools",
            pin="4821",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Profile - Edit/Delete").run(
            timeout=30
        )
        app_test.number_input(key="my_profile_candidate_id").set_value(
            candidate_id
        )
        app_test.text_input(key="my_profile_pin").set_value("4821")
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Unlock My Profile"
        ).click().run(timeout=30)
        app_test.button(key=f"delete_my_profile_{candidate_id}").click().run(
            timeout=30
        )

        self.assertFalse(app_test.exception)
        self.assertIsNone(db.get_candidate(candidate_id))
        self.assertTrue(
            any(
                "Your profile was deleted successfully." in element.value
                for element in app_test.success
            )
        )

    def test_document_upload_page_stores_pdf_and_txt_files(self) -> None:
        source_app = Path(__file__).resolve().parents[1] / "app.py"
        temporary_app = self.root / "app.py"
        shutil.copyfile(source_app, temporary_app)
        app_test = AppTest.from_file(str(temporary_app)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Document Upload").run(timeout=30)
        app_test.number_input(key="my_documents_candidate_id").set_value(1)
        app_test.text_input(key="my_documents_pin").set_value("1234")
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Unlock My Documents"
        ).click().run(timeout=30)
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

    def test_candidate_cannot_unlock_another_profiles_document_upload(self) -> None:
        other_candidate_id = db.add_candidate(
            "Another Candidate",
            "SQL",
            "Build databases",
            pin="5678",
        )
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app_test = AppTest.from_file(str(app_path)).run(timeout=30)
        self.choose_role(app_test, "candidate")
        app_test.sidebar.radio[0].set_value("My Document Upload").run(timeout=30)
        app_test.number_input(key="my_documents_candidate_id").set_value(
            other_candidate_id
        )
        app_test.text_input(key="my_documents_pin").set_value("1234")
        next(
            button
            for button in app_test.form_submit_button
            if button.label == "Unlock My Documents"
        ).click().run(timeout=30)

        self.assertFalse(app_test.exception)
        self.assertEqual(
            app_test.error[0].value,
            "Wrong ID or PIN. You cannot upload to others' profiles.",
        )
        self.assertFalse(
            any(button.label == "Upload documents" for button in app_test.button)
        )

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
        self.choose_role(app_test, "recruiter")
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
            self.choose_role(app_test, "recruiter")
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
