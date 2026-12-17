"""Tests for the Project ECHO SQLite helper functions."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

import db


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = db.DATABASE_PATH
        db.DATABASE_PATH = Path(self.temp_dir.name) / "data" / "test.db"

    def tearDown(self) -> None:
        db.DATABASE_PATH = self.original_database_path
        self.temp_dir.cleanup()

    def test_creates_tables_and_stores_candidate_data(self) -> None:
        candidate_id = db.add_candidate("Alex", "Python, SQL", "Build AI tools")

        self.assertEqual(
            db.get_candidate(candidate_id),
            {
                "id": candidate_id,
                "name": "Alex",
                "skills": "Python, SQL",
                "goals": "Build AI tools",
            },
        )
        self.assertIsNone(db.get_candidate(-1))
        db.add_candidate("Sam", "Java", "Lead a team")
        self.assertEqual(
            [candidate["name"] for candidate in db.get_all_candidates()],
            ["Sam", "Alex"],
        )

        connection = db.get_connection()
        try:
            table_names = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        finally:
            connection.close()

        self.assertTrue(
            {"candidates", "documents", "chunks", "chats", "evaluations"}
            .issubset(table_names)
        )

    def test_candidate_pin_is_hashed_and_can_be_verified(self) -> None:
        candidate_id = db.add_candidate(
            "Alex",
            "Python",
            "Build tools",
            pin="4821",
        )

        connection = db.get_connection()
        try:
            row = connection.execute(
                "SELECT pin FROM candidates WHERE id = ?",
                (candidate_id,),
            ).fetchone()
        finally:
            connection.close()

        self.assertNotEqual(row["pin"], "4821")
        self.assertTrue(db.verify_candidate_pin(candidate_id, "4821"))
        self.assertFalse(db.verify_candidate_pin(candidate_id, "0000"))
        self.assertFalse(db.verify_candidate_pin(-1, "4821"))
        self.assertNotIn("pin", db.get_candidate(candidate_id))

        with self.assertRaises(ValueError):
            db.add_candidate("Invalid", pin="12")

    def test_update_candidate_sets_pin_only_when_one_is_missing(self) -> None:
        legacy_candidate_id = db.add_candidate(
            "Legacy",
            "Python",
            "Build tools",
        )
        pinned_candidate_id = db.add_candidate(
            "Protected",
            "Java",
            "Build services",
            pin="1234",
        )

        self.assertTrue(
            db.update_candidate(
                legacy_candidate_id,
                "Legacy",
                "Python",
                "Build tools",
                pin="4821",
            )
        )
        self.assertTrue(db.verify_candidate_pin(legacy_candidate_id, "4821"))
        self.assertFalse(
            db.update_candidate(
                pinned_candidate_id,
                "Protected",
                "Java",
                "Build services",
                pin="4821",
            )
        )
        self.assertTrue(db.verify_candidate_pin(pinned_candidate_id, "1234"))
        self.assertFalse(db.verify_candidate_pin(pinned_candidate_id, "4821"))

    def test_registered_phone_is_private_and_can_reset_pins(self) -> None:
        candidate_id = db.add_candidate(
            "Alex",
            "Python",
            "Build tools",
            pin="1234",
            phone="+1 555-0100",
        )

        self.assertEqual(db.get_candidate_phone(candidate_id), "15550100")
        self.assertNotIn("phone", db.get_candidate(candidate_id))
        self.assertFalse(
            db.reset_candidate_pin(candidate_id, "555-0199", "4821")
        )
        self.assertTrue(db.verify_candidate_pin(candidate_id, "1234"))
        self.assertTrue(
            db.reset_candidate_pin(candidate_id, "1 (555) 0100", "4821")
        )
        self.assertTrue(db.verify_candidate_pin(candidate_id, "4821"))

        legacy_candidate_id = db.add_candidate(
            "Legacy",
            "Python",
            "Build tools",
            phone="5550101",
        )
        self.assertTrue(
            db.reset_candidate_pin(legacy_candidate_id, "555-0101", "9876")
        )
        self.assertTrue(db.verify_candidate_pin(legacy_candidate_id, "9876"))

    def test_updates_candidate_and_deletes_all_dependent_records(self) -> None:
        candidate_id = db.add_candidate("Alex", "Python", "Build tools")
        other_candidate_id = db.add_candidate("Sam", "Java", "Build services")
        document_id = db.add_document(
            candidate_id,
            "resume.txt",
            "uploads/resume.txt",
        )
        db.add_document_chunks(
            candidate_id,
            document_id,
            "resume.txt",
            ["Candidate evidence."],
        )
        db.save_chat(candidate_id, "Question", "Answer")
        db.save_evaluation(candidate_id, "Report")
        other_document_id = db.add_document(
            other_candidate_id,
            "sam.txt",
            "uploads/sam.txt",
        )
        db.add_chunk(other_candidate_id, "sam.txt", "Sam's evidence.", other_document_id)

        self.assertTrue(
            db.update_candidate(
                candidate_id,
                "Alex Updated",
                "Python, SQL",
                "Build data products",
            )
        )
        self.assertEqual(db.get_candidate(candidate_id)["name"], "Alex Updated")
        self.assertFalse(db.update_candidate(-1, "Missing", "", ""))

        self.assertTrue(db.delete_candidate(candidate_id))
        self.assertIsNone(db.get_candidate(candidate_id))
        self.assertEqual(db.get_documents(candidate_id), [])
        self.assertEqual(db.get_chunks(candidate_id), [])
        self.assertEqual(db.get_chat_history(candidate_id), [])
        self.assertIsNone(db.get_latest_evaluation(candidate_id))
        self.assertFalse(db.delete_candidate(candidate_id))
        self.assertEqual(len(db.get_chunks(other_candidate_id)), 1)

    def test_stores_document_chunks_chats_and_evaluations(self) -> None:
        candidate_id = db.add_candidate("Alex")

        document_id = db.add_document(
            candidate_id, "resume.pdf", "uploads/resume.pdf", "Resume"
        )
        chunk_id = db.add_chunk(
            candidate_id,
            "resume.pdf",
            "Built a search application.",
            document_id,
        )
        chat_id = db.save_chat(
            candidate_id,
            "What projects?",
            "A search application.",
            "resume.pdf",
        )
        evaluation_id = db.save_evaluation(
            candidate_id, "Strong software experience."
        )

        self.assertGreater(document_id, 0)
        self.assertGreater(chunk_id, 0)
        self.assertGreater(chat_id, 0)
        self.assertGreater(evaluation_id, 0)
        self.assertEqual(
            db.get_chunks(candidate_id),
            [
                {
                    "id": chunk_id,
                    "candidate_id": candidate_id,
                    "document_id": document_id,
                    "document_name": "resume.pdf",
                    "chunk_text": "Built a search application.",
                }
            ],
        )
        self.assertEqual(
            db.get_documents(candidate_id),
            [
                {
                    "id": document_id,
                    "candidate_id": candidate_id,
                    "filename": "resume.pdf",
                    "filepath": "uploads/resume.pdf",
                    "category": "Resume",
                    "chunk_count": 1,
                }
            ],
        )

    def test_database_errors_are_reported(self) -> None:
        with self.assertRaises(db.DatabaseError):
            db.add_document(-1, "resume.pdf", "uploads/resume.pdf")

    def test_gets_latest_evaluation_for_selected_candidate(self) -> None:
        first_candidate_id = db.add_candidate("Alex")
        second_candidate_id = db.add_candidate("Sam")
        db.save_evaluation(first_candidate_id, "First report")
        db.save_evaluation(second_candidate_id, "Sam report")
        db.save_evaluation(first_candidate_id, "Latest report")

        self.assertEqual(
            db.get_latest_evaluation(first_candidate_id)["report"],
            "Latest report",
        )
        self.assertIsNone(db.get_latest_evaluation(-1))

    def test_adds_category_column_to_an_existing_database(self) -> None:
        db.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(db.DATABASE_PATH)
        connection.executescript(
            """
            CREATE TABLE candidates (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                skills TEXT,
                goals TEXT
            );
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY,
                candidate_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL
            );
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY,
                candidate_id INTEGER NOT NULL,
                document_name TEXT NOT NULL,
                chunk_text TEXT NOT NULL
            );
            INSERT INTO candidates (id, name) VALUES (1, 'Alex');
            INSERT INTO documents (candidate_id, filename, filepath)
            VALUES (1, 'old.pdf', 'uploads/old.pdf');
            INSERT INTO chunks (candidate_id, document_name, chunk_text)
            VALUES (1, 'old.pdf', 'Previously stored text.');
            """
        )
        connection.commit()
        connection.close()

        documents = db.get_documents(1)

        self.assertEqual(documents[0]["filename"], "old.pdf")
        self.assertIsNone(documents[0]["category"])
        self.assertEqual(db.get_chunks(1)[0]["chunk_text"], "Previously stored text.")
        self.assertIsNone(db.get_chunks(1)[0]["document_id"])
        self.assertFalse(db.verify_candidate_pin(1, "1234"))
        self.assertIsNone(db.get_candidate_phone(1))


if __name__ == "__main__":
    unittest.main()
