"""SQLite database helpers for Project ECHO."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator


DATABASE_PATH = Path(__file__).parent / "data" / "echo.db"


class DatabaseError(Exception):
    """Raised when a Project ECHO database operation fails."""


_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    skills TEXT,
    goals TEXT
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL,
    category TEXT,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    document_id INTEGER,
    document_name TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id),
    FOREIGN KEY (document_id) REFERENCES documents (id)
);

CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    source TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    report TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (candidate_id) REFERENCES candidates (id)
);
"""


def get_connection() -> sqlite3.Connection:
    """Open the database, creating its directory and tables when necessary."""
    connection = None
    try:
        DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(DATABASE_PATH)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(_CREATE_TABLES_SQL)
        document_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(documents)")
        }
        if "category" not in document_columns:
            connection.execute("ALTER TABLE documents ADD COLUMN category TEXT")
        chunk_columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(chunks)")
        }
        if "document_id" not in chunk_columns:
            connection.execute("ALTER TABLE chunks ADD COLUMN document_id INTEGER")
        return connection
    except (OSError, sqlite3.Error) as error:
        if connection is not None:
            connection.close()
        raise DatabaseError(f"Could not open the database: {error}") from error


@contextmanager
def _managed_connection() -> Generator[sqlite3.Connection, None, None]:
    """Commit successful operations and always close their connection."""
    connection = get_connection()
    try:
        yield connection
        connection.commit()
    except sqlite3.Error as error:
        connection.rollback()
        raise DatabaseError(f"Database operation failed: {error}") from error
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def add_candidate(name: str, skills: str = "", goals: str = "") -> int:
    """Insert a candidate and return the new candidate ID."""
    with _managed_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO candidates (name, skills, goals) VALUES (?, ?, ?)",
            (name, skills, goals),
        )
        return cursor.lastrowid


def get_candidate(candidate_id: int) -> dict | None:
    """Return a candidate as a dictionary, or None if the ID does not exist."""
    with _managed_connection() as connection:
        row = connection.execute(
            "SELECT id, name, skills, goals FROM candidates WHERE id = ?",
            (candidate_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_all_candidates() -> list[dict]:
    """Return all candidates, newest first."""
    with _managed_connection() as connection:
        rows = connection.execute(
            "SELECT id, name, skills, goals FROM candidates ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def add_document(
    candidate_id: int,
    filename: str,
    filepath: str,
    category: str | None = None,
) -> int:
    """Save uploaded document details and return the new document ID."""
    with _managed_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO documents (candidate_id, filename, filepath, category)
            VALUES (?, ?, ?, ?)
            """,
            (candidate_id, filename, filepath, category),
        )
        return cursor.lastrowid


def get_documents(candidate_id: int) -> list[dict]:
    """Return a candidate's uploaded document records, newest first."""
    with _managed_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                documents.id,
                documents.candidate_id,
                documents.filename,
                documents.filepath,
                documents.category,
                (
                    SELECT COUNT(*)
                    FROM chunks
                    WHERE chunks.document_id = documents.id
                      AND chunks.candidate_id = documents.candidate_id
                ) AS chunk_count
            FROM documents
            WHERE documents.candidate_id = ?
            ORDER BY documents.id DESC
            """,
            (candidate_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def add_chunk(
    candidate_id: int,
    document_name: str,
    chunk_text: str,
    document_id: int | None = None,
) -> int:
    """Save one extracted document chunk and return its ID."""
    with _managed_connection() as connection:
        if document_id is not None:
            document = connection.execute(
                """
                SELECT id
                FROM documents
                WHERE id = ? AND candidate_id = ?
                """,
                (document_id, candidate_id),
            ).fetchone()
            if document is None:
                raise DatabaseError(
                    "The document does not belong to the specified candidate."
                )
        cursor = connection.execute(
            """
            INSERT INTO chunks (
                candidate_id,
                document_id,
                document_name,
                chunk_text
            )
            VALUES (?, ?, ?, ?)
            """,
            (candidate_id, document_id, document_name, chunk_text),
        )
        return cursor.lastrowid


class DuplicateDocumentProcessingError(DatabaseError):
    """Raised when chunks already exist for the document."""


def get_document_chunks(candidate_id: int, document_id: int) -> list[dict]:
    """Return chunks belonging to one candidate document."""
    with _managed_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, candidate_id, document_id, document_name, chunk_text
            FROM chunks
            WHERE candidate_id = ? AND document_id = ?
            ORDER BY id
            """,
            (candidate_id, document_id),
        ).fetchall()
        return [dict(row) for row in rows]


def add_document_chunks(
    candidate_id: int,
    document_id: int,
    document_name: str,
    chunk_texts: list[str],
) -> int:
    """Atomically save chunks for a document, rejecting duplicates."""
    if not chunk_texts:
        raise ValueError("At least one text chunk is required.")

    with _managed_connection() as connection:
        # Serialize processing attempts so concurrent requests cannot insert
        # the same document's chunks at the same time.
        connection.execute("BEGIN IMMEDIATE")
        document = connection.execute(
            """
            SELECT id
            FROM documents
            WHERE id = ? AND candidate_id = ?
            """,
            (document_id, candidate_id),
        ).fetchone()
        if document is None:
            raise DatabaseError(
                "The document does not belong to the specified candidate."
            )

        existing_chunk = connection.execute(
            """
            SELECT id
            FROM chunks
            WHERE candidate_id = ? AND document_id = ?
            LIMIT 1
            """,
            (candidate_id, document_id),
        ).fetchone()
        if existing_chunk is not None:
            raise DuplicateDocumentProcessingError(
                "This document has already been processed."
            )

        connection.executemany(
            """
            INSERT INTO chunks (
                candidate_id,
                document_id,
                document_name,
                chunk_text
            )
            VALUES (?, ?, ?, ?)
            """,
            [
                (candidate_id, document_id, document_name, chunk_text)
                for chunk_text in chunk_texts
            ],
        )
        return len(chunk_texts)


def get_chunks(candidate_id: int) -> list[dict]:
    """Return all stored text chunks for a candidate, in insertion order."""
    with _managed_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, candidate_id, document_id, document_name, chunk_text
            FROM chunks
            WHERE candidate_id = ?
            ORDER BY id
            """,
            (candidate_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def save_chat(
    candidate_id: int,
    question: str,
    answer: str,
    source: str = "",
) -> int:
    """Save a chat exchange and return its ID."""
    with _managed_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO chats (candidate_id, question, answer, source)
            VALUES (?, ?, ?, ?)
            """,
            (candidate_id, question, answer, source),
        )
        return cursor.lastrowid


def get_chat_history(candidate_id: int) -> list[dict]:
    """Return saved chat exchanges for a candidate, oldest first."""
    with _managed_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, candidate_id, question, answer, source, created_at
            FROM chats
            WHERE candidate_id = ?
            ORDER BY id
            """,
            (candidate_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def clear_chat_history(candidate_id: int) -> int:
    """Delete chat exchanges for one candidate and return the deleted count."""
    with _managed_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM chats WHERE candidate_id = ?",
            (candidate_id,),
        )
        return cursor.rowcount


def save_evaluation(candidate_id: int, report: str) -> int:
    """Save a candidate evaluation report and return its ID."""
    with _managed_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO evaluations (candidate_id, report)
            VALUES (?, ?)
            """,
            (candidate_id, report),
        )
        return cursor.lastrowid


def get_latest_evaluation(candidate_id: int) -> dict | None:
    """Return the most recently saved evaluation for one candidate."""
    with _managed_connection() as connection:
        row = connection.execute(
            """
            SELECT id, candidate_id, report, created_at
            FROM evaluations
            WHERE candidate_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (candidate_id,),
        ).fetchone()
        return dict(row) if row is not None else None
