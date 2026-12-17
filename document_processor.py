"""Extract, clean, chunk, and store candidate document text."""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

import db


PROJECT_ROOT = Path(__file__).parent
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class DocumentProcessingError(Exception):
    """Raised when a document cannot be read or processed."""


@dataclass
class ProcessingResult:
    """Processing outcome for one uploaded document."""

    document_id: int
    filename: str
    status: str
    chunk_count: int = 0
    message: str = ""


def clean_text(text: str) -> str:
    """Normalize whitespace and remove non-printable control characters."""
    normalized_text = unicodedata.normalize("NFKC", text)
    normalized_text = normalized_text.replace("\r\n", "\n").replace("\r", "\n")
    printable_text = "".join(
        character
        for character in normalized_text
        if character in "\n\t" or character.isprintable()
    )
    printable_text = re.sub(r"[^\S\n]+", " ", printable_text)
    printable_text = re.sub(r" *\n *", "\n", printable_text)
    printable_text = re.sub(r"\n{3,}", "\n\n", printable_text)
    return printable_text.strip()


def extract_text(file_path: str | Path) -> str:
    """Extract and clean text from a supported PDF or UTF-8 TXT file."""
    path = Path(file_path)
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file format '{extension or '(no extension)'}'. "
            "Only PDF and TXT files can be processed."
        )

    try:
        if extension == ".pdf":
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                raise DocumentProcessingError(
                    "Encrypted PDFs are not supported."
                )
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = path.read_text(encoding="utf-8-sig")
    except DocumentProcessingError:
        raise
    except (
        OSError,
        UnicodeError,
        PdfReadError,
        FileNotDecryptedError,
        ValueError,
    ) as error:
        raise DocumentProcessingError(
            f"Could not read '{path.name}': {error}"
        ) from error

    cleaned_text = clean_text(text)
    if not cleaned_text:
        raise DocumentProcessingError(
            f"No readable text was found in '{path.name}'. "
            "The document may be empty, scanned, or image-only."
        )
    return cleaned_text


def split_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into bounded chunks with configurable character overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    cleaned_text = clean_text(text)
    if not cleaned_text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned_text):
        end = min(start + chunk_size, len(cleaned_text))
        if end < len(cleaned_text):
            preferred_boundary = max(
                cleaned_text.rfind(" ", start, end),
                cleaned_text.rfind("\n", start, end),
            )
            minimum_end = start + max(chunk_size // 2, overlap + 1)
            if preferred_boundary > minimum_end:
                end = preferred_boundary

        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned_text):
            break
        start = end - overlap

    return chunks


def _resolve_document_path(filepath: str) -> Path:
    """Resolve stored absolute or project-relative upload paths."""
    path = Path(filepath)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def process_candidate_documents(
    candidate_id: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ProcessingResult]:
    """Process unprocessed documents belonging only to the given candidate."""
    # Validate settings even when there are no documents to process.
    split_into_chunks("", chunk_size, overlap)

    results: list[ProcessingResult] = []
    for document in db.get_documents(candidate_id):
        document_id = document["id"]
        filename = document["filename"]

        try:
            existing_chunks = db.get_document_chunks(candidate_id, document_id)
            if existing_chunks:
                results.append(
                    ProcessingResult(
                        document_id=document_id,
                        filename=filename,
                        status="skipped",
                        chunk_count=len(existing_chunks),
                        message="This document has already been processed.",
                    )
                )
                continue

            text = extract_text(_resolve_document_path(document["filepath"]))
            chunks = split_into_chunks(text, chunk_size, overlap)
            chunk_count = db.add_document_chunks(
                candidate_id,
                document_id,
                filename,
                chunks,
            )
            results.append(
                ProcessingResult(
                    document_id=document_id,
                    filename=filename,
                    status="processed",
                    chunk_count=chunk_count,
                    message="Document processed successfully.",
                )
            )
        except db.DuplicateDocumentProcessingError as error:
            # Another request may have processed this file after our initial
            # duplicate check. Report the duplicate without inserting again.
            existing_chunks = db.get_document_chunks(candidate_id, document_id)
            results.append(
                ProcessingResult(
                    document_id=document_id,
                    filename=filename,
                    status="skipped",
                    chunk_count=len(existing_chunks),
                    message=str(error),
                )
            )
        except (DocumentProcessingError, db.DatabaseError, OSError) as error:
            results.append(
                ProcessingResult(
                    document_id=document_id,
                    filename=filename,
                    status="failed",
                    message=str(error),
                )
            )
    return results
