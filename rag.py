"""Candidate-scoped lexical retrieval for Project ECHO."""

import math
import re
from collections import Counter
from dataclasses import dataclass

import db


_TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "about",
    "as",
    "at",
    "be",
    "by",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with source and lexical relevance score."""

    chunk_id: int
    candidate_id: int
    document_id: int | None
    source_filename: str
    chunk_text: str
    score: float


def _tokenize(text: str) -> list[str]:
    """Return normalized singular word forms, ignoring common question words."""
    tokens = _TOKEN_PATTERN.findall(text.casefold())
    return [
        normalized
        for token in tokens
        if (normalized := _normalize_token(token)) not in _STOP_WORDS
    ]


def _normalize_token(token: str) -> str:
    """Normalize common English plurals to their singular form."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(
        ("ss", "us", "is")
    ):
        return token[:-1]
    return token


def _is_broad_question(question: str) -> bool:
    """Recognize requests for a general candidate overview."""
    normalized_question = question.casefold()
    broad_phrases = (
        r"\beverything\b",
        r"\bsummari[sz]e\b",
        r"\bsummary\b",
        r"\boverview\b",
        r"\bprofile\b",
        r"\babout\s+(?:this\s+)?candidate\b",
        r"\ball\s+about\s+(?:this\s+)?candidate\b",
    )
    return any(re.search(phrase, normalized_question) for phrase in broad_phrases)


def _term_weights(
    tokens: list[str],
    inverse_document_frequency: dict[str, float],
) -> dict[str, float]:
    """Calculate log-scaled TF-IDF weights for a token sequence."""
    counts = Counter(tokens)
    return {
        term: (1 + math.log(count)) * inverse_document_frequency[term]
        for term, count in counts.items()
        if term in inverse_document_frequency
    }


def _cosine_similarity(
    left: dict[str, float],
    right: dict[str, float],
) -> float:
    """Return cosine similarity for two sparse term-weight dictionaries."""
    dot_product = sum(
        weight * right.get(term, 0.0)
        for term, weight in left.items()
    )
    left_length = math.sqrt(sum(weight * weight for weight in left.values()))
    right_length = math.sqrt(sum(weight * weight for weight in right.values()))
    if not left_length or not right_length:
        return 0.0
    return dot_product / (left_length * right_length)


def retrieve_relevant_chunks(
    candidate_id: int,
    question: str,
    top_k: int = 5,
    min_score: float = 0.2,
) -> list[RetrievedChunk]:
    """Rank the selected candidate's chunks against a recruiter question.

    A simple TF-IDF cosine score is used instead of embeddings. Broad questions
    and queries with no keyword matches return up to five chunks for this
    candidate so the answer model can summarize or inspect the available data.
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between zero and one.")

    chunks = db.get_chunks(candidate_id)
    if not chunks:
        return []

    if _is_broad_question(question):
        return [
            RetrievedChunk(
                chunk_id=chunk["id"],
                candidate_id=chunk["candidate_id"],
                document_id=chunk["document_id"],
                source_filename=chunk["document_name"],
                chunk_text=chunk["chunk_text"],
                score=0.0,
            )
            for chunk in chunks[:top_k]
        ]

    question_tokens = _tokenize(question)

    tokenized_chunks = [_tokenize(chunk["chunk_text"]) for chunk in chunks]
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized_chunks:
        document_frequency.update(set(tokens))

    document_count = len(tokenized_chunks)
    inverse_document_frequency = {
        term: math.log((document_count + 1) / (frequency + 1)) + 1
        for term, frequency in document_frequency.items()
    }
    question_weights = _term_weights(question_tokens, inverse_document_frequency)

    scored_chunks: list[tuple[float, int, dict]] = []
    if question_weights:
        for index, (chunk, tokens) in enumerate(zip(chunks, tokenized_chunks)):
            chunk_weights = _term_weights(tokens, inverse_document_frequency)
            score = _cosine_similarity(question_weights, chunk_weights)
            if score > 0 and score >= min_score:
                scored_chunks.append((score, index, chunk))

    scored_chunks.sort(key=lambda result: (-result[0], result[1]))
    if not scored_chunks:
        return [
            RetrievedChunk(
                chunk_id=chunk["id"],
                candidate_id=chunk["candidate_id"],
                document_id=chunk["document_id"],
                source_filename=chunk["document_name"],
                chunk_text=chunk["chunk_text"],
                score=0.0,
            )
            for chunk in chunks[:top_k]
        ]

    return [
        RetrievedChunk(
            chunk_id=chunk["id"],
            candidate_id=chunk["candidate_id"],
            document_id=chunk["document_id"],
            source_filename=chunk["document_name"],
            chunk_text=chunk["chunk_text"],
            score=score,
        )
        for score, _, chunk in scored_chunks[:top_k]
    ]
