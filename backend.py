"""Application workflows shared by the frontend and API."""

import json
from typing import Callable

import ai
import db
import rag


class CandidateNotFoundError(Exception):
    """Raised when a requested candidate does not exist."""


def submit_chat_question(
    candidate_id: int,
    question: str,
    on_retry: Callable[[int], None] | None = None,
) -> ai.CandidateAnswer:
    """Retrieve evidence, generate a grounded answer, and persist the exchange."""
    candidate = db.get_candidate(candidate_id)
    if candidate is None:
        raise CandidateNotFoundError(
            f"No candidate exists with ID {candidate_id}."
        )

    retrieved_chunks = rag.retrieve_relevant_chunks(candidate_id, question)
    if candidate["skills"] or candidate["goals"]:
        if on_retry is None:
            response = ai.answer_question(
                candidate_id,
                question,
                retrieved_chunks,
                candidate_profile=candidate,
            )
        else:
            response = ai.answer_question(
                candidate_id,
                question,
                retrieved_chunks,
                on_retry=on_retry,
                candidate_profile=candidate,
            )
    elif on_retry is None:
        response = ai.answer_question(candidate_id, question, retrieved_chunks)
    else:
        response = ai.answer_question(
            candidate_id,
            question,
            retrieved_chunks,
            on_retry=on_retry,
        )
    source_data = [
        {
            "source_id": evidence.source_id,
            "filename": evidence.filename,
            "chunk_text": evidence.chunk_text,
        }
        for evidence in response.evidence
    ]
    db.save_chat(
        candidate_id,
        question,
        response.answer,
        json.dumps(source_data, ensure_ascii=False),
    )
    return response


def generate_candidate_report(candidate_id: int) -> str:
    """Generate, save, and return a candidate's evidence-based report."""
    candidate = db.get_candidate(candidate_id)
    if candidate is None:
        raise CandidateNotFoundError(
            f"No candidate exists with ID {candidate_id}."
        )

    retrieved_chunks = rag.retrieve_relevant_chunks(
        candidate_id,
        "Tell me everything about this candidate",
        top_k=10,
    )
    generated_sections = ai.generate_evaluation_sections(
        candidate,
        retrieved_chunks,
    )

    evidence_lines = ["7. Supporting Evidence"]
    profile_evidence = []
    if candidate["name"]:
        profile_evidence.append(f"- [Profile] Candidate name: {candidate['name']}")
    if candidate["skills"]:
        profile_evidence.append(
            f"- [Profile] Candidate-provided technical skills: {candidate['skills']}"
        )
    if candidate["goals"]:
        profile_evidence.append(
            f"- [Profile] Candidate-provided career goals: {candidate['goals']}"
        )
    evidence_lines.extend(profile_evidence)

    if retrieved_chunks:
        for index, chunk in enumerate(retrieved_chunks, start=1):
            evidence_lines.append(
                f"- [{index}] {chunk.source_filename}: {chunk.chunk_text}"
            )
    elif not profile_evidence:
        evidence_lines.append("- Not documented in provided information.")

    report = "\n\n".join(
        (
            "CANDIDATE EVALUATION REPORT",
            f"1. Candidate Name\n{candidate['name']}",
            generated_sections.strip(),
            "\n".join(evidence_lines),
        )
    )
    db.save_evaluation(candidate_id, report)
    return report
