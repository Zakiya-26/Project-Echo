"""FastAPI routes for Project ECHO."""

import logging
from typing import NoReturn

from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel, ConfigDict, Field, field_validator

import ai
import db
from backend import CandidateNotFoundError, generate_candidate_report, submit_chat_question


LOGGER = logging.getLogger(__name__)
app = FastAPI(
    title="Project ECHO API",
    description="Candidate profile, grounded recruiter chat, and evaluation reports.",
    version="1.0.0",
)


class CandidateResponse(BaseModel):
    """Public candidate profile response."""

    id: int
    name: str
    skills: str | None = None
    goals: str | None = None


class ChatRequest(BaseModel):
    """Candidate and question submitted by a recruiter."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: int = Field(gt=0, description="ID of the candidate to query.")
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="A question about the selected candidate.",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, question: str) -> str:
        """Reject whitespace-only questions and normalize surrounding spaces."""
        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("Question must not be blank.")
        return normalized_question


class EvidenceResponse(BaseModel):
    """Source chunk supporting a generated response."""

    source_id: str
    filename: str
    text: str


class ChatResponse(BaseModel):
    """Answer and its supporting document evidence."""

    answer: str
    evidence: list[EvidenceResponse]


class ReportResponse(BaseModel):
    """Generated evaluation report for a candidate."""

    candidate_id: int
    report: str


class HealthResponse(BaseModel):
    """API health-check response."""

    status: str


def _raise_service_error(error: Exception) -> NoReturn:
    """Translate known service failures into safe HTTP responses."""
    if isinstance(error, CandidateNotFoundError):
        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        ) from error
    if isinstance(error, (ai.AIConfigurationError, ai.AIServiceError)):
        raise HTTPException(
            status_code=503,
            detail="AI service is currently unavailable.",
        ) from error
    if isinstance(error, db.DatabaseError):
        LOGGER.error("Database operation failed: %s", error)
        raise HTTPException(
            status_code=500,
            detail="A database error occurred.",
        ) from error
    if isinstance(error, ValueError):
        raise HTTPException(
            status_code=422,
            detail="The request could not be processed.",
        ) from error
    raise error


@app.get(
    "/candidate/{id}",
    response_model=CandidateResponse,
    summary="Get candidate details",
)
def get_candidate(
    id: int = Path(gt=0, description="Positive candidate ID."),
) -> CandidateResponse:
    """Return a candidate profile or a 404 response when it does not exist."""
    try:
        candidate = db.get_candidate(id)
    except db.DatabaseError as error:
        _raise_service_error(error)

    if candidate is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return CandidateResponse(**candidate)


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask the candidate digital twin",
)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using only the selected candidate's retrieved context."""
    try:
        response = submit_chat_question(request.candidate_id, request.question)
    except (
        CandidateNotFoundError,
        ai.AIConfigurationError,
        ai.AIServiceError,
        db.DatabaseError,
        ValueError,
    ) as error:
        _raise_service_error(error)

    return ChatResponse(
        answer=response.answer,
        evidence=[
            EvidenceResponse(
                source_id=evidence.source_id,
                filename=evidence.filename,
                text=evidence.chunk_text,
            )
            for evidence in response.evidence
        ],
    )


@app.post(
    "/report/{id}",
    response_model=ReportResponse,
    summary="Generate a candidate evaluation report",
)
def report(
    id: int = Path(gt=0, description="Positive candidate ID."),
) -> ReportResponse:
    """Generate and return a saved, evidence-based candidate report."""
    try:
        generated_report = generate_candidate_report(id)
    except (
        CandidateNotFoundError,
        ai.AIConfigurationError,
        ai.AIServiceError,
        db.DatabaseError,
        ValueError,
    ) as error:
        _raise_service_error(error)

    return ReportResponse(candidate_id=id, report=generated_report)


@app.get("/health", response_model=HealthResponse, summary="API health check")
def health_check() -> HealthResponse:
    """Report that the API process is running."""
    return HealthResponse(status="ok")
