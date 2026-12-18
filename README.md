# Project ECHO - AI-Powered Candidate Digital Twin

Project ECHO is a college project that helps recruiters review candidate
profiles and documents through a simple dashboard. It extracts text from
uploaded PDF and TXT files, retrieves candidate-specific information, and
uses Google's Gemini API to answer questions with supporting evidence.

The project also provides candidate evaluation reports and a REST API. See the
[Software Requirements Specification](docs/SRS.md) for the original project
requirements.

## 1. Project introduction

Recruiters often review multiple resumes, portfolios, certificates, and
project descriptions to understand a candidate's experience. Project ECHO
brings candidate profiles and uploaded documents into one local application.
Recruiters can ask questions in natural language and inspect the source
evidence used for answers.

## 2. Problem statement

Candidate information is commonly spread across documents and profile notes.
Manually searching each file takes time and makes it harder to compare
information or verify where a claim came from. A general-purpose chatbot can
also return information that is not present in the candidate's documents.

Project ECHO addresses these challenges by organizing candidate data,
searching only the selected candidate's information, and displaying source
evidence with AI-generated answers.

## 3. Project objectives

- Register and manage candidate profiles.
- Upload and organize candidate documents.
- Extract, clean, and divide document text into retrievable chunks.
- Retrieve relevant information without crossing candidate boundaries.
- Generate concise, context-grounded answers with evidence.
- Create and save structured candidate evaluation reports.
- Provide the same core workflows through a REST API.

## 4. Key features

- Streamlit dashboard, candidate registration, and candidate directory.
- PDF and TXT uploads, categorized as Resume, Portfolio, Certificates, or
  Project Documents.
- Document validation, processing status, duplicate-processing protection,
  and configurable chunk size and overlap.
- Candidate-scoped information retrieval and recruiter chat.
- Evidence display with source filenames and excerpts.
- Saved chat history and a Clear Chat action for the selected candidate.
- Structured evaluation reports with downloadable output.
- FastAPI endpoints with request validation and safe error responses.
- SQLite persistence created automatically when the application first uses it.

Each uploaded file is limited to 5 MiB. PDF extraction works with text-based
PDFs; image-only or scanned PDFs may not contain extractable text.

## 5. Technology stack

| Technology | Use |
| --- | --- |
| Python 3.11+ | Application and workflow logic |
| Streamlit | Recruiter and administrator dashboard |
| FastAPI and Pydantic | REST API and request/response validation |
| SQLite | Local candidate, document, chunk, chat, and report storage |
| pypdf | PDF text extraction |
| Google Gemini API | Context-grounded answers and evaluation sections |
| OpenAI Python client | Gemini's OpenAI-compatible API interface |
| python-dotenv | Loading local environment configuration |

## 6. System architecture

The Streamlit interface and FastAPI routes share the same backend workflows.
Document processing writes candidate-linked chunks to SQLite. The RAG module
retrieves candidate-scoped chunks, and the AI module sends only the selected
candidate's available evidence and profile fields to Gemini.

```mermaid
flowchart LR
    Recruiter --> UI[Streamlit dashboard]
    Client[API client] --> API[FastAPI]
    UI --> Backend[Shared backend workflows]
    API --> Backend
    Backend --> DB[(SQLite)]
    Backend --> RAG[Candidate-scoped retrieval]
    Processor[PDF/TXT document processor] --> DB
    RAG --> DB
    Backend --> AI[Grounded AI module]
    AI --> Gemini[Gemini OpenAI-compatible API]
    Gemini --> AI
    AI --> Backend
    Backend --> UI
    Backend --> API
```

## 7. Folder structure

```text
Project_Echo/
├── app.py                       # Streamlit pages and dashboard
├── backend.py                   # Shared chat and report workflows
├── db.py                        # SQLite schema and database operations
├── document_processor.py        # PDF/TXT extraction, cleaning, and chunking
├── rag.py                       # Candidate-scoped lexical retrieval
├── ai.py                        # Gemini integration and grounded prompts
├── api.py                       # FastAPI application and endpoints
├── requirements.txt             # Python dependencies
├── .env                         # Local Gemini configuration (not committed)
├── .gitignore                   # Excludes local secrets and generated data
├── README.md                    # Project documentation
├── data/
│   └── echo.db                  # Created automatically when first used
├── uploads/
│   └── <candidate_id>/          # Uploaded candidate files
├── docs/
│   ├── SRS.md                   # Software Requirements Specification
│   └── SRS.pdf                  # SRS document
└── tests/                       # Unit, integration, and Streamlit tests
```

The SQLite database and uploaded files are local application data. They are
excluded from Git by `.gitignore`.

## 8. Functional requirements

| ID | Requirement | Project behavior |
| --- | --- | --- |
| FR-1 | Candidate registration | Saves name, technical skills, and career goals. |
| FR-2 | Document upload | Supports categorized PDF/TXT documents for a selected candidate. |
| FR-3 | Document processing | Extracts and cleans text, chunks it, and stores candidate-linked chunks. |
| FR-4 | Information retrieval | Ranks document chunks for a question within the selected candidate. |
| FR-5 | AI question answering | Uses retrieved evidence and available profile fields as Gemini context. |
| FR-6 | Evidence display | Shows evidence identifiers, source names, and excerpt text. |
| FR-7 | Candidate evaluation | Generates and saves a structured evaluation report. |
| FR-8 | Candidate retrieval | Retrieves profile data from SQLite by candidate ID. |
| FR-9 | REST API | Exposes candidate, chat, report, and health-check routes. |
| FR-10 | Error handling | Validates input and displays/maps failures without exposing provider internals. |

## 9. Database design

The database is created automatically at `data/echo.db`. Tables are created
when missing, and compatible older databases receive the required schema
migrations.

| Table | Main columns | Purpose |
| --- | --- | --- |
| `candidates` | `id`, `name`, `skills`, `goals` | Candidate profile details |
| `documents` | `id`, `candidate_id`, `filename`, `filepath`, `category` | Uploaded file metadata |
| `chunks` | `id`, `candidate_id`, `document_id`, `document_name`, `chunk_text` | Extracted searchable text |
| `chats` | `id`, `candidate_id`, `question`, `answer`, `source`, `created_at` | Saved recruiter conversations and evidence |
| `evaluations` | `id`, `candidate_id`, `report`, `created_at` | Generated candidate reports |

Documents, chunks, chats, and evaluations are associated with a candidate.
Database queries use parameters rather than building SQL from user input.

## 10. RAG workflow

Project ECHO uses a lightweight lexical retrieval method; it does not require
an embedding model or vector database.

1. The recruiter selects a candidate and asks a question.
2. The retriever loads only that candidate's stored chunks.
3. It normalizes common plural forms and ranks matching chunks using TF-IDF
   weights and cosine similarity.
4. It returns up to five chunks by default, together with source filenames
   and relevance scores.
5. Broad questions and questions without a lexical match fall back to up to
   five chunks from the same candidate so Gemini can inspect available data.
6. Available candidate-entered skills and career goals are separately labeled
   as **Candidate profile** evidence.
7. The AI module receives the question and supplied evidence. The response and
   evidence are displayed and the exchange is saved to SQLite.

The selected candidate ID is used during retrieval and checked before AI
generation to prevent mixing candidate data.

## 11. Gemini API integration

`ai.py` uses Google's OpenAI-compatible Gemini endpoint through the OpenAI
Python client. It loads the API key from `.env`, supplies a system prompt that
restricts answers to the provided context, and asks the model to cite evidence.
If there is no document or profile evidence, the application returns a
plain-language unavailable-information response without calling Gemini.

Temporary Gemini failures are logged and retried with bounded timeouts and
fallback models. API-key and provider failures are converted to application
errors that the Streamlit UI and FastAPI can handle safely.

The Gemini integration sends candidate information to Google's API. Use only
data you are authorized to process, and do not commit API keys or candidate
documents to the repository.

## 12. Installation

Requirements: Python 3.11 or newer and internet access to install packages.
Run these commands from the project root in Windows PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, call the virtual environment's
Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 13. Environment configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace the placeholder with a valid Gemini API key. `GEMINI_MODEL` is
optional; the application also has a default model and configured fallbacks.
The `.env` file is listed in `.gitignore` and must not be committed.

## 14. Run Streamlit

From the project root, activate the virtual environment and run:

```powershell
streamlit run app.py
```

Open <http://localhost:8501>. Use the sidebar to open Dashboard / Home,
Candidate Registration, Candidate Directory, Document Upload, Recruiter AI
Chat, or Candidate Evaluation Report.

Typical workflow:

1. Register a candidate with their name, skills, and career goals.
2. Upload PDF/TXT documents for that candidate.
3. Process the documents and confirm their processing status.
4. Ask a candidate-specific question in Recruiter AI Chat and review its
   supporting evidence.
5. Generate and review the candidate evaluation report.

## 15. Run FastAPI

Open a second terminal at the project root, activate the same virtual
environment, and run:

```powershell
uvicorn api:app --reload
```

The API is available at <http://127.0.0.1:8000>. Interactive documentation
is available at <http://127.0.0.1:8000/docs>.

## 16. API endpoint documentation

### `GET /candidate/{id}`

Returns the profile for a registered candidate.

**Example response:**

```json
{
  "id": 1,
  "name": "Alex Morgan",
  "skills": "Python, SQL",
  "goals": "Build data products"
}
```

### `POST /chat`

Retrieves evidence for the selected candidate, generates an answer, and saves
the chat exchange.

**Request:**

```json
{
  "candidate_id": 1,
  "question": "What projects has this candidate completed?"
}
```

**Example response:**

```json
{
  "answer": "The candidate completed a Python analytics dashboard [1].",
  "evidence": [
    {
      "source_id": "[1]",
      "filename": "portfolio.txt",
      "text": "Completed a Python analytics dashboard project."
    }
  ]
}
```

### `POST /report/{id}`

Generates, saves, and returns an evaluation report for a candidate.

**Example response:**

```json
{
  "candidate_id": 1,
  "report": "CANDIDATE EVALUATION REPORT\n..."
}
```

### `GET /health`

Returns `{"status": "ok"}` when the API process is running.

Invalid input returns HTTP 422, an unknown candidate returns HTTP 404, an
unavailable AI service returns HTTP 503, and a database failure returns HTTP
500. Use Swagger UI at `/docs` to try the endpoints interactively.

## 17. Testing instructions

Run the full test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

Or use the virtual environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use temporary databases and files. Gemini calls are mocked, so the suite
does not require a live API key or send test data to Gemini. Coverage includes
database creation and migrations, candidate registration and isolation,
Streamlit navigation and form/upload flows, PDF/TXT extraction, chunking,
retrieval, grounded chat and evidence, report persistence, API responses, and
error handling.

To check Python syntax separately:

```powershell
python -m py_compile app.py backend.py db.py document_processor.py rag.py ai.py api.py
```

## 18. Future enhancements

- Add OCR support for scanned and image-only PDFs.
- Evaluate embedding-based retrieval for larger document collections.
- Add authentication, recruiter/admin roles, and access controls.
- Add document deletion, candidate editing, and retention controls.
- Add background processing for large uploads.
- Add deployment configuration, monitoring, and database backup tools.
- Add optional live Gemini integration tests in a controlled environment.

---

Project ECHO is an educational prototype. Review privacy, security, and
deployment requirements before using it with real candidate information.
