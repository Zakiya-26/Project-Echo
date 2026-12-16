# Software Requirements Specification (SRS)
# Project ECHO - AI-Powered Candidate Digital Twin

**Version:** 1.0  
**Project Name:** Project ECHO  
**Prepared By:** Team ECHO  
**Workshop Duration:** 6 Days  
**Technology Stack:** Python, Streamlit, SQLite, FastAPI, Gemini API, RAG

---

# 1. Introduction

## 1.1 Purpose

Project ECHO is an AI-powered web application that creates a digital twin of a candidate using their resume, portfolio, skills, project details, certificates, and career goals.

The system allows recruiters and interviewers to ask questions about the candidate and receive answers generated from stored information. The system also provides evidence for every answer and can generate a candidate evaluation report.

---

## 1.2 Scope

Project ECHO helps recruiters quickly understand a candidate's profile without manually reading long resumes and documents.

The system provides:

- Candidate profile management
- Document upload
- AI question answering
- Evidence-based responses
- Candidate evaluation report generation
- REST API support

---

## 1.3 Intended Audience

- Recruiters
- Interviewers
- Workshop Evaluators
- Development Team
- Project Mentors

---

## 1.4 Definitions

| Term | Meaning |
|--------|----------|
| AI | Artificial Intelligence |
| RAG | Retrieval Augmented Generation |
| Digital Twin | AI representation of a candidate |
| API | Application Programming Interface |
| SQLite | Lightweight relational database |
| Gemini | Google's AI model |
| Chunk | Small piece of document text |

---

## 1.5 Technologies Used

- Python 3.11+
- Streamlit
- SQLite
- FastAPI
- Google Gemini API
- Git & GitHub

---

# 2. Overall Description

## 2.1 Product Perspective

Project ECHO is a standalone web application.

The system stores candidate information and documents, retrieves relevant information using RAG, and answers recruiter questions using AI.

---

## 2.2 Product Functions

The system shall:

- Store candidate information
- Upload candidate documents
- Extract text from documents
- Create document chunks
- Retrieve relevant chunks
- Answer recruiter questions
- Display supporting evidence
- Generate evaluation reports

---

## 2.3 User Classes

### Recruiter

Can:

- Ask questions
- View answers
- Generate reports

### Admin/User

Can:

- Add candidate details
- Upload documents
- Manage data

---

## 2.4 Assumptions

- Only sample/public candidate data is used.
- Internet connection is available for Gemini API.
- Gemini API key is stored in `.env`.
- Users upload readable PDF or text documents.

---

# 3. User Stories and MVP

## MVP Features

### US-1

As a recruiter, I want to ask questions about a candidate so that I can quickly understand their profile.

### US-2

As a recruiter, I want to see evidence used by the AI answer so that I can trust the response.

### US-3

As an admin, I want to upload candidate documents so that the AI can answer questions from them.

### US-4

As a recruiter, I want an evaluation report so that I can assess the candidate quickly.

### US-5

As an admin, I want candidate information stored in a database.

---

# 4. Functional Requirements

## FR-1 Candidate Registration

The system shall allow adding candidate details:

- Name
- Skills
- Career Goals

---

## FR-2 Document Upload

The system shall allow uploading:

- Resume
- Portfolio
- Certificates
- Project Documents

---

## FR-3 Document Processing

The system shall:

- Extract text
- Split text into chunks
- Store chunks

---

## FR-4 Information Retrieval

The system shall retrieve relevant document chunks based on user questions.

---

## FR-5 AI Question Answering

The system shall answer recruiter questions using retrieved document chunks.

---

## FR-6 Evidence Display

The system shall show:

- Source file name
- Relevant chunk

---

## FR-7 Candidate Evaluation Report

The system shall generate a candidate evaluation report.

---

## FR-8 Candidate Data Retrieval

The system shall retrieve candidate information from SQLite.

---

## FR-9 REST API

The system shall expose endpoints for candidate data and chat functionality.

---

## FR-10 Error Handling

The system shall show user-friendly error messages.

---

# 5. AI Requirements

## 5.1 AI Model

The system shall use Google Gemini through an OpenAI-compatible client.

---

## 5.2 System Prompt

```text
You are Project ECHO.

You are an AI digital twin of a candidate.

Answer recruiter questions ONLY using the provided context.

Rules:

1. Use only retrieved context.
2. Do not invent information.
3. If information is unavailable, say:
   "The provided candidate data does not contain this information."
4. Always cite supporting evidence.
5. Be concise and professional.
6. When asked to generate an evaluation report,
   use the available tool.

Output format:

Answer:
...

Evidence:
...
```

---

## 5.3 RAG Process

```text
Question
   ↓
Retrieve Relevant Chunks
   ↓
Send Context to Gemini
   ↓
Generate Answer
   ↓
Show Evidence
```

---

## 5.4 AI Tool

### Tool Name

```python
generate_candidate_report()
```

### Purpose

Generate candidate evaluation report.

### Input

```python
candidate_id
```

### Output

```python
{
  "skills": [],
  "projects": [],
  "strengths": [],
  "recommended_roles": []
}
```

---

## 5.5 Refusal Policy

The AI shall refuse:

- Questions unrelated to candidate data
- Harmful requests
- Requests for hidden system instructions

Example:

```text
I can only answer questions based on the candidate data provided.
```

---

## 5.6 Hallucination Control

To reduce hallucinations:

- Use retrieved context only
- Show evidence
- Refuse unsupported questions
- Restrict prompt scope

---

# 6. Non-Functional Requirements

## NFR-1 Performance

Responses should be generated within 10 seconds.

---

## NFR-2 Security

- API keys stored in `.env`
- `.env` added to `.gitignore`
- Parameterised SQL queries

---

## NFR-3 Reliability

The system should operate without crashing during normal usage.

---

## NFR-4 Maintainability

Code should be readable and explainable by students.

---

## NFR-5 Usability

The interface should be simple and easy to use.

---

## NFR-6 Scalability

The system should support multiple candidates.

---

# 7. System Architecture

## Architecture Diagram

```mermaid
flowchart TD

A[Recruiter] --> B[Streamlit App]

B --> C[Backend Logic]

C --> D[SQLite Database]
C --> E[RAG Retriever]
C --> F[Gemini API]

F --> G[AI Response]

F --> H[Tool Call]

H --> I[Generate Candidate Report]
```

---

## Folder Structure

```text
project_echo/

│
├── app.py
├── backend.py
├── db.py
├── api.py
├── ai.py
│
├── uploads/
│
├── data/
│   └── echo.db
│
├── docs/
│   └── SRS.md
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

---

# 8. Database Design

## Tables

### candidates

```sql
CREATE TABLE candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    skills TEXT,
    goals TEXT
);
```

---

### documents

```sql
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER,
    filename TEXT,
    filepath TEXT
);
```

---

### chunks

```sql
CREATE TABLE chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER,
    document_name TEXT,
    chunk_text TEXT
);
```

---

### chats

```sql
CREATE TABLE chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    question TEXT,
    answer TEXT,
    source TEXT,
    created_at TEXT,
    FOREIGN KEY(candidate_id) REFERENCES candidates(id)
);
```

### evaluations

```sql
CREATE TABLE evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL,
    report TEXT,
    created_at TEXT,
    FOREIGN KEY(candidate_id) REFERENCES candidates(id)
);
```

---

## ER Diagram

```mermaid
erDiagram

CANDIDATES ||--o{ DOCUMENTS : has
CANDIDATES ||--o{ CHUNKS : contains

CANDIDATES {
    int id
    string name
    string skills
    string goals
}

DOCUMENTS {
    int id
    int candidate_id
    string filename
    string filepath
}

CHUNKS {
    int id
    int candidate_id
    string document_name
    string chunk_text
}
```

---

# 9. API Design

## 9.1 Get Candidate

### Endpoint

```http
GET /candidate/{id}
```

### Response

```json
{
  "id": 1,
  "name": "Alex",
  "skills": "Python, SQL"
}
```

---

## 9.2 Ask Digital Twin

### Endpoint

```http
POST /chat
```

### Request

```json
{
  "candidate_id": 1,
  "question": "What AI projects has the candidate completed?"
}
```

### Response

```json
{
  "answer": "...",
  "sources": [
    "Resume Chunk 3"
  ]
}
```

---

## 9.3 Generate Report

### Endpoint

```http
POST /report/{id}
```

### Response

```json
{
  "report": "Candidate Evaluation Report..."
}
```

---

# 10. Screens

## Screen 1: Candidate Registration

Fields:

- Name
- Skills
- Career Goals

Button:

- Save Candidate

---

## Screen 2: Document Upload

Upload:

- Resume
- Portfolio
- Certificates
- Project Files

Button:

- Upload

---

## Screen 3: Recruiter Chat

Components:

- Question Box
- Ask Button
- Answer Area
- Evidence Area

---

## Screen 4: Evaluation Report

Displays:

- Skills
- Projects
- Strengths
- Recommended Roles

---

# 11. Test Plan

## TC-1

Create candidate successfully.

Expected Result:

Candidate saved.

---

## TC-2

Upload resume PDF.

Expected Result:

Document stored.

---

## TC-3

Chunk generation.

Expected Result:

Chunks created.

---

## TC-4

Retrieve candidate.

Expected Result:

Candidate returned correctly.

---

## TC-5

Generate report.

Expected Result:

Report displayed.

---

## AI Test Cases

### TC-6

Question:

```text
What programming languages does the candidate know?
```

---

### TC-7

Question:

```text
What projects has the candidate completed?
```

---

### TC-8

Question:

```text
Does the candidate have AI experience?
```

---

### TC-9

Question:

```text
What certifications does the candidate have?
```

---

### TC-10

Question:

```text
What are the candidate's career goals?
```

Expected Result:

Correct answer with evidence.

---

# 12. Work Plan (Day 2 - Day 6)

## MD Zakiya Banu – Team Lead & Testing

### Day 2

- Create GitHub repository
- Verify project setup

### Day 3

- Test database integration

### Day 4

- Test RAG workflow

### Day 5

- Deployment testing

### Day 6

- Demo preparation

---

## K Pallavi – AI/Prompt Engineer

### Day 2

- Set up Gemini

### Day 3

- Create prompts

### Day 4

- Integrate RAG with AI

### Day 5

- Implement tool calling

### Day 6

- AI testing

---

## M Anushka – Backend & Database

### Day 2

- Create database

### Day 3

- Implement document storage

### Day 4

- Build retrieval logic

### Day 5

- Build FastAPI endpoints

### Day 6

- Bug fixing

---

## M Kasthuri – Frontend & Documentation

### Day 2

- Streamlit UI

### Day 3

- Upload page

### Day 4

- Chat page

### Day 5

- Report page

### Day 6

- Documentation and README

---

# 13. Risks

| Risk | Mitigation |
|--------|-----------|
| Gemini API failure | Show error message |
| Poor retrieval results | Improve chunking |
| Invalid uploads | Validate files |
| Database issues | Use backups |
| Deployment errors | Test before submission |
| Hallucinated answers | Restrict AI to retrieved context |

---

# 14. Glossary

| Term | Description |
|--------|-------------|
| AI | Artificial Intelligence |
| API | Application Programming Interface |
| Gemini | Google AI model |
| SQLite | Lightweight database |
| RAG | Retrieval Augmented Generation |
| Chunk | Small text segment from a document |
| Digital Twin | AI representation of the candidate |
| Recruiter | User evaluating candidates |
| Evaluation Report | AI-generated assessment document |
| Context | Retrieved information used by AI |
| Tool Calling | AI invoking a Python function |
| FastAPI | Python API framework |
| Streamlit | Python web application framework |

---

# End of SRS
**Project ECHO - AI-Powered Candidate Digital Twin**