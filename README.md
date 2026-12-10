# AI Resume Analyzer and Builder (Phase 1 & Phase 2)

Phase 1 and Phase 2 of the **AI Resume Analyzer and Builder** capstone project. This application demonstrates GenAI integration, prompt engineering, structured JSON outputs, visual match analytics, and iterative conversational resume editing using Python, Streamlit, and the OpenAI/Groq Responses API.

> **Scope Note (Phases 1–2):** Only direct LLM analysis and conversational editing are implemented. LangGraph, multi-agent orchestration, RAG, embeddings, ChromaDB, and vector search are intentionally reserved for later phases.

## Features

### Phase 1 — Resume Analyzer & Visual Analytics
- **Streamlit Web UI**: Upload a PDF or DOCX resume, paste a target job description, and run compatibility analysis with loading indicators and session caching.
- **In-Memory Document Parsing**: Extracts text from PDF (`pdfplumber`) and DOCX (`python-docx`) resumes in memory without storing files to disk.
- **Visual Analytics Dashboard**: Overall match score card, progress bar, skills breakdown chart (Matched vs Missing vs Unverified), required/preferred skill coverage chart, section-wise score chart (`Skills`, `Experience`, `Education`, `ATS Readiness`), and a unified gap analysis table.
- **Detailed Text Analysis**: Resume summary, matching skills, missing qualifications vs unverified skills, compatibility assessment, and grounded recommendations.

### Phase 2 — Analysis-Aware AI Resume Improvement Assistant
- **Post-Analysis Activation**: Appears after Phase 1 analysis completes and automatically invalidates stale results if the job description changes.
- **Proactive Suggested Actions**: Generates clickable quick-action buttons derived directly from the candidate's match score, section scores, and skill gaps.
- **Conversational Resume Editing**: Built with `st.chat_message()` and `st.chat_input()`, using the uploaded resume, job description, Phase 1 analysis findings, working draft, and recent conversation history.
- **Accept / Reject / Revise, Validation Gate & Undo**: Flags unverified metrics, altered employment years, unsupported credentials, or removed info before applying; updates the working draft only upon acceptance, prevents duplicate section edits, and supports **Undo Last Change**.
- **ATS-Friendly Preview, Side-by-Side Diff & DOCX/PDF Export**: Compare the preserved original against the updated working resume, view a clean single-column ATS template, export directly to **DOCX** or **PDF**, and optionally **Reanalyze Updated Resume** to compare match scores.
- **Candidate State Isolation**: Switching or removing the uploaded resume automatically resets chat history, pending suggestions, accepted changes, and undo history.
- **Anti-Hallucination & Prompt Isolation**: Never fabricates employers, job titles, skills, certifications, or metrics; asks clarifying questions when supporting user details are missing.

## Project Structure

```text
Resume_Builder/
├── app.py
├── services/
│   ├── __init__.py
│   ├── llm_service.py
│   ├── resume_chatbot_service.py
│   ├── resume_guardrails.py
│   └── resume_state.py
├── utils/
│   ├── __init__.py
│   ├── document_parser.py
│   ├── resume_exporter.py
│   └── resume_validator.py
├── tests/
│   ├── __init__.py
│   ├── test_guardrails.py
│   ├── test_phase1.py
│   └── test_phase2.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Setup and Run on macOS

### 1. Prerequisites

- Python **3.11+** installed (`python3 --version`)
- An OpenAI API key

### 2. Create a Virtual Environment and Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your OpenAI API key:

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
OPENAI_API_KEY=sk-your-actual-key-here
OPENAI_MODEL=gpt-4o-mini
```

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser (typically at `http://localhost:8501`).

### 5. Run the Unit Tests

The test suite uses synthetic resume data and a mocked OpenAI client (no API key or network calls required):

```bash
python -m unittest discover -s tests -v
```

## Key Code Sections

- **`utils/document_parser.py`**: Validates file extensions (`.pdf`, `.docx`), reads bytes in memory, extracts PDF pages via `pdfplumber` and DOCX paragraphs/tables via `python-docx`, and raises user-friendly `DocumentParseError` messages for unsupported, corrupt, or empty documents.
- **`services/llm_service.py`**: Loads `OPENAI_API_KEY` from `.env`, wraps inputs inside `<RESUME_DATA>` and `<JOB_DESCRIPTION_DATA>` delimiters, requests strict JSON Schema output from the OpenAI Responses API, and validates the parsed dictionary with `validate_analysis_payload()` before returning results.
- **`app.py`**: Builds the Streamlit interface, validates user inputs, caches results in `st.session_state` by content hash to prevent redundant API requests, and renders the five analysis sections.

