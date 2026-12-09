# AI Resume Analyzer and Builder (Phase 1)

Phase 1 of the **AI Resume Analyzer and Builder** capstone project. This phase demonstrates foundational GenAI integration and prompt engineering using Python, Streamlit, and the OpenAI Responses API with structured JSON output.

> **Scope Note (Phase 1):** Only direct LLM analysis is implemented in this phase. LangGraph, AI agents, RAG, embeddings, ChromaDB, and vector search are intentionally reserved for later phases.

## Features

- **Streamlit Web UI**: Upload a PDF or DOCX resume, paste a target job description, and trigger analysis with clear loading indicators and error handling.
- **In-Memory Document Parsing**: Extracts text from PDF (`pdfplumber`) and DOCX (`python-docx`) resumes in memory without persisting files to disk.
- **OpenAI Responses API Integration**: Analyzes resume and job description pairs via `client.responses.create` with strict JSON Schema output (`text.format`).
- **Prompt Injection & Grounding Safeguards**: Isolates the resume and job description as untrusted data blocks, forbids fabricating candidate experience, and separates **missing qualifications** from skills **not mentioned in the resume**.
- **Response Caching in Session State**: Avoids duplicate API calls when Streamlit reruns the page for unchanged inputs.

## Project Structure

```text
Resume_Builder/
├── app.py
├── services/
│   ├── __init__.py
│   └── llm_service.py
├── utils/
│   ├── __init__.py
│   └── document_parser.py
├── tests/
│   ├── __init__.py
│   └── test_phase1.py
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

