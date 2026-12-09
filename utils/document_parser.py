"""Utilities for extracting text from uploaded PDF and DOCX resumes."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import docx
import pdfplumber

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


class DocumentParseError(Exception):
    """Raised when a resume file cannot be validated or parsed."""


def _get_file_name_and_bytes(uploaded_file: Any) -> tuple[str, bytes]:
    """Read filename and raw bytes from an uploaded file object or file path."""
    if uploaded_file is None:
        raise DocumentParseError("Please upload a resume file before analyzing.")

    if isinstance(uploaded_file, (str, Path)):
        path = Path(uploaded_file)
        if not path.is_file():
            raise DocumentParseError("The selected resume file could not be found.")
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise DocumentParseError("Failed to read the resume file.") from exc
        return path.name, raw_bytes

    filename = getattr(uploaded_file, "name", None)
    if not filename or not isinstance(filename, str):
        raise DocumentParseError("Uploaded file is missing a valid filename.")

    if hasattr(uploaded_file, "getvalue"):
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        raw_bytes = uploaded_file.read()
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
    else:
        raise DocumentParseError("Unsupported file object provided.")

    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise DocumentParseError("The uploaded file is empty.")

    return filename, bytes(raw_bytes)


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from all pages of an in-memory PDF document."""
    pages_text: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                text = (page.extract_text() or "").strip()
                if text:
                    pages_text.append(text)
    except Exception as exc:
        raise DocumentParseError(
            "Could not extract text from the PDF. Please verify it is a valid, unencrypted PDF."
        ) from exc

    return "\n\n".join(pages_text)


def _extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract paragraph and table text from an in-memory DOCX document."""
    sections: list[str] = []
    try:
        document = docx.Document(io.BytesIO(file_bytes))

        for paragraph in document.paragraphs:
            text = paragraph.text.strip()
            if text:
                sections.append(text)

        # Many resumes use tables for multi-column layouts or skill grids.
        seen_cells: set[int] = set()
        for table in document.tables:
            for row in table.rows:
                row_values: list[str] = []
                for cell in row.cells:
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    cell_text = " ".join(cell.text.split())
                    if cell_text:
                        row_values.append(cell_text)
                if row_values:
                    sections.append(" | ".join(row_values))
    except Exception as exc:
        raise DocumentParseError(
            "Could not extract text from the DOCX file. Please verify it is a valid Word (.docx) file."
        ) from exc

    return "\n".join(sections)


def extract_resume_text(uploaded_file: Any) -> str:
    """Validate and extract plain text from a PDF or DOCX resume in memory.

    Uploaded files are never persisted to disk and contents are never logged.
    """
    filename, file_bytes = _get_file_name_and_bytes(uploaded_file)
    extension = Path(filename).suffix.lower()

    if extension == ".doc":
        raise DocumentParseError(
            "Legacy .doc files are not supported. Please convert your resume to PDF or DOCX."
        )
    if extension not in SUPPORTED_EXTENSIONS:
        display_ext = extension if extension else "unknown"
        raise DocumentParseError(
            f"Unsupported file type ({display_ext}). Please upload a PDF or DOCX resume."
        )

    if extension == ".pdf":
        extracted = _extract_text_from_pdf(file_bytes)
    else:
        extracted = _extract_text_from_docx(file_bytes)

    cleaned_lines = [line.rstrip() for line in extracted.splitlines()]
    normalized = "\n".join(cleaned_lines).strip()

    if not normalized:
        raise DocumentParseError(
            "No readable text was found in this document. "
            "If it is a scanned or image-only PDF, please upload a text-based PDF or DOCX."
        )

    return normalized

