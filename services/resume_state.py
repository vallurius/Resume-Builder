"""Pure-Python state management and safe text-editing helpers for Phase 2."""

from __future__ import annotations

import re
from typing import Any


class ResumeEditError(Exception):
    """Raised when an edit cannot be safely applied or undone."""


def create_resume_state(
    resume_hash: str,
    original_resume: str,
    job_description: str = "",
) -> dict[str, Any]:
    """Create an isolated state dictionary for a single uploaded resume."""
    return {
        "resume_hash": resume_hash,
        "original_resume": original_resume,
        "working_resume": original_resume,
        "job_description": job_description,
        "chat_history": [],
        "pending_suggestion": None,
        "accepted_changes": [],
        "version_history": [],
        "updated_sections": [],
    }


def _find_whitespace_tolerant_span(haystack: str, needle: str) -> tuple[int, int] | None:
    """Locate needle in haystack allowing minor whitespace differences."""
    tokens = [re.escape(part) for part in needle.split()]
    if not tokens:
        return None
    pattern = r"\s+".join(tokens)
    match = re.search(pattern, haystack)
    if not match:
        return None
    return match.span()


_SECTION_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "Professional Summary": (r"professional\s+summary", r"summary", r"profile", r"objective"),
    "Technical Skills": (r"technical\s+skills", r"skills", r"core\s+competencies"),
    "Work Experience": (r"work\s+experience", r"experience", r"employment\s+history"),
    "Projects": (r"projects", r"key\s+projects", r"selected\s+projects"),
    "Education & Certifications": (
        r"education\s*&?\s*certifications",
        r"education",
        r"certifications",
    ),
}


def _insert_into_section(working_resume: str, target_section: str, proposed: str) -> str:
    """Append newly confirmed content into the target section or create the section cleanly."""
    lines = working_resume.splitlines()
    aliases = _SECTION_HEADER_ALIASES.get(target_section, ())

    header_idx: int | None = None
    if aliases:
        header_re = re.compile(rf"^\s*(?:{'|'.join(aliases)})\s*:?\s*$", re.IGNORECASE)
        for idx, line in enumerate(lines):
            if header_re.match(line):
                header_idx = idx
                break

    if header_idx is None:
        if target_section == "Professional Summary":
            return f"Professional Summary\n{proposed}\n\n{working_resume}"
        if target_section in _SECTION_HEADER_ALIASES:
            return f"{working_resume.rstrip()}\n\n{target_section}\n{proposed}"
        raise ResumeEditError(
            f"Missing original excerpt for section '{target_section}'. Cannot apply edit safely."
        )

    # Find the next known section header after header_idx to insert at the end of this section.
    all_aliases = [pat for pats in _SECTION_HEADER_ALIASES.values() for pat in pats]
    any_header_re = re.compile(rf"^\s*(?:{'|'.join(all_aliases)})\s*:?\s*$", re.IGNORECASE)

    insert_idx = len(lines)
    for idx in range(header_idx + 1, len(lines)):
        if any_header_re.match(lines[idx]):
            insert_idx = idx
            break

    # Step back over trailing blank lines before the next section header.
    while insert_idx > header_idx + 1 and not lines[insert_idx - 1].strip():
        insert_idx -= 1

    new_lines = lines[:insert_idx] + proposed.splitlines() + lines[insert_idx:]
    return "\n".join(new_lines)


def apply_text_edit(
    working_resume: str,
    target_section: str,
    original_text: str,
    proposed_text: str,
) -> str:
    """Apply a validated replacement or section-insertion edit to the working resume draft."""
    if not isinstance(working_resume, str) or not working_resume.strip():
        raise ResumeEditError("No working resume draft is loaded.")

    proposed = (proposed_text or "").strip()
    if not proposed:
        raise ResumeEditError("Proposed replacement text cannot be empty.")

    orig = (original_text or "").strip()
    if orig:
        if orig == proposed:
            raise ResumeEditError("Proposed text is identical to the current resume text.")
        if orig in working_resume:
            return working_resume.replace(orig, proposed, 1)

        span = _find_whitespace_tolerant_span(working_resume, orig)
        if span is not None:
            start, end = span
            return f"{working_resume[:start]}{proposed}{working_resume[end:]}"

        raise ResumeEditError(
            "Could not locate the target excerpt in the current working resume. "
            "Ask the assistant to regenerate the edit against the current draft."
        )

    return _insert_into_section(working_resume, target_section, proposed)


def accept_pending_suggestion(state: dict[str, Any]) -> dict[str, Any]:
    """Apply the currently pending suggestion to the working resume and record undo history."""
    pending = state.get("pending_suggestion")
    if not isinstance(pending, dict):
        raise ResumeEditError("There is no pending suggestion to accept.")

    section = str(pending.get("target_section") or "General")
    original_text = str(pending.get("original_text") or "")
    proposed_text = str(pending.get("proposed_text") or "")
    explanation = str(pending.get("explanation") or "")
    edit_category = str(pending.get("edit_category") or "improve_existing")

    updated_resume = apply_text_edit(
        state["working_resume"],
        section,
        original_text,
        proposed_text,
    )

    state["version_history"].append(
        {
            "working_resume": state["working_resume"],
            "updated_sections": list(state["updated_sections"]),
        }
    )
    state["working_resume"] = updated_resume

    accepted_entry = {
        "section": section,
        "original_text": original_text,
        "proposed_text": proposed_text,
        "explanation": explanation,
        "edit_category": edit_category,
    }
    state["accepted_changes"].append(accepted_entry)

    if section not in state["updated_sections"]:
        state["updated_sections"].append(section)

    state["pending_suggestion"] = None
    return accepted_entry


def reject_pending_suggestion(state: dict[str, Any]) -> dict[str, Any]:
    """Discard the pending suggestion without modifying the working resume."""
    pending = state.get("pending_suggestion")
    if not isinstance(pending, dict):
        raise ResumeEditError("There is no pending suggestion to reject.")

    state["pending_suggestion"] = None
    return pending


def undo_last_change(state: dict[str, Any]) -> dict[str, Any] | None:
    """Restore the previous working resume version from the undo stack."""
    history = state.get("version_history") or []
    if not history:
        raise ResumeEditError("There are no accepted changes to undo.")

    previous_snapshot = history.pop()
    state["working_resume"] = previous_snapshot["working_resume"]
    state["updated_sections"] = list(previous_snapshot["updated_sections"])
    state["pending_suggestion"] = None

    accepted = state.get("accepted_changes") or []
    return accepted.pop() if accepted else None


def invalidate_analysis_on_jd_change(
    state: dict[str, Any] | None,
    analyzed_jd: str | None,
    current_jd: str,
) -> bool:
    """Detect whether the job description changed relative to the last analyzed JD.

    When changed, clears analysis-dependent pending suggestions and chat context so
    stale job-specific guidance is not applied to a different target role.
    """
    cleaned_current = (current_jd or "").strip()
    if analyzed_jd is None:
        if state is not None:
            state["job_description"] = cleaned_current
        return False

    if cleaned_current == analyzed_jd.strip():
        return False

    if state is not None:
        state["job_description"] = cleaned_current
        state["pending_suggestion"] = None
        state["chat_history"] = []
    return True
