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


def _find_section_bounds(lines: list[str], target_section: str) -> tuple[int, int] | None:
    """Return (header_idx, section_end_idx) for target_section in lines, or None."""
    aliases = _SECTION_HEADER_ALIASES.get(target_section, ())
    if not aliases:
        return None

    header_re = re.compile(rf"^\s*(?:{'|'.join(aliases)})\s*:?\s*$", re.IGNORECASE)
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if header_re.match(line):
            header_idx = idx
            break

    if header_idx is None:
        return None

    all_aliases = [pat for pats in _SECTION_HEADER_ALIASES.values() for pat in pats]
    any_header_re = re.compile(rf"^\s*(?:{'|'.join(all_aliases)})\s*:?\s*$", re.IGNORECASE)

    end_idx = len(lines)
    for idx in range(header_idx + 1, len(lines)):
        if any_header_re.match(lines[idx]):
            end_idx = idx
            break

    return header_idx, end_idx


def _strip_leading_section_header(text: str, target_section: str) -> str:
    """Remove a leading section header from text if it repeats target_section."""
    aliases = _SECTION_HEADER_ALIASES.get(target_section, ())
    if not aliases:
        return text
    lines = text.splitlines()
    if not lines:
        return text
    header_re = re.compile(rf"^\s*(?:{'|'.join(aliases)})\s*:?\s*$", re.IGNORECASE)
    if header_re.match(lines[0]):
        return "\n".join(lines[1:]).strip()
    return text


def _insert_or_replace_section(
    working_resume: str,
    target_section: str,
    proposed: str,
    *,
    replace_section: bool = False,
) -> str:
    """Insert into or replace the body of target_section cleanly without duplicating headers."""
    lines = working_resume.splitlines()
    bounds = _find_section_bounds(lines, target_section)
    cleaned_proposed = _strip_leading_section_header(proposed, target_section)

    if bounds is None:
        if target_section == "Professional Summary":
            return f"Professional Summary\n{cleaned_proposed}\n\n{working_resume}"
        if target_section in _SECTION_HEADER_ALIASES:
            return f"{working_resume.rstrip()}\n\n{target_section}\n{cleaned_proposed}"
        raise ResumeEditError(
            f"Missing original excerpt for section '{target_section}'. Cannot apply edit safely."
        )

    header_idx, end_idx = bounds

    if replace_section:
        # Preserve one blank separator before the next section if one existed.
        had_trailing_blank = end_idx < len(lines) and end_idx > header_idx + 1 and not lines[end_idx - 1].strip()
        replacement_lines = cleaned_proposed.splitlines()
        if had_trailing_blank:
            replacement_lines.append("")
        new_lines = lines[: header_idx + 1] + replacement_lines + lines[end_idx:]
        return "\n".join(new_lines)

    insert_idx = end_idx
    while insert_idx > header_idx + 1 and not lines[insert_idx - 1].strip():
        insert_idx -= 1

    existing_section_lines = {
        line.strip().lower() for line in lines[header_idx + 1 : insert_idx] if line.strip()
    }
    lines_to_add = [
        line
        for line in cleaned_proposed.splitlines()
        if line.strip() and line.strip().lower() not in existing_section_lines
    ]
    if not lines_to_add:
        raise ResumeEditError(
            f"The proposed addition is already present in '{target_section}'."
        )

    new_lines = lines[:insert_idx] + lines_to_add + lines[insert_idx:]
    return "\n".join(new_lines)


def apply_text_edit(
    working_resume: str,
    target_section: str,
    original_text: str,
    proposed_text: str,
    *,
    edit_category: str = "improve_existing",
) -> str:
    """Apply a validated replacement or section-level edit to the working resume draft."""
    if not isinstance(working_resume, str) or not working_resume.strip():
        raise ResumeEditError("No working resume draft is loaded.")

    proposed = (proposed_text or "").strip()
    if not proposed:
        raise ResumeEditError("Proposed replacement text cannot be empty.")

    orig = (original_text or "").strip()
    if orig:
        # Avoid duplicating the section header if original_text was only the body under a header.
        orig_without_header = _strip_leading_section_header(orig, target_section)
        if orig_without_header == orig:
            proposed = _strip_leading_section_header(proposed, target_section) or proposed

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

    should_replace_section = (
        edit_category == "improve_existing" and target_section in _SECTION_HEADER_ALIASES
    )
    return _insert_or_replace_section(
        working_resume,
        target_section,
        proposed,
        replace_section=should_replace_section,
    )


def accept_pending_suggestion(
    state: dict[str, Any],
    *,
    allow_flagged: bool = False,
) -> dict[str, Any]:
    """Apply the currently pending suggestion to the working resume and record undo history."""
    pending = state.get("pending_suggestion")
    if not isinstance(pending, dict):
        raise ResumeEditError("There is no pending suggestion to accept.")

    validation = pending.get("validation")
    if (
        isinstance(validation, dict)
        and validation.get("status") == "flagged"
        and not allow_flagged
    ):
        raise ResumeEditError(
            "This suggestion has flagged review warnings. Please review and confirm before accepting."
        )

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
        edit_category=edit_category,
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


def get_latest_changes_by_section(accepted_changes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the most recent accepted change per section (preserving order of latest edit)."""
    latest_by_section: dict[str, dict[str, Any]] = {}
    for change in accepted_changes:
        section = str(change.get("section") or "General")
        if section in latest_by_section:
            del latest_by_section[section]
        latest_by_section[section] = change
    return list(latest_by_section.values())


def split_resume_into_sections(resume_text: str) -> list[dict[str, str]]:
    """Split resume text into titled blocks so updated sections can be highlighted in preview."""
    lines = resume_text.splitlines()
    header_patterns: list[tuple[str, re.Pattern[str]]] = [
        (
            section_name,
            re.compile(rf"^\s*(?:{'|'.join(aliases)})\s*:?\s*$", re.IGNORECASE),
        )
        for section_name, aliases in _SECTION_HEADER_ALIASES.items()
    ]

    blocks: list[dict[str, str]] = []
    current_title = "Header"
    current_lines: list[str] = []

    for line in lines:
        matched_section: str | None = None
        for section_name, pattern in header_patterns:
            if pattern.match(line):
                matched_section = section_name
                break

        if matched_section is not None:
            if current_lines:
                blocks.append(
                    {
                        "section": current_title,
                        "heading": "" if current_title == "Header" else current_title,
                        "content": "\n".join(current_lines).strip(),
                    }
                )
            current_title = matched_section
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines or current_title != "Header":
        blocks.append(
            {
                "section": current_title,
                "heading": "" if current_title == "Header" else current_title,
                "content": "\n".join(current_lines).strip(),
            }
        )

    return [b for b in blocks if b["heading"] or b["content"]]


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
