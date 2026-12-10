"""Validation safeguards to flag unsupported, fabricated, or removed resume details."""

from __future__ import annotations

import re
from typing import Any

from services.resume_state import split_resume_into_sections

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_METRIC_RE = re.compile(
    r"(?:\$\s?\d+(?:[.,]\d+)?[kKmMbB]?|\b\d+(?:[.,]\d+)?\s?%|\b\d+\s?[xX]\b|\b\d+\+)"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{7,}\d)")

_CREDENTIAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\baws\s+certified\b", "AWS Certified"),
    (r"\bazure\s+certified\b", "Azure Certified"),
    (r"\bgcp\s+certified\b", "GCP Certified"),
    (r"\bpmp\b", "PMP"),
    (r"\bcissp\b", "CISSP"),
    (r"\bcpa\b", "CPA"),
    (r"\bph\.?\s?d\.?\b", "PhD"),
    (r"\bdoctorate\b", "Doctorate"),
    (r"\bmba\b", "MBA"),
    (r"\bmaster(?:'s|\s+of|\s+in)\b", "Master's degree"),
    (r"\bbachelor(?:'s|\s+of|\s+in)\b", "Bachelor's degree"),
)


def _user_chat_corpus(chat_history: list[dict[str, str]] | None) -> str:
    """Collect only user-authored messages as confirmed user statements."""
    if not chat_history:
        return ""
    return "\n".join(
        str(msg.get("content") or "")
        for msg in chat_history
        if msg.get("role") == "user"
    )


def validate_resume_change(
    *,
    original_resume: str,
    current_working_resume: str,
    candidate_updated_resume: str,
    target_section: str,
    edit_category: str,
    chat_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Inspect a candidate resume edit for fabrication, altered dates, or lost info.

    Returns {'status': 'passed' | 'flagged', 'flags': [{'category', 'message'}]}.
    """
    flags: list[dict[str, str]] = []
    user_text = _user_chat_corpus(chat_history)
    grounded_corpus = f"{original_resume}\n{user_text}"

    # 1. Check for altered or newly invented employment/education years
    orig_years = set(_YEAR_RE.findall(original_resume))
    curr_years = set(_YEAR_RE.findall(current_working_resume))
    cand_years = set(_YEAR_RE.findall(candidate_updated_resume))
    user_years = set(_YEAR_RE.findall(user_text))

    new_years = sorted(cand_years - orig_years - user_years)
    if new_years:
        flags.append(
            {
                "category": "Altered Employment Details",
                "message": (
                    f"New year(s) ({', '.join(new_years)}) appeared that were not in the "
                    "original resume or your chat messages."
                ),
            }
        )

    removed_years = sorted(curr_years - cand_years)
    if removed_years:
        flags.append(
            {
                "category": "Altered Employment Details",
                "message": (
                    f"Existing year(s) ({', '.join(removed_years)}) were removed or changed."
                ),
            }
        )

    # 2. Check for unverified numerical metrics / fabricated achievements
    grounded_metrics = set(_METRIC_RE.findall(grounded_corpus))
    cand_metrics = set(_METRIC_RE.findall(candidate_updated_resume))
    new_metrics = sorted(cand_metrics - grounded_metrics)
    if new_metrics:
        flags.append(
            {
                "category": "Potential Fabricated Achievement / Metric",
                "message": (
                    f"New numerical metric(s) ({', '.join(new_metrics)}) were introduced "
                    "without appearing in the original resume or your confirmed details."
                ),
            }
        )

    # 3. Check for unsupported degrees or certifications
    grounded_lower = grounded_corpus.lower()
    cand_lower = candidate_updated_resume.lower()
    new_creds = [
        label
        for pattern, label in _CREDENTIAL_PATTERNS
        if re.search(pattern, cand_lower) and not re.search(pattern, grounded_lower)
    ]
    if new_creds:
        flags.append(
            {
                "category": "Unsupported Qualification",
                "message": (
                    f"New credential or degree reference ({', '.join(new_creds)}) was not found "
                    "in the original resume or confirmed in chat."
                ),
            }
        )

    if edit_category == "add_confirmed_info" and not user_text.strip():
        flags.append(
            {
                "category": "Unsupported Qualification",
                "message": (
                    "Edit proposes adding new information, but no user confirmation was found in chat."
                ),
            }
        )

    # 4. Check for accidentally removed sections, contact details, or major content loss
    curr_blocks = split_resume_into_sections(current_working_resume)
    cand_blocks = split_resume_into_sections(candidate_updated_resume)
    curr_by_sec = {b["section"]: b["content"] for b in curr_blocks}
    cand_by_sec = {b["section"]: b["content"] for b in cand_blocks}

    missing_sections = [
        sec for sec in curr_by_sec if sec != "Header" and sec not in cand_by_sec
    ]
    if missing_sections:
        flags.append(
            {
                "category": "Accidentally Removed Information",
                "message": f"Section(s) disappeared after editing: {', '.join(missing_sections)}.",
            }
        )

    # Check contact details preserved
    orig_emails = set(_EMAIL_RE.findall(original_resume))
    cand_emails = set(_EMAIL_RE.findall(candidate_updated_resume))
    if orig_emails - cand_emails:
        flags.append(
            {
                "category": "Accidentally Removed Information",
                "message": "An email address from the original resume is missing in the updated draft.",
            }
        )

    orig_phones = set(_PHONE_RE.findall(original_resume))
    cand_phones = set(_PHONE_RE.findall(candidate_updated_resume))
    if orig_phones - cand_phones:
        flags.append(
            {
                "category": "Accidentally Removed Information",
                "message": "A phone number from the original resume is missing in the updated draft.",
            }
        )

    # Check if the targeted section lost >55% of its content unexpectedly during a rewrite
    if target_section in curr_by_sec and target_section in cand_by_sec:
        curr_len = len(curr_by_sec[target_section].strip())
        cand_len = len(cand_by_sec[target_section].strip())
        if curr_len >= 80 and cand_len < curr_len * 0.45:
            flags.append(
                {
                    "category": "Accidentally Removed Information",
                    "message": (
                        f"'{target_section}' shrank by more than 55%; verify no important details were dropped."
                    ),
                }
            )

    return {
        "status": "flagged" if flags else "passed",
        "flags": flags,
    }
