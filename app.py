"""Streamlit application for AI Resume Analyzer and Builder (Phase 1 & Phase 2)."""

from __future__ import annotations

import difflib
import hashlib
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services.llm_service import LLMServiceError, analyze_resume
from services.resume_chatbot_service import (
    build_analysis_intro_message,
    build_proactive_suggestions,
    detect_local_chat_command,
    generate_resume_edit_response,
)
from services.resume_guardrails import OUT_OF_SCOPE_RESPONSE, classify_chat_intent
from services.resume_state import (
    ResumeEditError,
    accept_pending_suggestion,
    apply_text_edit,
    create_resume_state,
    get_latest_changes_by_section,
    invalidate_analysis_on_jd_change,
    reject_pending_suggestion,
    split_resume_into_sections,
    undo_last_change,
)
from utils.document_parser import DocumentParseError, extract_resume_text
from utils.resume_exporter import (
    export_resume_to_docx,
    export_resume_to_pdf,
    render_ats_template_markdown,
)
from utils.resume_validator import validate_resume_change

MIN_JOB_DESCRIPTION_CHARS = 10

SECTION_LABELS = {
    "skills": "Skills",
    "experience": "Experience",
    "education": "Education",
    "ats_readiness": "ATS Readiness",
}

EDIT_CATEGORY_LABELS = {
    "improve_existing": "Improving Existing Experience",
    "add_confirmed_info": "Adding Newly Confirmed Information",
}


def _compute_input_hash(payload_bytes: bytes, job_description: str) -> str:
    """Create a deterministic hash of inputs to avoid duplicate API calls."""
    hasher = hashlib.sha256()
    hasher.update(payload_bytes)
    hasher.update(b"\x00")
    hasher.update(job_description.strip().encode("utf-8"))
    return hasher.hexdigest()


def _safe_int(value: Any, default: int = 0) -> int:
    """Safely coerce an optional numeric value to a non-negative integer."""
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return max(0, int(value))
    return default


def _build_skills_breakdown_df(analysis: dict[str, Any]) -> pd.DataFrame:
    """Build a DataFrame summarizing matched, missing, and unverified skill counts."""
    matched_count = len(analysis.get("matched_skills") or [])
    missing_count = len(analysis.get("missing_skills") or [])
    unverified_count = len(analysis.get("unverified_skills") or [])
    return pd.DataFrame(
        [
            {"Category": "Matched", "Count": matched_count},
            {"Category": "Missing", "Count": missing_count},
            {"Category": "Unverified", "Count": unverified_count},
        ]
    )


def _build_requirement_coverage_df(analysis: dict[str, Any]) -> pd.DataFrame:
    """Build a DataFrame comparing matched vs total for required and preferred skills."""
    req_total = _safe_int(analysis.get("required_skills_total"), 0)
    req_matched = min(_safe_int(analysis.get("required_skills_matched"), 0), req_total)
    pref_total = _safe_int(analysis.get("preferred_skills_total"), 0)
    pref_matched = min(_safe_int(analysis.get("preferred_skills_matched"), 0), pref_total)

    return pd.DataFrame(
        [
            {"Requirement Type": "Required Skills", "Metric": "Matched", "Count": req_matched},
            {"Requirement Type": "Required Skills", "Metric": "Total", "Count": req_total},
            {"Requirement Type": "Preferred Skills", "Metric": "Matched", "Count": pref_matched},
            {"Requirement Type": "Preferred Skills", "Metric": "Total", "Count": pref_total},
        ]
    )


def _build_section_scores_df(analysis: dict[str, Any]) -> pd.DataFrame:
    """Build a DataFrame of available section scores (0-100)."""
    raw_scores = analysis.get("section_scores")
    scores_dict = raw_scores if isinstance(raw_scores, dict) else {}
    rows: list[dict[str, Any]] = []
    for key, label in SECTION_LABELS.items():
        val = scores_dict.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            rows.append({"Section": label, "Score": max(0, min(100, int(val)))})
    return pd.DataFrame(rows)


def _build_gap_analysis_df(analysis: dict[str, Any]) -> pd.DataFrame:
    """Build a unified gap analysis table across matched, missing, and unverified skills."""
    rows: list[dict[str, str]] = []

    for item in analysis.get("matched_skills") or []:
        if isinstance(item, dict) and item.get("skill"):
            rows.append(
                {
                    "Skill / Qualification": str(item["skill"]),
                    "Status": "Matched",
                    "Details": str(item.get("evidence", "Verified in resume.")),
                }
            )

    for item in analysis.get("missing_skills") or []:
        if isinstance(item, dict) and item.get("qualification"):
            rows.append(
                {
                    "Skill / Qualification": str(item["qualification"]),
                    "Status": "Missing",
                    "Details": str(item.get("reason", "Qualification gap identified.")),
                }
            )

    for item in analysis.get("unverified_skills") or []:
        if isinstance(item, dict) and item.get("skill"):
            rows.append(
                {
                    "Skill / Qualification": str(item["skill"]),
                    "Status": "Unverified",
                    "Details": str(item.get("context", "Not mentioned in resume.")),
                }
            )

    return pd.DataFrame(rows)


def _set_wizard_step(step: int) -> None:
    """Switch the active wizard step before the next script pass renders widgets."""
    st.session_state["current_step"] = step


def _queue_recommendation_draft(prompt_text: str) -> None:
    """Queue a recommendation prompt and advance to Step 3 before rendering Step 2 widgets."""
    st.session_state["pending_rec_prompt"] = prompt_text
    st.session_state["current_step"] = 3


def _clamp_wizard_step(desired_step: int, has_resume: bool, has_analysis: bool) -> int:
    """Restrict navigation so users cannot advance before upload and analysis complete."""
    if not has_resume or not has_analysis:
        return 1
    if desired_step not in (1, 2, 3, 4):
        return 1
    return desired_step


def _render_wizard_progress(
    *,
    current_step: int,
    has_resume: bool,
    has_analysis: bool,
    has_edits: bool,
) -> None:
    """Display the compact top progress indicator: Upload → Analysis → AI Editor → Download."""
    step_titles = {
        1: "Upload Resume",
        2: "Resume Analysis",
        3: "AI Resume Editor",
        4: "Preview & Download",
    }
    st.progress(
        current_step / 4,
        text=f"Step {current_step} of 4 ({step_titles[current_step]}) — Upload → Analysis → AI Editor → Download",
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        if current_step == 1:
            badge = ":blue-badge[Active]"
        elif has_resume:
            badge = ":green-badge[Done]"
        else:
            badge = ":gray-badge[Pending]"
        st.markdown(f"**1. Upload** {badge}")
    with s2:
        if current_step == 2:
            badge = ":blue-badge[Active]"
        elif has_analysis:
            badge = ":green-badge[Done]"
        else:
            badge = ":gray-badge[Locked]"
        st.markdown(f"**2. Analysis** {badge}")
    with s3:
        if current_step == 3:
            badge = ":blue-badge[Active]"
        elif has_edits:
            badge = ":green-badge[Edited]"
        elif has_analysis:
            badge = ":green-badge[Ready]"
        else:
            badge = ":gray-badge[Locked]"
        st.markdown(f"**3. AI Editor** {badge}")
    with s4:
        if current_step == 4:
            badge = ":blue-badge[Active]"
        elif has_analysis:
            badge = ":green-badge[Ready]"
        else:
            badge = ":gray-badge[Locked]"
        st.markdown(f"**4. Download** {badge}")


def _render_skill_badges(analysis: dict[str, Any]) -> None:
    """Render compact color-coded skill badges for matched, missing, and unverified items."""
    matched = [
        item["skill"]
        for item in (analysis.get("matched_skills") or [])
        if isinstance(item, dict) and item.get("skill")
    ]
    missing = [
        item["qualification"]
        for item in (analysis.get("missing_skills") or [])
        if isinstance(item, dict) and item.get("qualification")
    ]
    unverified = [
        item["skill"]
        for item in (analysis.get("unverified_skills") or [])
        if isinstance(item, dict) and item.get("skill")
    ]

    if not (matched or missing or unverified):
        return

    with st.container(border=True):
        st.markdown("**Qualifications Overview**")
        badge_cols = st.columns(3)
        with badge_cols[0]:
            st.caption("Matched Qualifications")
            if matched:
                st.markdown(" ".join(f":green-badge[{skill}]" for skill in matched))
            else:
                st.caption("None identified")
        with badge_cols[1]:
            st.caption("Missing Qualifications")
            if missing:
                st.markdown(" ".join(f":red-badge[{item}]" for item in missing))
            else:
                st.caption("None identified")
        with badge_cols[2]:
            st.caption("Unverified (Not Mentioned)")
            if unverified:
                st.markdown(" ".join(f":orange-badge[{skill}]" for skill in unverified))
            else:
                st.caption("None identified")


def _trigger_reanalysis(
    resume_state: dict[str, Any],
    job_description: str,
) -> None:
    """Run an explicit LLM reanalysis on the current working resume (never auto-inflated)."""
    cleaned_jd = job_description.strip()
    re_key = _compute_input_hash(
        resume_state["working_resume"].encode("utf-8"),
        cleaned_jd,
    )
    re_cache: dict[str, dict[str, Any]] = st.session_state["reanalysis_cache"]
    if re_key in re_cache:
        st.session_state["active_reanalysis_key"] = re_key
        st.info("Showing cached compatibility reassessment for the current working resume.")
        return

    try:
        with st.spinner("Re-evaluating updated working resume against the job description..."):
            updated_analysis = analyze_resume(resume_state["working_resume"], cleaned_jd)
    except LLMServiceError as exc:
        st.error(str(exc))
    except Exception:
        st.error("An unexpected error occurred while reanalyzing the updated resume.")
    else:
        re_cache[re_key] = updated_analysis
        st.session_state["active_reanalysis_key"] = re_key


def _render_analysis_dashboard(
    analysis: dict[str, Any],
    resume_state: dict[str, Any],
    job_description: str,
) -> None:
    """Tab 2: Redesigned Resume Analysis dashboard and compact AI recommendation cards."""
    st.subheader("Resume Compatibility Dashboard")
    st.caption(
        "Match scores are LLM-estimated compatibility assessments based only on stated resume content, "
        "not official ATS scores."
    )

    active_re_key = st.session_state.get("active_reanalysis_key")
    updated_analysis = (
        st.session_state["reanalysis_cache"].get(active_re_key)
        if active_re_key
        else None
    )

    orig_score = max(0, min(100, _safe_int(analysis.get("match_score"), 0)))
    score_available = bool(analysis.get("match_score_available", True))
    orig_fit = str(analysis.get("fit_level") or "Not Rated")

    has_edits = resume_state["working_resume"].strip() != resume_state["original_resume"].strip()
    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.write(analysis.get("resume_summary") or "Resume summary was not provided.")
    with top_right:
        if st.button(
            "Reanalyze Updated Resume",
            key="dashboard_reanalyze_btn",
            disabled=not has_edits,
            width="stretch",
            help="Re-run compatibility assessment on your updated working resume.",
        ):
            _trigger_reanalysis(resume_state, job_description)
            active_re_key = st.session_state.get("active_reanalysis_key")
            updated_analysis = (
                st.session_state["reanalysis_cache"].get(active_re_key)
                if active_re_key
                else None
            )

    # Compact Score Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric(
                "Original Match (Est.)",
                f"{orig_score}%" if score_available else "N/A",
                orig_fit,
            )
    with c2:
        with st.container(border=True):
            if isinstance(updated_analysis, dict):
                upd_score = max(0, min(100, _safe_int(updated_analysis.get("match_score"), 0)))
                upd_fit = str(updated_analysis.get("fit_level") or "Not Rated")
                st.metric("Updated Match (Est.)", f"{upd_score}%", upd_fit)
            else:
                st.metric("Updated Match (Est.)", "Pending", "Click Reanalyze after edits")
    with c3:
        with st.container(border=True):
            if isinstance(updated_analysis, dict) and score_available:
                upd_score = max(0, min(100, _safe_int(updated_analysis.get("match_score"), 0)))
                delta = upd_score - orig_score
                st.metric("Score Change", f"{delta:+d}%", "From reanalysis")
            else:
                st.metric("Score Change", "—", "Never auto-adjusted")
    with c4:
        with st.container(border=True):
            req_total = _safe_int(analysis.get("required_skills_total"), 0)
            req_matched = min(_safe_int(analysis.get("required_skills_matched"), 0), req_total)
            st.metric(
                "Required Skills Matched",
                f"{req_matched}/{req_total}" if req_total > 0 else "N/A",
                f"{round((req_matched / req_total) * 100)}%" if req_total > 0 else None,
            )

    display_analysis = updated_analysis if isinstance(updated_analysis, dict) else analysis
    display_score = max(0, min(100, _safe_int(display_analysis.get("match_score"), 0)))
    display_fit = str(display_analysis.get("fit_level") or "Not Rated")
    st.progress(
        display_score / 100.0 if score_available else 0.0,
        text=(
            f"{'Updated' if isinstance(updated_analysis, dict) else 'Original'} Estimated Compatibility: "
            f"{display_score}% ({display_fit})"
            if score_available
            else "Match score was not provided by the model."
        ),
    )

    _render_skill_badges(display_analysis)

    # Clean, restrained Plotly charts (2 meaningful charts side-by-side)
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Skills Breakdown & Coverage**")
        skills_df = _build_skills_breakdown_df(display_analysis)
        if skills_df["Count"].sum() > 0:
            fig_skills = px.bar(
                skills_df,
                x="Category",
                y="Count",
                color="Category",
                text="Count",
                color_discrete_map={
                    "Matched": "#16a34a",
                    "Missing": "#dc2626",
                    "Unverified": "#d97706",
                },
            )
            fig_skills.update_traces(textposition="outside")
            fig_skills.update_layout(
                showlegend=False,
                yaxis_title="Count",
                xaxis_title="",
                margin=dict(t=15, b=20, l=10, r=10),
                height=280,
            )
            st.plotly_chart(fig_skills, width="stretch")
        else:
            st.info("No skill breakdown items were returned.")

    with chart_col2:
        st.markdown("**Section-Wise Resume Assessment**")
        section_df = _build_section_scores_df(display_analysis)
        if not section_df.empty:
            fig_sections = px.bar(
                section_df,
                x="Score",
                y="Section",
                orientation="h",
                text="Score",
                range_x=[0, 105],
                color_discrete_sequence=["#2563eb"],
            )
            fig_sections.add_vline(x=70, line_dash="dash", line_color="#64748b")
            fig_sections.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_sections.update_layout(
                xaxis_title="Estimated Readiness (%)",
                yaxis_title="",
                margin=dict(t=15, b=20, l=10, r=25),
                height=280,
            )
            st.plotly_chart(fig_sections, width="stretch")
        else:
            st.info("Section-level scores were not provided.")

    st.markdown("**Gap Analysis Table**")
    gap_df = _build_gap_analysis_df(display_analysis)
    if not gap_df.empty:
        status_filter = st.multiselect(
            "Filter qualifications",
            options=["Missing", "Unverified", "Matched"],
            default=["Missing", "Unverified", "Matched"],
            key="gap_table_status_filter",
        )
        filtered_df = gap_df[gap_df["Status"].isin(status_filter)] if status_filter else gap_df
        st.dataframe(filtered_df, width="stretch", hide_index=True)
    else:
        st.info("No matched, missing, or unverified qualifications were returned.")

    st.markdown("**Compatibility Assessment**")
    st.write(
        display_analysis.get("compatibility_assessment")
        or f"Overall fit: {display_fit}."
    )

    # Compact Personalized Recommendation Cards
    st.divider()
    st.subheader("Personalized Improvement Recommendations")
    recommendations = display_analysis.get("recommendations") or []
    updated_sections = set(resume_state.get("updated_sections") or [])
    accepted_changes = resume_state.get("accepted_changes") or []
    latest_changes = get_latest_changes_by_section(accepted_changes)

    if not recommendations:
        st.info("No additional improvement recommendations were generated.")
    else:
        for idx, rec in enumerate(recommendations):
            area = rec.get("area", "General")
            detail = rec.get("recommendation", "")
            area_lower = area.lower()
            matching_section = next(
                (sec for sec in updated_sections if sec.lower() in area_lower or area_lower in sec.lower()),
                None,
            )

            with st.container(border=True):
                head_col, action_col = st.columns([4, 1])
                with head_col:
                    if matching_section:
                        st.markdown(f"**{area}** :green-badge[Accepted]")
                    else:
                        st.markdown(f"**{area}**")
                    st.caption(f"Why suggested: {detail}")
                with action_col:
                    prompt_text = (
                        f"Based on the recommendation for '{area}' ({detail}), "
                        "propose a grounded edit to improve that section."
                    )
                    st.button(
                        "Draft with AI",
                        key=f"rec_draft_btn_{idx}",
                        on_click=_queue_recommendation_draft,
                        args=(prompt_text,),
                        width="stretch",
                    )

    if latest_changes:
        with st.expander(f"Accepted Change History ({len(accepted_changes)} total)"):
            for idx, change in enumerate(latest_changes, start=1):
                st.markdown(f"**{idx}. {change['section']}** :green-badge[Accepted]")
                st.caption(change.get("explanation") or "")
                st.text(change["proposed_text"])


def _reset_candidate_session_state() -> None:
    """Clear candidate-specific state when a resume fails or is explicitly replaced."""
    st.session_state["resume_state"] = None
    st.session_state["uploaded_filename"] = None
    st.session_state["uploaded_file_bytes"] = None
    st.session_state["active_result_key"] = None
    st.session_state["analyzed_jd"] = None
    st.session_state["active_reanalysis_key"] = None
    st.session_state["current_step"] = 1


def _sync_uploaded_resume_state(uploaded_file: Any, job_description: str) -> str | None:
    """Keep st.session_state['resume_state'] synced and isolated per uploaded candidate.

    Unmounting st.file_uploader across wizard steps sets uploaded_file to None; preserve
    the existing resume_state in that case until a new file is uploaded or reset.
    """
    if uploaded_file is None:
        return None

    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        _reset_candidate_session_state()
        return "The uploaded resume file is empty."

    resume_hash = hashlib.sha256(file_bytes).hexdigest()
    current_state = st.session_state.get("resume_state")

    st.session_state["uploaded_filename"] = getattr(uploaded_file, "name", "resume")
    st.session_state["uploaded_file_bytes"] = file_bytes

    if current_state is None or current_state.get("resume_hash") != resume_hash:
        try:
            extracted_text = extract_resume_text(uploaded_file)
        except DocumentParseError as exc:
            _reset_candidate_session_state()
            return str(exc)

        st.session_state["resume_state"] = create_resume_state(
            resume_hash=resume_hash,
            original_resume=extracted_text,
            job_description=job_description.strip(),
        )
        st.session_state["active_result_key"] = None
        st.session_state["analyzed_jd"] = None
        st.session_state["active_reanalysis_key"] = None
        st.session_state["current_step"] = 1

    return None


def _handle_chat_submission(
    resume_state: dict[str, Any],
    job_description: str,
    user_message: str,
    analysis_results: dict[str, Any],
) -> str | None:
    """Process one user chat submission, enforcing domain guardrails before LLM calls."""
    cleaned_message = (user_message or "").strip()
    if not cleaned_message:
        return "Please enter a resume improvement question or editing instruction."

    cleaned_jd = (job_description or "").strip()
    local_cmd = detect_local_chat_command(cleaned_message)

    if local_cmd == "accept":
        resume_state["chat_history"].append({"role": "user", "content": cleaned_message})
        pending = resume_state.get("pending_suggestion")
        if pending is None:
            resume_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": "There is no pending suggestion to accept right now.",
                }
            )
            return None
        try:
            accepted = accept_pending_suggestion(resume_state, allow_flagged=False)
        except ResumeEditError as exc:
            resume_state["chat_history"].append({"role": "assistant", "content": str(exc)})
            return str(exc)
        st.session_state["active_reanalysis_key"] = None
        resume_state["chat_history"].append(
            {
                "role": "assistant",
                "content": f"Accepted and updated **{accepted['section']}** in your working resume draft.",
            }
        )
        return None

    if local_cmd == "reject":
        resume_state["chat_history"].append({"role": "user", "content": cleaned_message})
        if resume_state.get("pending_suggestion") is None:
            resume_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": "There is no pending suggestion to reject right now.",
                }
            )
            return None
        rejected = reject_pending_suggestion(resume_state)
        resume_state["chat_history"].append(
            {
                "role": "assistant",
                "content": (
                    f"Rejected the proposed edit to **{rejected.get('target_section', 'General')}**. "
                    "Your working resume draft was not changed."
                ),
            }
        )
        return None

    if local_cmd == "undo":
        resume_state["chat_history"].append({"role": "user", "content": cleaned_message})
        if not resume_state.get("version_history"):
            resume_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": "There are no accepted changes to undo yet.",
                }
            )
            return None
        reverted = undo_last_change(resume_state)
        st.session_state["active_reanalysis_key"] = None
        section_label = reverted["section"] if reverted else "the last section"
        resume_state["chat_history"].append(
            {
                "role": "assistant",
                "content": f"Undid the last accepted change to **{section_label}**.",
            }
        )
        return None

    if local_cmd == "show_resume":
        resume_state["chat_history"].append({"role": "user", "content": cleaned_message})
        resume_state["chat_history"].append(
            {
                "role": "assistant",
                "content": (
                    "Here is your current working resume draft:\n\n"
                    f"```text\n{resume_state['working_resume']}\n```"
                ),
            }
        )
        return None

    if not cleaned_jd or len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
        return "Please enter a job description (at least 10 characters) on the Upload Resume tab first."

    try:
        intent = classify_chat_intent(
            cleaned_message,
            chat_history=resume_state["chat_history"],
            pending_suggestion=resume_state.get("pending_suggestion"),
        )
    except LLMServiceError as exc:
        return str(exc)

    if intent == "OUT_OF_SCOPE":
        resume_state["chat_history"].append({"role": "user", "content": cleaned_message})
        resume_state["chat_history"].append({"role": "assistant", "content": OUT_OF_SCOPE_RESPONSE})
        return None

    try:
        with st.spinner("Reviewing your analysis and drafting tailored suggestions..."):
            ai_result = generate_resume_edit_response(
                original_resume=resume_state["original_resume"],
                working_resume=resume_state["working_resume"],
                job_description=cleaned_jd,
                chat_history=resume_state["chat_history"],
                pending_suggestion=resume_state.get("pending_suggestion"),
                user_message=cleaned_message,
                analysis_results=analysis_results,
            )
    except LLMServiceError as exc:
        return str(exc)
    except Exception:
        return "An unexpected error occurred while generating a resume suggestion."

    resume_state["chat_history"].append({"role": "user", "content": cleaned_message})

    assistant_reply = ai_result["explanation"]
    if ai_result["needs_user_info"] and ai_result["follow_up_question"]:
        if ai_result["follow_up_question"] not in assistant_reply:
            assistant_reply = f"{assistant_reply}\n\n{ai_result['follow_up_question']}"

    resume_state["chat_history"].append({"role": "assistant", "content": assistant_reply})

    if ai_result["response_type"] == "edit_proposal" and not ai_result["needs_user_info"]:
        resume_state["pending_suggestion"] = ai_result
    elif ai_result["needs_user_info"]:
        resume_state["pending_suggestion"] = None

    return None


def _ensure_pending_validation(
    resume_state: dict[str, Any],
    pending: dict[str, Any],
) -> dict[str, Any]:
    """Ensure a pending suggestion has a fresh validation report against the working draft."""
    existing = pending.get("validation")
    if isinstance(existing, dict) and "status" in existing and "flags" in existing:
        return existing

    try:
        candidate = apply_text_edit(
            resume_state["working_resume"],
            str(pending.get("target_section") or "General"),
            str(pending.get("original_text") or ""),
            str(pending.get("proposed_text") or ""),
            edit_category=str(pending.get("edit_category") or "improve_existing"),
        )
    except ResumeEditError:
        return {"status": "passed", "flags": []}

    report = validate_resume_change(
        original_resume=resume_state["original_resume"],
        current_working_resume=resume_state["working_resume"],
        candidate_updated_resume=candidate,
        target_section=str(pending.get("target_section") or "General"),
        edit_category=str(pending.get("edit_category") or "improve_existing"),
        chat_history=resume_state.get("chat_history"),
    )
    pending["validation"] = report
    return report


def _render_inline_pending_suggestion(
    resume_state: dict[str, Any],
    job_description: str,
    analysis_results: dict[str, Any],
) -> None:
    """Render compact Before/After comparison, validation gate, and Accept/Reject/Revise."""
    pending = resume_state.get("pending_suggestion")
    if not isinstance(pending, dict):
        return

    validation = _ensure_pending_validation(resume_state, pending)
    is_flagged = validation.get("status") == "flagged"

    with st.container(border=True):
        target_section = pending.get("target_section", "General")
        edit_category = pending.get("edit_category", "improve_existing")
        category_label = EDIT_CATEGORY_LABELS.get(edit_category, "Improving Existing Experience")

        st.markdown(f"**Suggested Edit — {target_section}**  ·  *{category_label}*")

        if is_flagged:
            flag_lines = "\n".join(
                f"- **{flag['category']}**: {flag['message']}"
                for flag in validation.get("flags", [])
            )
            st.warning(
                "Review required before accepting — uncertain or unverified changes detected:\n\n"
                f"{flag_lines}"
            )
            confirmed_flagged = st.checkbox(
                "I have reviewed the flagged items above and confirm they are accurate.",
                key="confirm_flagged_edit",
            )
        else:
            st.markdown(
                ":green-badge[Validation Passed] Grounded against your resume and confirmed details."
            )
            confirmed_flagged = True

        orig_col, prop_col = st.columns(2)
        with orig_col:
            st.caption("Before (Current Wording)")
            st.text(pending.get("original_text") or "(New section insertion)")
        with prop_col:
            st.caption("After (Proposed Wording)")
            st.text(pending.get("proposed_text", ""))

        btn_accept, btn_reject = st.columns(2)
        with btn_accept:
            accept_label = "Approve & Apply Flagged Change" if is_flagged else "Accept Change"
            if st.button(
                accept_label,
                type="primary",
                disabled=not confirmed_flagged,
                width="stretch",
            ):
                try:
                    accepted = accept_pending_suggestion(
                        resume_state,
                        allow_flagged=confirmed_flagged,
                    )
                except ResumeEditError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["active_reanalysis_key"] = None
                    resume_state["chat_history"].append(
                        {
                            "role": "assistant",
                            "content": (
                                f"Accepted change to **{accepted['section']}**. "
                                "Your working resume preview and downloads have been updated."
                            ),
                        }
                    )
                    st.rerun()

        with btn_reject:
            if st.button("Reject", width="stretch"):
                rejected = reject_pending_suggestion(resume_state)
                resume_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": (
                            f"Rejected the proposed edit to **{rejected.get('target_section', 'General')}**."
                        ),
                    }
                )
                st.rerun()

        rev_col1, rev_col2 = st.columns([3, 1])
        with rev_col1:
            revision_instruction = st.text_input(
                "Request a revision to this suggestion",
                key="pending_revision_input",
                placeholder="e.g., Make it shorter, or emphasize Python APIs...",
            )
        with rev_col2:
            st.write("")
            st.write("")
            if st.button("Revise", width="stretch"):
                if not revision_instruction.strip():
                    st.warning("Enter how you would like this suggestion revised.")
                else:
                    err = _handle_chat_submission(
                        resume_state,
                        job_description,
                        revision_instruction.strip(),
                        analysis_results,
                    )
                    if err:
                        st.error(err)
                    else:
                        st.rerun()


def _render_editor_tab(
    resume_state: dict[str, Any],
    job_description: str,
    analysis_results: dict[str, Any],
) -> None:
    """Tab 3: Dedicated AI Resume Editor with single scrollable chat and inline chat_input."""
    head_col, undo_col = st.columns([3, 1])
    with head_col:
        st.header("Need More Changes? Ask AI")
    with undo_col:
        st.write("")
        if st.button(
            "Undo Last Change",
            key="editor_undo_btn",
            disabled=not bool(resume_state.get("version_history")),
            width="stretch",
        ):
            try:
                reverted = undo_last_change(resume_state)
            except ResumeEditError as exc:
                st.error(str(exc))
            else:
                st.session_state["active_reanalysis_key"] = None
                section_name = reverted["section"] if reverted else "the last section"
                resume_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": f"Undid the last accepted change to **{section_name}**.",
                    }
                )
                st.rerun()

    with st.container(border=True):
        st.info(build_analysis_intro_message(analysis_results))

        suggestions = build_proactive_suggestions(analysis_results)
        if suggestions:
            st.markdown("**Suggested Actions**")
            cols = st.columns(min(3, len(suggestions)))
            for idx, item in enumerate(suggestions):
                with cols[idx % len(cols)]:
                    if st.button(
                        item["label"],
                        key=f"proactive_btn_{idx}",
                        width="stretch",
                    ):
                        err = _handle_chat_submission(
                            resume_state,
                            job_description,
                            item["prompt"],
                            analysis_results,
                        )
                        if err:
                            st.error(err)
                        else:
                            st.session_state["current_step"] = 3
                            st.rerun()

        # Single scrollable conversation panel
        with st.container(height=450, border=True):
            has_pending = isinstance(resume_state.get("pending_suggestion"), dict)
            if not resume_state["chat_history"]:
                with st.chat_message("assistant"):
                    st.write(
                        "Ask me about your resume analysis, job alignment, or edits to make. "
                        "Click a suggested action above or type below."
                    )
                    if has_pending:
                        _render_inline_pending_suggestion(
                            resume_state,
                            job_description,
                            analysis_results,
                        )
            else:
                last_assistant_idx = max(
                    (
                        idx
                        for idx, msg in enumerate(resume_state["chat_history"])
                        if msg.get("role") == "assistant"
                    ),
                    default=-1,
                )
                for idx, msg in enumerate(resume_state["chat_history"]):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if has_pending and idx == last_assistant_idx:
                            _render_inline_pending_suggestion(
                                resume_state,
                                job_description,
                                analysis_results,
                            )
                if has_pending and last_assistant_idx == -1:
                    with st.chat_message("assistant"):
                        _render_inline_pending_suggestion(
                            resume_state,
                            job_description,
                            analysis_results,
                        )

        # Inline chat input directly below the conversation container
        prompt = st.chat_input(
            "Ask AI to improve your resume...",
            key="resume_assistant_chat_input",
        )
        if prompt is not None:
            chat_error = _handle_chat_submission(
                resume_state,
                job_description,
                prompt,
                analysis_results,
            )
            if chat_error:
                st.error(chat_error)
            else:
                st.rerun()

    accepted_changes = resume_state.get("accepted_changes") or []
    latest_changes = get_latest_changes_by_section(accepted_changes)
    if latest_changes:
        with st.expander(f"Change History ({len(accepted_changes)} accepted)"):
            for idx, change in enumerate(latest_changes, start=1):
                st.markdown(f"**{idx}. {change['section']}** :green-badge[Accepted]")
                st.caption(change.get("explanation") or "")
                st.text(change["proposed_text"])


def _render_highlighted_working_resume(
    working_resume: str,
    updated_sections: list[str],
    latest_changes: list[dict[str, Any]],
) -> None:
    """Render the working resume with clear visual badges on updated sections."""
    updated_set = set(updated_sections)
    latest_snippets = [
        str(change.get("proposed_text") or "").strip()
        for change in latest_changes
        if str(change.get("proposed_text") or "").strip()
    ]
    blocks = split_resume_into_sections(working_resume)

    if not blocks:
        st.text(working_resume)
        return

    for block in blocks:
        section_name = block["section"]
        heading = block["heading"]
        content = block["content"]
        is_updated = section_name in updated_set or any(
            snippet in content for snippet in latest_snippets
        )

        if is_updated:
            with st.container(border=True):
                if heading:
                    st.markdown(f"**{heading}** :green-badge[UPDATED]")
                else:
                    st.markdown(":green-badge[UPDATED]")
                st.text(content)
        else:
            if heading:
                st.markdown(f"**{heading}**")
            if content:
                st.text(content)


def _render_side_by_side_comparison(
    original_resume: str,
    working_resume: str,
    updated_sections: list[str],
    latest_changes: list[dict[str, Any]],
) -> None:
    """Render a side-by-side comparison of original vs updated resume with highlights."""
    orig_col, edit_col = st.columns(2)
    with orig_col:
        st.markdown("**Original Resume (Preserved)**")
        with st.container(height=420, border=True):
            orig_blocks = split_resume_into_sections(original_resume)
            updated_set = set(updated_sections)
            for block in orig_blocks:
                heading = block["heading"]
                content = block["content"]
                if block["section"] in updated_set:
                    with st.container(border=True):
                        if heading:
                            st.markdown(f"**{heading}** :orange-badge[ORIGINAL]")
                        st.text(content)
                else:
                    if heading:
                        st.markdown(f"**{heading}**")
                    if content:
                        st.text(content)

    with edit_col:
        st.markdown("**Updated Resume**")
        with st.container(height=420, border=True):
            _render_highlighted_working_resume(
                working_resume,
                updated_sections,
                latest_changes,
            )

    diff_lines = list(
        difflib.unified_diff(
            original_resume.splitlines(),
            working_resume.splitlines(),
            fromfile="original_resume",
            tofile="updated_resume",
            lineterm="",
        )
    )
    if diff_lines:
        with st.expander("Line-by-Line Diff"):
            st.code("\n".join(diff_lines), language="diff")


def _render_preview_download_tab(
    resume_state: dict[str, Any],
    job_description: str,
    original_analysis: dict[str, Any],
) -> None:
    """Tab 4: Clean ATS preview, Original/Updated/Side-by-Side modes, DOCX/PDF export, Undo."""
    header_col, undo_col = st.columns([3, 1])
    with header_col:
        st.subheader("Resume Preview & Download")
    with undo_col:
        if st.button(
            "Undo Last Change",
            key="preview_undo_btn",
            disabled=not bool(resume_state.get("version_history")),
            width="stretch",
        ):
            try:
                reverted = undo_last_change(resume_state)
            except ResumeEditError as exc:
                st.error(str(exc))
            else:
                st.session_state["active_reanalysis_key"] = None
                section_name = reverted["section"] if reverted else "the last section"
                resume_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": f"Undid the last accepted change to **{section_name}**.",
                    }
                )
                st.rerun()

    updated_sections = resume_state.get("updated_sections") or []
    accepted_changes = resume_state.get("accepted_changes") or []
    latest_changes = get_latest_changes_by_section(accepted_changes)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Accepted Modifications", len(accepted_changes))
    with c2:
        st.metric(
            "Updated Sections",
            ", ".join(updated_sections) if updated_sections else "None yet",
        )

    preview_mode = st.radio(
        "Preview Mode",
        options=[
            "Updated Resume",
            "Original Resume",
            "Side-by-Side Comparison",
        ],
        horizontal=True,
    )

    if preview_mode == "Updated Resume":
        with st.container(border=True):
            if updated_sections:
                st.markdown(
                    "Updated sections: "
                    + " ".join(f":green-badge[{sec}]" for sec in updated_sections)
                )
            st.markdown(render_ats_template_markdown(resume_state["working_resume"]))
    elif preview_mode == "Original Resume":
        with st.container(height=420, border=True):
            st.text(resume_state["original_resume"])
    else:
        _render_side_by_side_comparison(
            resume_state["original_resume"],
            resume_state["working_resume"],
            updated_sections,
            latest_changes,
        )

    if latest_changes:
        with st.expander(f"Accepted Change History ({len(accepted_changes)} steps)"):
            for idx, change in enumerate(latest_changes, start=1):
                cat_label = EDIT_CATEGORY_LABELS.get(
                    change.get("edit_category", "improve_existing"),
                    "Updated",
                )
                st.markdown(f"**{idx}. {change['section']}** :green-badge[Accepted] *({cat_label})*")
                st.text(change["proposed_text"])

    st.divider()
    st.markdown("**Download Updated Resume**")
    docx_bytes = export_resume_to_docx(resume_state["working_resume"])
    pdf_bytes = export_resume_to_pdf(resume_state["working_resume"])
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "Download Updated Resume (DOCX)",
            data=docx_bytes,
            file_name="updated_resume.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            "Download Updated Resume (PDF)",
            data=pdf_bytes,
            file_name="updated_resume.pdf",
            mime="application/pdf",
            width="stretch",
        )

    # Optional score comparison trigger in Preview & Download as well
    has_edits = resume_state["working_resume"].strip() != resume_state["original_resume"].strip()
    st.divider()
    if st.button(
        "Reanalyze Updated Resume",
        key="preview_reanalyze_btn",
        disabled=not has_edits,
        help="Re-run compatibility assessment on your updated working resume without inflating scores.",
    ):
        _trigger_reanalysis(resume_state, job_description)

    active_re_key = st.session_state.get("active_reanalysis_key")
    if active_re_key and active_re_key in st.session_state["reanalysis_cache"]:
        updated_analysis = st.session_state["reanalysis_cache"][active_re_key]
        orig_score = _safe_int(original_analysis.get("match_score"), 0)
        new_score = _safe_int(updated_analysis.get("match_score"), 0)
        with st.container(border=True):
            st.markdown("**Original vs Updated Compatibility Assessment (Est.)**")
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Original Score", f"{orig_score}%", str(original_analysis.get("fit_level", "")))
            with m2:
                st.metric(
                    "Updated Score",
                    f"{new_score}%",
                    f"{new_score - orig_score:+d}% ({updated_analysis.get('fit_level', '')})",
                )
            with m3:
                st.metric(
                    "Updated Matched Skills",
                    len(updated_analysis.get("matched_skills") or []),
                )


def main() -> None:
    """Configure and render the guided 4-step AI Resume Analyzer and Builder wizard."""
    st.set_page_config(
        page_title="AI Resume Analyzer and Builder",
        page_icon="📄",
        layout="wide",
    )

    st.title("AI Resume Analyzer and Builder")
    st.caption(
        "Upload your resume, analyze job compatibility, refine sections with AI, and export your updated resume."
    )

    if "analysis_cache" not in st.session_state:
        st.session_state["analysis_cache"] = {}
    if "reanalysis_cache" not in st.session_state:
        st.session_state["reanalysis_cache"] = {}
    if "active_result_key" not in st.session_state:
        st.session_state["active_result_key"] = None
    if "active_reanalysis_key" not in st.session_state:
        st.session_state["active_reanalysis_key"] = None
    if "analyzed_jd" not in st.session_state:
        st.session_state["analyzed_jd"] = None
    if "resume_state" not in st.session_state:
        st.session_state["resume_state"] = None
    if "current_step" not in st.session_state:
        st.session_state["current_step"] = 1
    if "uploaded_filename" not in st.session_state:
        st.session_state["uploaded_filename"] = None
    if "uploaded_file_bytes" not in st.session_state:
        st.session_state["uploaded_file_bytes"] = None
    if "job_description_text" not in st.session_state:
        st.session_state["job_description_text"] = ""

    resume_state = st.session_state.get("resume_state")
    active_key = st.session_state.get("active_result_key")
    active_analysis = (
        st.session_state["analysis_cache"].get(active_key)
        if active_key and resume_state is not None
        else None
    )
    has_resume = resume_state is not None
    has_analysis = active_analysis is not None
    has_edits = bool(
        resume_state is not None
        and resume_state["working_resume"].strip() != resume_state["original_resume"].strip()
    )

    current_step = _clamp_wizard_step(
        int(st.session_state.get("current_step") or 1),
        has_resume=has_resume,
        has_analysis=has_analysis,
    )
    st.session_state["current_step"] = current_step

    _render_wizard_progress(
        current_step=current_step,
        has_resume=has_resume,
        has_analysis=has_analysis,
        has_edits=has_edits,
    )
    st.divider()

    job_description = st.session_state.get("job_description_text", "")

    if current_step == 1:
        st.subheader("Step 1: Upload Resume & Target Job Description")
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF or DOCX)",
            type=["pdf", "docx"],
            help="Your resume is processed in memory only and is never saved to disk.",
        )

        if "jd_editor" not in st.session_state:
            st.session_state["jd_editor"] = st.session_state.get("job_description_text", "")

        job_description = st.text_area(
            "Job Description",
            key="jd_editor",
            height=180,
            placeholder="Paste the target job description here...",
        )
        st.session_state["job_description_text"] = job_description

        parse_error = _sync_uploaded_resume_state(uploaded_file, job_description)
        resume_state = st.session_state.get("resume_state")

        if uploaded_file is None and resume_state is not None:
            loaded_col, reset_col = st.columns([3, 1])
            with loaded_col:
                loaded_name = st.session_state.get("uploaded_filename") or "Uploaded resume"
                st.info(f"Using loaded resume: **{loaded_name}**")
            with reset_col:
                st.button(
                    "Upload Different Resume",
                    on_click=_reset_candidate_session_state,
                    width="stretch",
                )

        jd_invalidated = False
        if st.session_state.get("active_result_key") is not None:
            jd_invalidated = invalidate_analysis_on_jd_change(
                resume_state,
                st.session_state.get("analyzed_jd"),
                job_description,
            )
            if jd_invalidated:
                st.session_state["active_result_key"] = None
                st.session_state["analyzed_jd"] = None
                st.session_state["active_reanalysis_key"] = None

        if parse_error:
            st.error(parse_error)

        active_key = st.session_state.get("active_result_key")
        ready_for_step2 = bool(
            active_key
            and active_key in st.session_state["analysis_cache"]
            and resume_state is not None
            and not jd_invalidated
        )

        action_cols = st.columns([2, 1]) if ready_for_step2 else [st.container(), None]
        with action_cols[0]:
            analyze_clicked = st.button("Analyze Resume", type="primary")
        if ready_for_step2 and action_cols[1] is not None:
            with action_cols[1]:
                st.button(
                    "Next: View Analysis →",
                    on_click=_set_wizard_step,
                    args=(2,),
                    width="stretch",
                )

        if analyze_clicked:
            if uploaded_file is None and resume_state is None:
                st.error("Please upload a resume file in PDF or DOCX format.")
            elif parse_error:
                st.error(parse_error)
            else:
                cleaned_jd = job_description.strip()
                if not cleaned_jd:
                    st.error("Please enter a job description before analyzing.")
                elif len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
                    st.error(
                        "The job description is too short. Please paste a more complete job description."
                    )
                else:
                    file_bytes = (
                        uploaded_file.getvalue()
                        if uploaded_file is not None
                        else st.session_state.get("uploaded_file_bytes")
                        or resume_state["original_resume"].encode("utf-8")
                    )
                    input_hash = _compute_input_hash(file_bytes, cleaned_jd)
                    cache: dict[str, dict[str, Any]] = st.session_state["analysis_cache"]

                    if input_hash in cache:
                        st.session_state["active_result_key"] = input_hash
                        st.session_state["analyzed_jd"] = cleaned_jd
                        if resume_state is not None:
                            resume_state["job_description"] = cleaned_jd
                        st.session_state["current_step"] = 2
                        st.rerun()
                    else:
                        try:
                            with st.spinner("Extracting resume text and analyzing compatibility..."):
                                resume_text = (
                                    resume_state["original_resume"]
                                    if resume_state is not None
                                    else extract_resume_text(uploaded_file)
                                )
                                analysis_result = analyze_resume(resume_text, cleaned_jd)
                        except DocumentParseError as exc:
                            st.error(str(exc))
                        except LLMServiceError as exc:
                            st.error(str(exc))
                        except Exception:
                            st.error("An unexpected error occurred while analyzing the resume.")
                        else:
                            cache[input_hash] = analysis_result
                            st.session_state["active_result_key"] = input_hash
                            st.session_state["analyzed_jd"] = cleaned_jd
                            if resume_state is not None:
                                resume_state["job_description"] = cleaned_jd
                            st.session_state["current_step"] = 2
                            st.rerun()

        if jd_invalidated and not analyze_clicked:
            st.warning(
                "The job description has changed since your last analysis. "
                "Click **Analyze Resume** to run an updated compatibility assessment."
            )

    elif current_step == 2:
        _render_analysis_dashboard(active_analysis, resume_state, job_description)
        st.divider()
        nav_back, nav_next = st.columns([1, 2])
        with nav_back:
            st.button(
                "← Back to Upload",
                on_click=_set_wizard_step,
                args=(1,),
                width="stretch",
            )
        with nav_next:
            st.button(
                "Improve My Resume",
                type="primary",
                on_click=_set_wizard_step,
                args=(3,),
                width="stretch",
            )

    elif current_step == 3:
        pending_rec_prompt = st.session_state.pop("pending_rec_prompt", None)
        if pending_rec_prompt:
            err = _handle_chat_submission(
                resume_state,
                job_description,
                pending_rec_prompt,
                active_analysis,
            )
            if err:
                st.error(err)

        _render_editor_tab(resume_state, job_description, active_analysis)
        st.divider()
        nav_back, nav_next = st.columns([1, 2])
        with nav_back:
            st.button(
                "← Back to Analysis",
                on_click=_set_wizard_step,
                args=(2,),
                width="stretch",
            )
        with nav_next:
            st.button(
                "Preview Updated Resume",
                type="primary",
                on_click=_set_wizard_step,
                args=(4,),
                width="stretch",
            )

    else:
        _render_preview_download_tab(resume_state, job_description, active_analysis)
        st.divider()
        nav_editor, nav_analysis = st.columns([2, 1])
        with nav_editor:
            st.button(
                "← Back to AI Editor",
                type="primary",
                on_click=_set_wizard_step,
                args=(3,),
                width="stretch",
            )
        with nav_analysis:
            st.button(
                "← Back to Analysis",
                on_click=_set_wizard_step,
                args=(2,),
                width="stretch",
            )


if __name__ == "__main__":
    main()
