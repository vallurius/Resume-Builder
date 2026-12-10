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
from services.resume_state import (
    ResumeEditError,
    accept_pending_suggestion,
    create_resume_state,
    get_latest_changes_by_section,
    invalidate_analysis_on_jd_change,
    reject_pending_suggestion,
    split_resume_into_sections,
    undo_last_change,
)
from utils.document_parser import DocumentParseError, extract_resume_text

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


def _compute_input_hash(file_bytes: bytes, job_description: str) -> str:
    """Create a deterministic hash of the current inputs to avoid duplicate API calls."""
    hasher = hashlib.sha256()
    hasher.update(file_bytes)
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
                    "Status": "Unverified (Not Mentioned)",
                    "Details": str(item.get("context", "Not mentioned in resume.")),
                }
            )

    return pd.DataFrame(rows)


def _render_visual_analytics(analysis: dict[str, Any]) -> None:
    """Render match score cards, progress bar, interactive charts, and gap table."""
    st.subheader("Visual Analytics")

    match_score = max(0, min(100, _safe_int(analysis.get("match_score"), 0)))
    score_available = bool(analysis.get("match_score_available", True))
    fit_level = str(analysis.get("fit_level") or "Not Rated")
    req_total = _safe_int(analysis.get("required_skills_total"), 0)
    req_matched = min(_safe_int(analysis.get("required_skills_matched"), 0), req_total)
    pref_total = _safe_int(analysis.get("preferred_skills_total"), 0)
    pref_matched = min(_safe_int(analysis.get("preferred_skills_matched"), 0), pref_total)

    with st.container(border=True):
        card_col1, card_col2, card_col3, card_col4 = st.columns(4)
        with card_col1:
            st.metric(
                "Overall Match Score",
                f"{match_score}%" if score_available else "N/A",
            )
        with card_col2:
            st.metric("Fit Level", fit_level)
        with card_col3:
            st.metric(
                "Required Skills Matched",
                f"{req_matched} / {req_total}" if req_total > 0 else "N/A",
            )
        with card_col4:
            st.metric(
                "Preferred Skills Matched",
                f"{pref_matched} / {pref_total}" if pref_total > 0 else "N/A",
            )

        st.progress(
            match_score / 100.0 if score_available else 0.0,
            text=f"Overall Resume–Job Match: {match_score}% ({fit_level})"
            if score_available
            else "Match score was not provided by the model.",
        )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Skills Breakdown (Matched vs Missing vs Unverified)**")
        skills_df = _build_skills_breakdown_df(analysis)
        if skills_df["Count"].sum() > 0:
            fig_skills = px.pie(
                skills_df,
                names="Category",
                values="Count",
                hole=0.5,
                color="Category",
                color_discrete_map={
                    "Matched": "#16a34a",
                    "Missing": "#dc2626",
                    "Unverified": "#d97706",
                },
            )
            fig_skills.update_traces(textposition="inside", textinfo="value+label")
            fig_skills.update_layout(
                margin=dict(t=20, b=20, l=10, r=10),
                height=320,
                legend_title_text="",
            )
            st.plotly_chart(fig_skills, width="stretch")
        else:
            st.info("No skill breakdown items were returned to chart.")

    with chart_col2:
        st.markdown("**Required & Preferred Skills Coverage**")
        coverage_df = _build_requirement_coverage_df(analysis)
        if coverage_df["Count"].sum() > 0:
            fig_cov = go.Figure()
            matched_rows = coverage_df[coverage_df["Metric"] == "Matched"]
            total_rows = coverage_df[coverage_df["Metric"] == "Total"]

            fig_cov.add_trace(
                go.Bar(
                    name="Matched",
                    x=matched_rows["Requirement Type"],
                    y=matched_rows["Count"],
                    marker_color="#2563eb",
                    text=matched_rows["Count"],
                    textposition="auto",
                )
            )
            fig_cov.add_trace(
                go.Bar(
                    name="Total in Job Description",
                    x=total_rows["Requirement Type"],
                    y=total_rows["Count"],
                    marker_color="#cbd5e1",
                    text=total_rows["Count"],
                    textposition="auto",
                )
            )
            fig_cov.update_layout(
                barmode="group",
                yaxis_title="Number of Skills",
                margin=dict(t=20, b=20, l=10, r=10),
                height=320,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cov, width="stretch")
        else:
            st.info("Required and preferred skill counts were not returned.")

    st.markdown("**Section-Wise Score Breakdown**")
    section_df = _build_section_scores_df(analysis)
    if not section_df.empty:
        fig_sections = px.bar(
            section_df,
            x="Score",
            y="Section",
            orientation="h",
            text="Score",
            range_x=[0, 100],
            color="Score",
            color_continuous_scale=["#dc2626", "#f59e0b", "#16a34a"],
            range_color=[0, 100],
        )
        fig_sections.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_sections.update_layout(
            coloraxis_showscale=False,
            xaxis_title="Score (%)",
            yaxis_title="",
            margin=dict(t=15, b=20, l=10, r=30),
            height=260,
        )
        st.plotly_chart(fig_sections, width="stretch")
    else:
        st.info("Section-level scores were not provided in this response.")

    st.markdown("**Gap Analysis Table**")
    gap_df = _build_gap_analysis_df(analysis)
    if not gap_df.empty:
        st.dataframe(gap_df, width="stretch", hide_index=True)
    else:
        st.info("No matched, missing, or unverified skills were returned for the gap table.")


def _render_text_analysis(analysis: dict[str, Any]) -> None:
    """Render the structured text-based analysis sections."""
    st.subheader("Detailed Text Analysis")

    st.markdown("#### Resume Summary")
    st.write(analysis.get("resume_summary") or "Resume summary was not provided.")

    st.markdown("#### Matching Skills")
    matched_skills = analysis.get("matched_skills") or []
    if matched_skills:
        for item in matched_skills:
            st.markdown(f"- **{item['skill']}** — {item.get('evidence', '')}")
    else:
        st.info("No directly matching skills were identified from the provided resume.")

    st.markdown("#### Missing or Unverified Skills")
    missing_skills = analysis.get("missing_skills") or []
    unverified_skills = analysis.get("unverified_skills") or []

    col_missing, col_unverified = st.columns(2)

    with col_missing:
        st.markdown("**Missing Qualifications**")
        st.caption("Explicit job requirements where the resume shows a concrete gap.")
        if missing_skills:
            for item in missing_skills:
                st.markdown(f"- **{item['qualification']}**: {item.get('reason', '')}")
        else:
            st.success("No explicit qualification gaps identified.")

    with col_unverified:
        st.markdown("**Not Mentioned in Resume (Unverified)**")
        st.caption(
            "Requested skills or experience not mentioned in the resume (unverified, not confirmed missing)."
        )
        if unverified_skills:
            for item in unverified_skills:
                st.markdown(f"- **{item['skill']}**: {item.get('context', '')}")
        else:
            st.success("All requested skills were addressed in the resume.")

    st.markdown("#### Job Compatibility Assessment")
    st.write(
        analysis.get("compatibility_assessment")
        or f"Overall fit: {analysis.get('fit_level', 'Not Rated')}."
    )

    st.markdown("#### Recommendations for Improvement")
    recommendations = analysis.get("recommendations") or []
    if recommendations:
        for item in recommendations:
            st.markdown(f"- **{item['area']}**: {item.get('recommendation', '')}")
    else:
        st.info("No additional improvement recommendations were generated.")


def _render_results(analysis: dict[str, Any]) -> None:
    """Section 1: Render Phase 1 visual analytics and detailed text analysis."""
    st.divider()
    st.header("1. Resume Analysis")
    _render_visual_analytics(analysis)
    st.divider()
    _render_text_analysis(analysis)


def _sync_uploaded_resume_state(uploaded_file: Any, job_description: str) -> str | None:
    """Keep st.session_state['resume_state'] synced and isolated per uploaded candidate."""
    if uploaded_file is None:
        if st.session_state.get("resume_state") is not None:
            st.session_state["resume_state"] = None
            st.session_state["active_result_key"] = None
            st.session_state["analyzed_jd"] = None
        return None

    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        st.session_state["resume_state"] = None
        st.session_state["active_result_key"] = None
        st.session_state["analyzed_jd"] = None
        return "The uploaded resume file is empty."

    resume_hash = hashlib.sha256(file_bytes).hexdigest()
    current_state = st.session_state.get("resume_state")

    if current_state is None or current_state.get("resume_hash") != resume_hash:
        try:
            extracted_text = extract_resume_text(uploaded_file)
        except DocumentParseError as exc:
            st.session_state["resume_state"] = None
            st.session_state["active_result_key"] = None
            st.session_state["analyzed_jd"] = None
            return str(exc)

        st.session_state["resume_state"] = create_resume_state(
            resume_hash=resume_hash,
            original_resume=extracted_text,
            job_description=job_description.strip(),
        )
        st.session_state["active_result_key"] = None
        st.session_state["analyzed_jd"] = None

    return None


def _handle_chat_submission(
    resume_state: dict[str, Any],
    job_description: str,
    user_message: str,
    analysis_results: dict[str, Any],
) -> str | None:
    """Process one user chat submission, updating state or calling the analysis-aware LLM."""
    cleaned_message = (user_message or "").strip()
    if not cleaned_message:
        return "Please enter a resume improvement question or editing instruction."

    cleaned_jd = (job_description or "").strip()
    local_cmd = detect_local_chat_command(cleaned_message)

    if local_cmd == "accept":
        resume_state["chat_history"].append({"role": "user", "content": cleaned_message})
        if resume_state.get("pending_suggestion") is None:
            resume_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": "There is no pending suggestion to accept right now.",
                }
            )
            return None
        try:
            accepted = accept_pending_suggestion(resume_state)
        except ResumeEditError as exc:
            return str(exc)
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
        return "Please enter a job description (at least 10 characters) above before chatting."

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


def _render_assistant_section(
    resume_state: dict[str, Any],
    job_description: str,
    analysis_results: dict[str, Any],
) -> None:
    """Section 2: Analysis-aware intro, clickable suggestions, and interactive chatbot."""
    st.divider()
    st.header("2. AI Resume Improvement Assistant")

    st.info(build_analysis_intro_message(analysis_results))

    suggestions = build_proactive_suggestions(analysis_results)
    if suggestions:
        st.markdown("**Suggested Actions Based on Your Analysis**")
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
                        st.rerun()

    with st.container(height=360, border=True):
        if not resume_state["chat_history"]:
            with st.chat_message("assistant"):
                st.write(
                    "Ask me what to improve based on your analysis, tell me about relevant experience "
                    "not yet listed on your resume, or click one of the suggested actions above."
                )
        else:
            for msg in resume_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

    prompt = st.chat_input(
        "Ask about your analysis or request an edit (e.g., 'Improve my summary', 'Make it shorter', 'Accept this change')..."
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


def _render_suggested_changes_section(
    resume_state: dict[str, Any],
    job_description: str,
    analysis_results: dict[str, Any],
) -> None:
    """Section 3: Original vs proposed wording, explanation, and Accept / Reject / Revise controls."""
    st.divider()
    st.header("3. Suggested Resume Changes")

    pending = resume_state.get("pending_suggestion")
    if not isinstance(pending, dict):
        st.info(
            "No pending edit right now. Click a suggested action or chat with the assistant above to generate a revision."
        )
        return

    with st.container(border=True):
        target_section = pending.get("target_section", "General")
        edit_category = pending.get("edit_category", "improve_existing")
        category_label = EDIT_CATEGORY_LABELS.get(edit_category, "Improving Existing Experience")

        st.markdown(f"**Target Section:** {target_section}  ·  **Change Type:** {category_label}")
        st.markdown(f"**Why this is suggested:** {pending.get('explanation', '')}")

        orig_col, prop_col = st.columns(2)
        with orig_col:
            st.caption("Original Wording")
            st.text(pending.get("original_text") or "(New section insertion)")
        with prop_col:
            st.caption("Proposed Wording")
            st.text(pending.get("proposed_text", ""))

        btn_accept, btn_reject = st.columns(2)
        with btn_accept:
            if st.button("Accept Change", type="primary", width="stretch"):
                try:
                    accepted = accept_pending_suggestion(resume_state)
                except ResumeEditError as exc:
                    st.error(str(exc))
                else:
                    resume_state["chat_history"].append(
                        {
                            "role": "assistant",
                            "content": (
                                f"Accepted change to **{accepted['section']}**. "
                                "Your working resume preview has been updated."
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
                placeholder="e.g., Make it shorter, or emphasize API performance...",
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


def _render_updated_preview_section(resume_state: dict[str, Any]) -> None:
    """Section 4: Current working resume preview, accepted modifications, and Undo Last Change."""
    st.divider()
    header_col, undo_col = st.columns([3, 1])
    with header_col:
        st.header("4. Updated Resume Preview")
    with undo_col:
        st.write("")
        if st.button(
            "Undo Last Change",
            disabled=not bool(resume_state.get("version_history")),
            width="stretch",
        ):
            try:
                reverted = undo_last_change(resume_state)
            except ResumeEditError as exc:
                st.error(str(exc))
            else:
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

    stat_col1, stat_col2 = st.columns(2)
    with stat_col1:
        st.metric("Accepted Modifications", len(accepted_changes))
    with stat_col2:
        st.metric(
            "Updated Sections",
            ", ".join(updated_sections) if updated_sections else "None yet",
        )

    if latest_changes:
        with st.container(border=True):
            st.markdown("**Current Accepted Section Updates**")
            for idx, change in enumerate(latest_changes, start=1):
                cat_label = EDIT_CATEGORY_LABELS.get(
                    change.get("edit_category", "improve_existing"),
                    "Updated",
                )
                st.success(f"{idx}. **{change['section']}** ({cat_label}): {change['proposed_text']}")

        if len(accepted_changes) > len(latest_changes):
            with st.expander(f"Full Accepted Edit History ({len(accepted_changes)} steps)"):
                for idx, change in enumerate(accepted_changes, start=1):
                    st.markdown(f"**{idx}. {change['section']}**: {change['proposed_text']}")

    preview_mode = st.radio(
        "Preview Mode",
        options=["Current Working Resume", "Compare Original vs Edited"],
        horizontal=True,
    )

    if preview_mode == "Current Working Resume":
        with st.container(height=420, border=True):
            _render_highlighted_working_resume(
                resume_state["working_resume"],
                updated_sections,
                latest_changes,
            )
    else:
        orig_col, edit_col = st.columns(2)
        with orig_col:
            st.caption("Original Uploaded Resume (Preserved)")
            with st.container(height=360, border=True):
                st.text(resume_state["original_resume"])
        with edit_col:
            st.caption("Current Working Resume")
            with st.container(height=360, border=True):
                _render_highlighted_working_resume(
                    resume_state["working_resume"],
                    updated_sections,
                    latest_changes,
                )

        diff_lines = list(
            difflib.unified_diff(
                resume_state["original_resume"].splitlines(),
                resume_state["working_resume"].splitlines(),
                fromfile="original",
                tofile="working_draft",
                lineterm="",
            )
        )
        if diff_lines:
            with st.expander("Line-by-Line Diff"):
                st.code("\n".join(diff_lines), language="diff")


def main() -> None:
    """Configure and render the Phase 1 & Phase 2 Streamlit app."""
    st.set_page_config(
        page_title="AI Resume Analyzer and Builder",
        page_icon="📄",
        layout="wide",
    )

    st.title("AI Resume Analyzer and Builder")
    st.caption(
        "Upload your resume (PDF or DOCX), paste a job description, run Phase 1 analysis, "
        "and use the analysis-aware AI Resume Improvement Assistant to refine your working draft."
    )

    if "analysis_cache" not in st.session_state:
        st.session_state["analysis_cache"] = {}
    if "active_result_key" not in st.session_state:
        st.session_state["active_result_key"] = None
    if "analyzed_jd" not in st.session_state:
        st.session_state["analyzed_jd"] = None
    if "resume_state" not in st.session_state:
        st.session_state["resume_state"] = None

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF or DOCX)",
        type=["pdf", "docx"],
        help="Your resume is processed in memory only and is never saved to disk.",
    )

    job_description = st.text_area(
        "Job Description",
        height=180,
        placeholder="Paste the target job description here...",
    )

    parse_error = _sync_uploaded_resume_state(uploaded_file, job_description)
    resume_state = st.session_state.get("resume_state")

    # Invalidate active analysis when the user edits the job description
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

    if parse_error:
        st.error(parse_error)

    analyze_clicked = st.button("Analyze Resume", type="primary")

    if analyze_clicked:
        if uploaded_file is None:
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
                file_bytes = uploaded_file.getvalue()
                input_hash = _compute_input_hash(file_bytes, cleaned_jd)
                cache: dict[str, dict[str, Any]] = st.session_state["analysis_cache"]

                if input_hash in cache:
                    st.session_state["active_result_key"] = input_hash
                    st.session_state["analyzed_jd"] = cleaned_jd
                    if resume_state is not None:
                        resume_state["job_description"] = cleaned_jd
                    st.info("Displaying cached analysis for these unchanged inputs.")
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

    if jd_invalidated and not analyze_clicked:
        st.warning(
            "The job description has changed since the last analysis. "
            "Please click **Analyze Resume** to run an updated analysis before using the assistant."
        )

    active_key = st.session_state.get("active_result_key")
    if active_key and active_key in st.session_state["analysis_cache"] and resume_state is not None:
        active_analysis = st.session_state["analysis_cache"][active_key]

        # Section 1: Resume Analysis (Phase 1 Dashboard + Text Analysis)
        _render_results(active_analysis)

        # Section 2: AI Resume Improvement Assistant (Proactive Suggestions + Chat)
        _render_assistant_section(resume_state, job_description, active_analysis)

        # Section 3: Suggested Resume Changes (Original vs Proposed + Accept / Reject / Revise)
        _render_suggested_changes_section(resume_state, job_description, active_analysis)

        # Section 4: Updated Resume Preview (Working Draft + Accepted Changes + Undo)
        _render_updated_preview_section(resume_state)


if __name__ == "__main__":
    main()
