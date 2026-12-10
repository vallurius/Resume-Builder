"""Streamlit application for AI Resume Analyzer and Builder (Phase 1)."""

from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from services.llm_service import LLMServiceError, analyze_resume
from utils.document_parser import DocumentParseError, extract_resume_text

MIN_JOB_DESCRIPTION_CHARS = 10

SECTION_LABELS = {
    "skills": "Skills",
    "experience": "Experience",
    "education": "Education",
    "ats_readiness": "ATS Readiness",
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

    # 1. Overall Match Score Card + Key KPIs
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

        # 2. Match Score Progress Bar
        st.progress(
            match_score / 100.0 if score_available else 0.0,
            text=f"Overall Resume–Job Match: {match_score}% ({fit_level})"
            if score_available
            else "Match score was not provided by the model.",
        )

    # 3. Skills Breakdown & Requirement Coverage Charts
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

    # 4. Section-Wise Score Chart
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

    # 5. Gap Analysis Table
    st.markdown("**Gap Analysis Table**")
    gap_df = _build_gap_analysis_df(analysis)
    if not gap_df.empty:
        st.dataframe(gap_df, width="stretch", hide_index=True)
    else:
        st.info("No matched, missing, or unverified skills were returned for the gap table.")


def _render_text_analysis(analysis: dict[str, Any]) -> None:
    """Render the existing structured text-based analysis sections."""
    st.subheader("Detailed Text Analysis")

    # 1. Resume Summary
    st.markdown("#### Resume Summary")
    st.write(analysis.get("resume_summary") or "Resume summary was not provided.")

    # 2. Matching Skills
    st.markdown("#### Matching Skills")
    matched_skills = analysis.get("matched_skills") or []
    if matched_skills:
        for item in matched_skills:
            st.markdown(f"- **{item['skill']}** — {item.get('evidence', '')}")
    else:
        st.info("No directly matching skills were identified from the provided resume.")

    # 3. Missing or Unverified Skills
    st.markdown("#### Missing or Unverified Skills")
    missing_skills = analysis.get("missing_skills") or []
    unverified_skills = analysis.get("unverified_skills") or []

    col_missing, col_unverified = st.columns(2)

    with col_missing:
        st.markdown("**Missing Qualifications**")
        st.caption(
            "Explicit job requirements where the resume shows a concrete gap."
        )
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

    # 4. Job Compatibility Assessment
    st.markdown("#### Job Compatibility Assessment")
    st.write(
        analysis.get("compatibility_assessment")
        or f"Overall fit: {analysis.get('fit_level', 'Not Rated')}."
    )

    # 5. Recommendations for Improvement
    st.markdown("#### Recommendations for Improvement")
    recommendations = analysis.get("recommendations") or []
    if recommendations:
        for item in recommendations:
            st.markdown(f"- **{item['area']}**: {item.get('recommendation', '')}")
    else:
        st.info("No additional improvement recommendations were generated.")


def _render_results(analysis: dict[str, Any]) -> None:
    """Render visual analytics alongside the existing text-based analysis."""
    st.divider()
    st.header("Analysis Results")
    _render_visual_analytics(analysis)
    st.divider()
    _render_text_analysis(analysis)


def main() -> None:
    """Configure and render the Phase 1 Streamlit app."""
    st.set_page_config(
        page_title="AI Resume Analyzer and Builder",
        page_icon="📄",
        layout="wide",
    )

    st.title("AI Resume Analyzer and Builder")
    st.caption(
        "Phase 1: Upload your resume (PDF or DOCX) and paste a job description to receive a visual and structured compatibility analysis."
    )

    if "analysis_cache" not in st.session_state:
        st.session_state["analysis_cache"] = {}
    if "active_result_key" not in st.session_state:
        st.session_state["active_result_key"] = None

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF or DOCX)",
        type=["pdf", "docx"],
        help="Your resume is processed in memory only and is never saved to disk.",
    )

    job_description = st.text_area(
        "Job Description",
        height=220,
        placeholder="Paste the target job description here...",
    )

    analyze_clicked = st.button("Analyze Resume", type="primary")

    if analyze_clicked:
        # Step 1: Validate resume upload
        if uploaded_file is None:
            st.error("Please upload a resume file in PDF or DOCX format.")
            return

        # Step 2: Validate job description
        cleaned_jd = job_description.strip()
        if not cleaned_jd:
            st.error("Please enter a job description before analyzing.")
            return
        if len(cleaned_jd) < MIN_JOB_DESCRIPTION_CHARS:
            st.error(
                "The job description is too short. Please paste a more complete job description."
            )
            return

        file_bytes = uploaded_file.getvalue()
        if not file_bytes:
            st.error("The uploaded resume file is empty.")
            return

        input_hash = _compute_input_hash(file_bytes, cleaned_jd)
        cache: dict[str, dict[str, Any]] = st.session_state["analysis_cache"]

        # Reuse cached analysis when inputs have not changed to avoid redundant API calls
        if input_hash in cache:
            st.session_state["active_result_key"] = input_hash
            st.info("Displaying cached analysis for these unchanged inputs.")
        else:
            try:
                with st.spinner("Extracting resume text and analyzing compatibility..."):
                    # Step 3: Extract resume text in memory
                    resume_text = extract_resume_text(uploaded_file)
                    # Step 4: Send both inputs to the LLM Responses API
                    analysis_result = analyze_resume(resume_text, cleaned_jd)
            except DocumentParseError as exc:
                st.error(str(exc))
                return
            except LLMServiceError as exc:
                st.error(str(exc))
                return
            except Exception:
                st.error("An unexpected error occurred while analyzing the resume.")
                return

            cache[input_hash] = analysis_result
            st.session_state["active_result_key"] = input_hash

    # Step 5: Display visual analytics + text analysis in Streamlit
    active_key = st.session_state.get("active_result_key")
    if active_key and active_key in st.session_state["analysis_cache"]:
        _render_results(st.session_state["analysis_cache"][active_key])


if __name__ == "__main__":
    main()
