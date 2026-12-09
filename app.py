"""Streamlit application for AI Resume Analyzer and Builder (Phase 1)."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from services.llm_service import LLMServiceError, analyze_resume
from utils.document_parser import DocumentParseError, extract_resume_text

MIN_JOB_DESCRIPTION_CHARS = 10


def _compute_input_hash(file_bytes: bytes, job_description: str) -> str:
    """Create a deterministic hash of the current inputs to avoid duplicate API calls."""
    hasher = hashlib.sha256()
    hasher.update(file_bytes)
    hasher.update(b"\x00")
    hasher.update(job_description.strip().encode("utf-8"))
    return hasher.hexdigest()


def _render_results(analysis: dict[str, Any]) -> None:
    """Render the validated Phase 1 LLM analysis sections in Streamlit."""
    st.divider()
    st.header("Analysis Results")

    # 1. Resume Summary
    st.subheader("Resume Summary")
    st.write(analysis["resume_summary"])

    # 2. Matching Skills
    st.subheader("Matching Skills")
    matching_skills = analysis["matching_skills"]
    if matching_skills:
        for item in matching_skills:
            st.markdown(f"- **{item['skill']}** — {item['evidence']}")
    else:
        st.info("No directly matching skills were identified from the provided resume.")

    # 3. Missing or Unverified Skills
    st.subheader("Missing or Unverified Skills")
    gaps = analysis["missing_or_unverified_skills"]
    missing_quals = gaps["missing_qualifications"]
    not_mentioned = gaps["not_mentioned_in_resume"]

    col_missing, col_unverified = st.columns(2)

    with col_missing:
        st.markdown("**Missing Qualifications**")
        st.caption(
            "Explicit job requirements where the resume shows a concrete gap."
        )
        if missing_quals:
            for item in missing_quals:
                st.markdown(f"- **{item['qualification']}**: {item['reason']}")
        else:
            st.success("No explicit qualification gaps identified.")

    with col_unverified:
        st.markdown("**Not Mentioned in Resume**")
        st.caption(
            "Requested skills or experience not mentioned in the resume (unverified, not confirmed missing)."
        )
        if not_mentioned:
            for item in not_mentioned:
                st.markdown(f"- **{item['skill']}**: {item['context']}")
        else:
            st.success("All requested skills were addressed in the resume.")

    # 4. Job Compatibility Assessment
    st.subheader("Job Compatibility Assessment")
    compat = analysis["job_compatibility_assessment"]
    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric("Overall Fit", compat["overall_fit"])
    with metric_col2:
        st.metric("Estimated Match Score", f"{compat['match_score']}%")
    st.write(compat["assessment"])

    # 5. Recommendations for Improvement
    st.subheader("Recommendations for Improvement")
    recommendations = analysis["improvement_recommendations"]
    if recommendations:
        for item in recommendations:
            st.markdown(f"- **{item['area']}**: {item['recommendation']}")
    else:
        st.info("No additional improvement recommendations were generated.")


def main() -> None:
    """Configure and render the Phase 1 Streamlit app."""
    st.set_page_config(
        page_title="AI Resume Analyzer and Builder",
        page_icon="📄",
        layout="wide",
    )

    st.title("AI Resume Analyzer and Builder")
    st.caption(
        "Phase 1: Upload your resume (PDF or DOCX) and paste a job description to receive a structured compatibility analysis."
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
                    # Step 4: Send both inputs to the OpenAI Responses API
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

    # Step 5: Display the analysis in Streamlit
    active_key = st.session_state.get("active_result_key")
    if active_key and active_key in st.session_state["analysis_cache"]:
        _render_results(st.session_state["analysis_cache"][active_key])


if __name__ == "__main__":
    main()

