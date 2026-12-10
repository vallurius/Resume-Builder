"""ATS-friendly resume template formatting and DOCX/PDF export utilities."""

from __future__ import annotations

import io
from typing import Any

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from fpdf import FPDF

from services.resume_state import split_resume_into_sections


def _sanitize_for_latin1_pdf(text: str) -> str:
    """Normalize common Unicode characters so built-in PDF Type1 fonts render cleanly."""
    replacements = {
        "\u2022": "-",
        "\u25cf": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def parse_resume_structure(resume_text: str) -> dict[str, Any]:
    """Parse working resume text into candidate header and ordered ATS sections."""
    blocks = split_resume_into_sections(resume_text)
    name = "Candidate Resume"
    contact_lines: list[str] = []
    sections: list[dict[str, Any]] = []

    for block in blocks:
        if block["section"] == "Header":
            header_lines = [line.strip() for line in block["content"].splitlines() if line.strip()]
            if header_lines:
                name = header_lines[0]
                contact_lines = header_lines[1:]
        else:
            title = block["heading"] or block["section"]
            lines = [line.strip() for line in block["content"].splitlines() if line.strip()]
            sections.append({"title": title, "lines": lines})

    if not sections and blocks and blocks[0]["section"] == "Header":
        # Resume had no explicit section headings; include body lines under Resume Content.
        body_lines = [line.strip() for line in blocks[0]["content"].splitlines() if line.strip()]
        if len(body_lines) > 1:
            sections.append({"title": "Resume Content", "lines": body_lines[1:]})
            contact_lines = []

    return {
        "name": name,
        "contact_lines": contact_lines,
        "sections": sections,
    }


def render_ats_template_markdown(resume_text: str) -> str:
    """Format the working resume into a clean single-column ATS-friendly Markdown preview."""
    parsed = parse_resume_structure(resume_text)
    parts: list[str] = [f"### {parsed['name']}"]

    if parsed["contact_lines"]:
        parts.append(" | ".join(parsed["contact_lines"]))

    for section in parsed["sections"]:
        parts.append(f"---\n**{section['title'].upper()}**")
        for line in section["lines"]:
            if line.startswith(("-", "*", "•")):
                parts.append(f"- {line.lstrip('-*• ').strip()}")
            else:
                parts.append(line)

    return "\n\n".join(parts)


def _add_bottom_border(paragraph: Any) -> None:
    """Add a clean horizontal divider under a DOCX section heading."""
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "CBD5E1")
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def export_resume_to_docx(resume_text: str) -> bytes:
    """Export the working resume as a clean, ATS-friendly single-column DOCX file."""
    parsed = parse_resume_structure(resume_text)
    document = docx.Document()

    for section in document.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    name_p = document.add_paragraph()
    name_p.paragraph_format.space_after = Pt(2)
    name_run = name_p.add_run(parsed["name"])
    name_run.bold = True
    name_run.font.size = Pt(16)
    name_run.font.color.rgb = RGBColor(15, 23, 42)

    if parsed["contact_lines"]:
        contact_p = document.add_paragraph()
        contact_p.paragraph_format.space_after = Pt(8)
        contact_run = contact_p.add_run(" | ".join(parsed["contact_lines"]))
        contact_run.font.size = Pt(9.5)
        contact_run.font.color.rgb = RGBColor(71, 85, 105)

    for sec in parsed["sections"]:
        heading_p = document.add_paragraph()
        heading_p.paragraph_format.space_before = Pt(8)
        heading_p.paragraph_format.space_after = Pt(4)
        heading_run = heading_p.add_run(sec["title"].upper())
        heading_run.bold = True
        heading_run.font.size = Pt(11)
        heading_run.font.color.rgb = RGBColor(30, 58, 138)
        _add_bottom_border(heading_p)

        for line in sec["lines"]:
            if line.startswith(("-", "*", "•")):
                bullet_text = line.lstrip("-*• ").strip()
                p = document.add_paragraph(f"•  {bullet_text}")
                p.paragraph_format.left_indent = Inches(0.2)
                p.paragraph_format.space_after = Pt(2)
            else:
                p = document.add_paragraph(line)
                p.paragraph_format.space_after = Pt(2)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def export_resume_to_pdf(resume_text: str) -> bytes:
    """Export the working resume as a clean, ATS-friendly selectable-text PDF file."""
    parsed = parse_resume_structure(resume_text)
    pdf = FPDF(format="Letter")
    pdf.set_margins(left=16, top=15, right=16)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    usable_width = pdf.w - pdf.l_margin - pdf.r_margin

    # Candidate Name
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(usable_width, 8, _sanitize_for_latin1_pdf(parsed["name"]))

    # Contact line(s)
    if parsed["contact_lines"]:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(71, 85, 105)
        contact_str = _sanitize_for_latin1_pdf(" | ".join(parsed["contact_lines"]))
        pdf.multi_cell(usable_width, 5, contact_str)
        pdf.ln(2)

    for sec in parsed["sections"]:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(30, 58, 138)
        pdf.multi_cell(usable_width, 6, _sanitize_for_latin1_pdf(sec["title"].upper()))
        y_pos = pdf.get_y()
        pdf.set_draw_color(203, 213, 225)
        pdf.line(pdf.l_margin, y_pos, pdf.w - pdf.r_margin, y_pos)
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30, 41, 59)
        for line in sec["lines"]:
            safe_line = _sanitize_for_latin1_pdf(line)
            if safe_line.startswith(("-", "*")):
                bullet_body = safe_line.lstrip("-* ").strip()
                pdf.set_x(pdf.l_margin + 4)
                pdf.multi_cell(usable_width - 4, 5, f"- {bullet_body}")
            else:
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(usable_width, 5, safe_line)

    return bytes(pdf.output())
