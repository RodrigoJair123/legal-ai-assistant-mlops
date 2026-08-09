from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MD_PATH = PROJECT_ROOT / "docs" / "TFP_ALVAREZ.md"
DOCX_PATH = PROJECT_ROOT / "docs" / "TFP_ALVAREZ.docx"

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
MUTED = RGBColor(90, 90, 90)
BLACK = RGBColor(0, 0, 0)


def set_run_font(run, name: str = "Calibri", size: float | None = None, color: RGBColor | None = None) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for style_name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.line_spacing = 1.10


def configure_sections(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        section.header_distance = Inches(0.492)
        section.footer_distance = Inches(0.492)

        header = section.header.paragraphs[0]
        header.text = "Trabajo de Fin de Programa"
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        if header.runs:
            set_run_font(header.runs[0], size=9, color=MUTED)

        footer = section.footer.paragraphs[0]
        footer.text = "RODRIGO JAIR ALVAREZ MEREGILDO"
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if footer.runs:
            set_run_font(footer.runs[0], size=9, color=MUTED)


def add_cover(doc: Document) -> None:
    doc.add_paragraph()
    doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    run = title.add_run(
        "Asistente Inteligente para Resumen y Análisis de Documentos Legales "
        "mediante IA Generativa y MLOps"
    )
    run.bold = True
    set_run_font(run, size=22, color=BLACK)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(24)
    run = subtitle.add_run("Trabajo de Fin de Programa")
    set_run_font(run, size=14, color=MUTED)

    for label, value in [
        ("Autor", "RODRIGO JAIR ALVAREZ MEREGILDO"),
        ("Programa", "Especialización en IA Generativa y Machine Learning Ops"),
        ("Fecha", "8 de agosto de 2026"),
    ]:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(4)
        label_run = paragraph.add_run(f"{label}: ")
        label_run.bold = True
        set_run_font(label_run, size=11, color=BLACK)
        value_run = paragraph.add_run(value)
        set_run_font(value_run, size=11, color=BLACK)

    doc.add_page_break()


def add_inline_markdown(paragraph, text: str) -> None:
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            run = paragraph.add_run(part)
        set_run_font(run, size=11, color=BLACK)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False

    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), "9360")
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")

    tbl_grid = tbl.tblGrid
    if tbl_grid is None:
        tbl_grid = OxmlElement("w:tblGrid")
        tbl.append(tbl_grid)
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width))
        tbl_grid.append(grid_col)

    for row in table.rows:
        for index, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_width(cell, widths[index])


def add_table_from_markdown(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    column_count = len(rows[0])
    width = 9360 // column_count
    widths = [width] * column_count
    widths[-1] += 9360 - sum(widths)

    table = doc.add_table(rows=len(rows), cols=column_count)
    table.style = "Table Grid"
    set_table_geometry(table, widths)

    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            add_inline_markdown(paragraph, value.strip())
            if row_index == 0:
                set_cell_shading(cell, "F2F4F7")
                for run in paragraph.runs:
                    run.bold = True

    doc.add_paragraph()


def parse_table(lines: list[str], start: int) -> tuple[list[list[str]], int]:
    rows = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        line = lines[index].strip()
        if re.fullmatch(r"\|?[\s:\-|]+\|?", line):
            index += 1
            continue
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
        index += 1
    return rows, index


def add_markdown_body(doc: Document, markdown: str) -> None:
    lines = markdown.splitlines()
    start = next((idx for idx, line in enumerate(lines) if line.startswith("## Resumen")), 0)
    index = start
    paragraph_buffer: list[str] = []
    in_code = False

    def flush_paragraph() -> None:
        if paragraph_buffer:
            paragraph = doc.add_paragraph()
            add_inline_markdown(paragraph, " ".join(paragraph_buffer))
            paragraph_buffer.clear()

    while index < len(lines):
        raw = lines[index]
        line = raw.rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            in_code = not in_code
            index += 1
            continue

        if in_code:
            paragraph = doc.add_paragraph(style="No Spacing")
            run = paragraph.add_run(line)
            set_run_font(run, name="Consolas", size=9, color=BLACK)
            index += 1
            continue

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            rows, index = parse_table(lines, index)
            add_table_from_markdown(doc, rows)
            continue

        if stripped.startswith("### "):
            flush_paragraph()
            doc.add_heading(stripped[4:], level=2)
        elif stripped.startswith("## "):
            flush_paragraph()
            doc.add_heading(stripped[3:], level=1)
        elif stripped.startswith("# "):
            pass
        elif stripped.startswith("- "):
            flush_paragraph()
            paragraph = doc.add_paragraph(style="List Bullet")
            add_inline_markdown(paragraph, stripped[2:])
        elif re.match(r"\d+\.\s+", stripped):
            flush_paragraph()
            paragraph = doc.add_paragraph(style="List Number")
            add_inline_markdown(paragraph, re.sub(r"^\d+\.\s+", "", stripped))
        elif stripped.startswith("> "):
            flush_paragraph()
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0.25)
            paragraph.paragraph_format.space_after = Pt(6)
            run = paragraph.add_run(stripped[2:])
            run.italic = True
            set_run_font(run, size=10.5, color=MUTED)
        else:
            paragraph_buffer.append(stripped)
        index += 1

    flush_paragraph()


def main() -> None:
    markdown = MD_PATH.read_text(encoding="utf-8")
    doc = Document()
    configure_sections(doc)
    configure_styles(doc)
    add_cover(doc)
    add_markdown_body(doc, markdown)
    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX_PATH)
    print(f"Report generated: {DOCX_PATH}")


if __name__ == "__main__":
    main()
