"""Сборка report.docx из report.md (заголовки, абзацы, списки, таблицы, код, картинки).

Поддерживается подмножество Markdown, которое используется в report.md.
Первый разделитель `---` превращается в разрыв страницы (титульный лист).
Запуск: python -m src.build_report
"""
from __future__ import annotations

import re

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Cm, Pt

from src.config import ROOT

SRC = ROOT / "report.md"
OUT = ROOT / "report.docx"
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def add_inline(par, text: str) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            par.add_run(part)


def add_table(doc: Document, rows: list[str]) -> None:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Table Grid"
    for i, r in enumerate(cells):
        for j in range(ncol):
            par = t.cell(i, j).paragraphs[0]
            add_inline(par, r[j] if j < len(r) else "")
            for run in par.runs:
                run.font.size = Pt(9)
                if i == 0:
                    run.bold = True
    doc.add_paragraph()


def main() -> None:
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    for s in doc.sections:
        s.left_margin, s.right_margin = Cm(2.5), Cm(1.5)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i, first_rule = 0, True
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            par = doc.add_paragraph()
            run = par.add_run("\n".join(code))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif line.lstrip().startswith("```"):  # код внутри списка
            code = []
            i += 1
            while i < len(lines) and not lines[i].lstrip().startswith("```"):
                code.append(lines[i].strip())
                i += 1
            run = doc.add_paragraph().add_run("\n".join(code))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            add_table(doc, rows)
            continue
        elif m := re.match(r"^(#{1,4})\s+(.*)", line):
            level = len(m.group(1))
            doc.add_heading(m.group(2).replace("`", ""), level=0 if level == 1 else level - 1)
        elif m := re.match(r"^!\[[^\]]*\]\(([^)]+)\)", line):
            path = ROOT / m.group(1)
            if path.exists():
                doc.add_picture(str(path), width=Cm(16))
        elif line.strip() == "---":
            if first_rule:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
                first_rule = False
        elif m := re.match(r"^(\s*)[-*]\s+(.*)", line):
            style = "List Bullet 2" if len(m.group(1)) >= 2 else "List Bullet"
            add_inline(doc.add_paragraph(style=style), m.group(2))
        elif m := re.match(r"^(\s*)\d+\.\s+(.*)", line):
            add_inline(doc.add_paragraph(style="List Number"), m.group(2))
        elif line.strip():
            add_inline(doc.add_paragraph(), line.strip())
        i += 1
    doc.save(OUT)
    print(f"Сохранено: {OUT}")


if __name__ == "__main__":
    main()
