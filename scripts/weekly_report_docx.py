"""Haftalık raporu (Markdown) Word dosyasına çevirir; biçim önceki haftanın .docx dosyasından alınır.

Kullanım:
    uv run --with python-docx python scripts/weekly_report_docx.py \
        docs/weekly-reports/2026-12-14_H7.md --like docs/weekly-reports/2026-12-07_H6.docx

Markdown'daki `---` satırından sonrası (ortak tablo satırı) Word dosyasına alınmaz.
`<!-- ÖĞRENCİ YAZACAK -->` satırları sarı vurgulu bir yer tutucuya dönüşür.
"""

from __future__ import annotations

import argparse
import copy
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def add_runs(p: Paragraph, text: str, *, size: float | None = 12, bold: bool = False) -> None:
    for part in INLINE.split(text):
        if not part:
            continue
        strong = part.startswith("**")
        run = p.add_run(part.strip("*`") if strong or part.startswith("`") else part)
        run.bold = bold or strong
        run.font.name = "Times New Roman"
        run._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
        if size:
            run.font.size = Pt(size)


def clear(p: Paragraph) -> Paragraph:
    for r in list(p._p):
        if r.tag != qn("w:pPr"):
            p._p.remove(r)
    return p


def convert(md: Path, like: Path, out: Path) -> None:
    doc = Document(str(like))
    body = doc.element.body
    ps = doc.paragraphs
    proto = {
        "head": ps[0]._p,
        "title": ps[1]._p,
        "meta": ps[2]._p,
        "h1": next(p for p in ps if p.style.name == "Heading 1")._p,
        "h2": next((p for p in ps if p.style.name == "Heading 2"), ps[0])._p,
        "bullet": next(p for p in ps if p.paragraph_format.left_indent is not None)._p,
        "plain": ps[2]._p,
    }
    proto = {k: copy.deepcopy(v) for k, v in proto.items()}
    for el in list(body):
        if el is not body.sectPr:
            body.remove(el)

    def new(kind: str) -> Paragraph:
        el = copy.deepcopy(proto[kind])
        body.insert(list(body).index(body.sectPr), el)
        return clear(Paragraph(el, doc._body))

    def table(rows: list[list[str]]) -> None:
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        body.remove(t._tbl)
        body.insert(list(body).index(body.sectPr), t._tbl)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement(f"w:{edge}")
            for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "000000")):
                b.set(qn(f"w:{k}"), v)
            borders.append(b)
        t._tbl.tblPr.append(borders)
        t.autofit = False
        longest = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
        weights = [min(max(n, 9), 40) for n in longest]
        for j, col in enumerate(t.columns):
            col.width = Cm(16.0 * weights[j] / sum(weights))
        for i, row in enumerate(rows):
            for j, text in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(16.0 * weights[j] / sum(weights))
                par = cell.paragraphs[0]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                add_runs(par, text, size=9, bold=i == 0)
                if i == 0:
                    shd = OxmlElement("w:shd")
                    for k, v in (("val", "clear"), ("color", "auto"), ("fill", "D9E2F3")):
                        shd.set(qn(f"w:{k}"), v)
                    cell._tc.get_or_add_tcPr().append(shd)
        spacer = new("plain")
        spacer.paragraph_format.space_after = Pt(2)

    lines = md.read_text(encoding="utf-8").split("\n---\n")[0].splitlines()
    rows: list[list[str]] = []
    for line in [*lines, ""]:
        text = line.strip()
        if text.startswith("|"):
            cells = [c.strip() for c in text.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
            continue
        if rows:
            table(rows)
            rows = []
        if not text:
            continue
        if text.startswith("<!--"):
            if "YAZACAK" in text:
                p = new("bullet")
                add_runs(p, "[To be written by the students]")
                p.runs[0].font.highlight_color = WD_COLOR_INDEX.YELLOW
            continue
        if text.startswith("# "):
            title, _, week = text[2:].partition(" – ")
            add_runs(
                new("head"),
                "Haliç University – Department of Software Engineering",
                size=None,
                bold=True,
            )
            add_runs(new("title"), f"Graduation Project – {title}", size=14, bold=True)
            add_runs(new("meta"), f"Week: {week}", size=None)
        elif text.startswith("### "):
            add_runs(new("h2"), text[4:], size=None, bold=proto["h2"] is proto["head"])
        elif text.startswith("## "):
            add_runs(new("h1"), text[3:], size=None)
        elif text.startswith("- "):
            add_runs(new("bullet"), text[2:])
        elif text.startswith("**") and text.endswith("**") and text.count("**") == 2:
            add_runs(new("plain"), text, size=None)
        else:
            add_runs(new("meta"), text, size=None)
    doc.save(str(out))
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown", type=Path)
    ap.add_argument("--like", type=Path, required=True, help="Biçimi alınacak önceki rapor (.docx)")
    a = ap.parse_args()
    convert(a.markdown, a.like, a.markdown.with_suffix(".docx"))
