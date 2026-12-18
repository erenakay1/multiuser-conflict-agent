"""GP1 final raporu iskeleti: üniversite şablonundan (APPENDIX 2) .docx üretir.

Şablonun kapak / ön sayfalarını doldurur, bölüm başlıklarını, tabloları (sonuç dosyalarından),
şekilleri ve kaynakçayı yerleştirir. **Düzyazı yazmaz**: her metin yeri sarı vurgulu, Türkçe bir
"ÖĞRENCİ YAZACAK" notudur (akademik dürüstlük kuralı, CLAUDE.md). Notlar raporda bırakılmaz.

Kullanım (öğrenciler yazmaya başladıktan sonra YENİDEN ÇALIŞTIRMAYIN; çıktının üzerine yazar):

    uv run --with python-docx python scripts/build_report_skeleton.py \
        --template "<APPENDIX 2 - Graduation Project Writing Template.docx>" \
        --results results/<tarih>_h8_strategies \
        --detector-results results/<tarih>_h8_detectors \
        --out docs/final-report/GP1_Final_Report_skeleton.docx
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mucon.env.event_planning import (  # noqa: E402
    ACTIVITIES,
    DIETS,
    EXCLUDED_DIETS,
    INACCESSIBLE_ACTIVITIES,
    LOCATIONS,
)
from mucon.eval.plots import STRATEGY_NAMES, grouped_bars, heatmap  # noqa: E402

TITLE = (
    "Conflict-Aware Coordination Strategies for Multi-User LLM Agents with Equal-Authority Users"
)
TITLE_TR = (
    "Eşit Yetkili Kullanıcılara Sahip Çok Kullanıcılı BDM Ajanları için Çakışma Farkındalıklı "
    "Koordinasyon Stratejileri"
)
STUDENTS = [("Eren AKAY", "22091000274"), ("Yusuf DAŞDEMİR", "22091000259")]
ADVISOR = "Asst. Prof. Dr. Eyüp Kaan ÜLGEN"
DATE = "December 2026"

ABBREVIATIONS = [
    ("AI", "Artificial Intelligence"),
    ("API", "Application Programming Interface"),
    ("CLI", "Command-Line Interface"),
    ("DeBERTa", "Decoding-enhanced BERT with Disentangled Attention"),
    ("F1", "Harmonic Mean of Precision and Recall"),
    ("FN", "False Negative"),
    ("FP", "False Positive"),
    ("GP", "Graduation Project"),
    ("JSON", "JavaScript Object Notation"),
    ("LLM", "Large Language Model"),
    ("MNLI", "Multi-Genre Natural Language Inference"),
    ("NLI", "Natural Language Inference"),
    ("P", "Precision"),
    ("R", "Recall"),
    ("RQ", "Research Question"),
    ("S0", "Naive Strategy (no conflict handling)"),
    ("S1", "Last-Instruction-Wins Strategy"),
    ("S2", "Authority-Hierarchy Strategy (asks under equal authority)"),
    ("S3", "LLM Compromise Strategy"),
    ("S4", "Group Vote Strategy (majority or Borda count)"),
    ("TL", "Turkish Lira"),
    ("κ", "Cohen's Kappa Coefficient"),
]

REFERENCES = [
    "Brandt, F., Conitzer, V., Endriss, U., Lang, J., & Procaccia, A. D. (Eds.). (2016). "
    "Handbook of computational social choice. Cambridge University Press.",
    "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and "
    "Psychological Measurement, 20(1), 37–46. https://doi.org/10.1177/001316446002000104",
    "Fan, W., Nie, X., & Dai, Z. (2026). Harness-MU: A safe, governed, and effective harness for "
    "multi-user LLM agents. arXiv. https://arxiv.org/abs/2606.21856",
    "He, P., Gao, J., & Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style "
    "pre-training with gradient-disentangled embedding sharing. In International Conference on "
    "Learning Representations. https://openreview.net/forum?id=sE7-XhLxHA",
    "He, X., Zhang, Q., Chen, P., Chen, G., Yu, L., Yuan, Y., & Yiu, S.-M. (2026). ConInstruct: "
    "Evaluating large language models on conflict detection and resolution in instructions. "
    "Proceedings of the AAAI Conference on Artificial Intelligence. "
    "https://ojs.aaai.org/index.php/AAAI/article/view/40356",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian "
    "Journal of Statistics, 6(2), 65–70.",
    "Jhamtani, H., Andreas, J., & Van Durme, B. (2025). LLM agents for coordinating multi-user "
    "information gathering. In Findings of the Association for Computational Linguistics: ACL "
    "2025 (pp. 17800–17826). Association for Computational Linguistics. "
    "https://doi.org/10.18653/v1/2025.findings-acl.916",
    "Lee, C. P., Choi, J., & Mutlu, B. (2025). MAP: Multi-user personalization with collaborative "
    "LLM-powered agents. In Extended Abstracts of the CHI Conference on Human Factors in "
    "Computing Systems. https://doi.org/10.1145/3706599.3719853",
    "Mao, M., Ting, P., Xiang, Y., Xu, M., Chen, J., & Lin, J. (2024). Multi-User Chat Assistant "
    "(MUCA): A framework using LLMs to facilitate group conversations. arXiv. "
    "https://arxiv.org/abs/2401.04883",
    "Papachristou, M., Yang, L., & Hsu, C.-C. (2025). Leveraging large language models for "
    "collective decision-making. Proceedings of the ACM on Human-Computer Interaction. "
    "https://doi.org/10.1145/3757418",
    "Rezazadeh, A., Li, Z., Lou, A., Zhao, Y., Wei, W., & Bao, Y. (2025). Collaborative memory: "
    "Multi-user memory sharing in LLM agents with dynamic access control. arXiv. "
    "https://arxiv.org/abs/2505.18279",
    "Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1(6), "
    "80–83. https://doi.org/10.2307/3001968",
    "Williams, A., Nangia, N., & Bowman, S. R. (2018). A broad-coverage challenge corpus for "
    "sentence understanding through inference. In Proceedings of the 2018 Conference of the "
    "North American Chapter of the Association for Computational Linguistics: Human Language "
    "Technologies (pp. 1112–1122). https://doi.org/10.18653/v1/N18-1101",
    "Yang, S., Zhu, S., Zhu, H., Enríquez, J. R., Wang, D., Pentland, A., Bakker, M. A., & Pei, J. "
    "(2026). Multi-user large language model agents. arXiv. https://arxiv.org/abs/2604.08567",
]


class Builder:
    """Şablon paragraflarını klonlayarak gövdeyi yeniden kurar (biçim şablondan gelir)."""

    def __init__(self, template: Path) -> None:
        self.doc = Document(str(template))
        self.body = self.doc.element.body
        ps = self.doc.paragraphs
        self.ps = ps
        find = {p.text.strip(): p for p in ps if p.text.strip()}
        self.proto = {
            "h1": find["1. INTRODUCTION"]._p,
            "h2": find["1.1. General Information"]._p,
            "h3": find["1.1.1. Third Degree Title"]._p,
            "h4": find["1.3.1.1. Fourth Degree Title"]._p,
            "body": next(p for p in ps if p.text.startswith("This is the section where"))._p,
            "caption": find["Figure 1.1: Honda-made robot named Asimo"]._p,
        }
        self.proto = {k: copy.deepcopy(v) for k, v in self.proto.items()}
        self.counters: dict[tuple[str, int], int] = {}
        self.chapter = 0
        self._styles()

    # -- düşük seviye ------------------------------------------------------------------------

    def _styles(self) -> None:
        for name in ("Table Caption", "Figure Caption"):
            st = self.doc.styles.add_style(name, 1)
            st.base_style = self.doc.styles["Normal"]
            st.font.name, st.font.size, st.font.bold = "Times New Roman", Pt(10), True
            st.paragraph_format.space_before = Pt(6)
            st.paragraph_format.space_after = Pt(6)
            st.paragraph_format.keep_with_next = name == "Table Caption"
        settings = self.doc.settings.element
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)

    def _append(self, el: object) -> None:
        self.body.insert(list(self.body).index(self.body.sectPr), el)

    @staticmethod
    def set_text(p: Paragraph, text: str, *, highlight: bool = False) -> None:
        """Paragrafın ilk run'ının biçimini koruyarak metnini değiştirir."""
        runs = p.runs
        if not runs:
            runs = [p.add_run()]
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        if highlight:
            runs[0].font.highlight_color = WD_COLOR_INDEX.YELLOW

    def clone(self, kind: str, text: str) -> Paragraph:
        el = copy.deepcopy(self.proto[kind])
        for child in list(el):
            if child.tag == qn("w:pPr"):
                for sect in child.findall(qn("w:sectPr")):
                    child.remove(sect)
        self._append(el)
        p = Paragraph(el, self.doc._body)
        self.set_text(p, text)
        for r in p.runs:  # şablondaki örnek metin kırmızı; gövde siyah olmalı
            r.font.color.rgb = RGBColor(0, 0, 0)
        return p

    # -- içerik ------------------------------------------------------------------------------

    def h1(self, text: str, *, numbered: bool = True) -> None:
        if numbered:
            self.chapter += 1
            text = f"{self.chapter}. {text}"
        p = self.clone("h1", text)
        p.paragraph_format.page_break_before = True

    def h2(self, text: str) -> None:
        self.clone("h2", text)

    def h3(self, text: str) -> None:
        self.clone("h3", text)

    def h4(self, text: str) -> None:
        self.clone("h4", text)

    def todo(self, who: str, *notes: str) -> None:
        """Sarı vurgulu yazım notu (Türkçe): kim yazacak ve hangi olgulara dayanacak."""
        p = self.clone("body", f"[{who} YAZACAK — bu not silinecek] " + " ".join(notes))
        for r in p.runs:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            r.font.italic = True

    def _caption(self, kind: str, title: str) -> str:
        key = (kind, self.chapter)
        self.counters[key] = self.counters.get(key, 0) + 1
        label = f"{kind} {self.chapter}.{self.counters[key]}"
        p = self.clone("caption", f"{label}: {title}")
        p.style = self.doc.styles[f"{kind} Caption"]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if kind == "Table" else WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.size, r.font.bold, r.font.name = Pt(10), True, "Times New Roman"
        p.paragraph_format.keep_with_next = kind == "Table"
        return label

    def table(
        self,
        title: str,
        header: list[str],
        rows: list[list[object]],
        *,
        widths: list[float] | None = None,
    ) -> str:
        label = self._caption("Table", title)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        self.body.remove(t._tbl)
        self._append(t._tbl)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            b = OxmlElement(f"w:{edge}")
            for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "000000")):
                b.set(qn(f"w:{k}"), v)
            borders.append(b)
        t._tbl.tblPr.append(borders)
        t.alignment = 1
        widths = widths or [16.0 / len(header)] * len(header)
        t.autofit = False
        for col, w in zip(t.columns, widths, strict=True):
            col.width = Cm(w)
        for i, row in enumerate(t.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trPr.append(OxmlElement("w:tblHeader"))
        for i, row in enumerate([header, *rows]):
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                text = f"{value:.3f}" if isinstance(value, float) else str(value)
                par = cell.paragraphs[0]
                run = par.add_run(text)
                run.font.size, run.font.name, run.font.bold = Pt(10), "Times New Roman", i == 0
                run._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), "Times New Roman")
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                # Rows chained with keep-with-next: a table that fits on a page is not split.
                par.paragraph_format.keep_with_next = i < len(rows)
                cell.width = Cm(widths[j])
        spacer = self.clone("body", "")
        spacer.paragraph_format.space_after = Pt(0)
        return label

    def figure(self, path: Path, title: str, *, width_cm: float = 15.5) -> str:
        self.doc.add_picture(str(path), width=Cm(width_cm))
        pic_par = self.doc.paragraphs[-1]
        pic_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic_par.paragraph_format.keep_with_next = True
        return self._caption("Figure", title)

    def field(self, anchor: Paragraph, instr: str, hint: str) -> None:
        """`anchor` paragrafını bir Word alanına (içindekiler / tablo listesi) çevirir."""
        for r in anchor.runs:
            r._r.getparent().remove(r._r)

        def fld(kind: str) -> None:
            run = anchor.add_run()
            ch = OxmlElement("w:fldChar")
            ch.set(qn("w:fldCharType"), kind)
            run._r.append(ch)

        fld("begin")
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = instr
        anchor.add_run()._r.append(it)
        fld("separate")
        anchor.add_run(hint)
        fld("end")

    def delete(self, paragraphs: list[Paragraph]) -> None:
        for p in paragraphs:
            if p._p.getparent() is not None and not p._p.xpath(".//w:sectPr"):
                p._p.getparent().remove(p._p)


# ------------------------------------------------------------------------------------ veri


def literature_rows() -> list[list[object]]:
    rows: list[list[object]] = []
    text = (ROOT / "docs/literature/literature-table.md").read_text(encoding="utf-8")
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 7 and cells[0].isdigit():
            authors = cells[2].split(",")
            short = authors[0].split()[-1] + (" et al." if len(authors) > 2 else "")
            if len(authors) == 2:
                short = f"{authors[0].split()[-1]} & {authors[1].split()[-1]}"
            rows.append([f"{short} ({cells[3]})", cells[1], cells[5], cells[6]])
    return rows


def tool_rows() -> list[list[object]]:
    def v(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "–"

    py = ".".join(map(str, sys.version_info[:2]))
    return [
        ["Python", py, "Implementation language"],
        ["uv", "–", "Dependency and virtual-environment management"],
        ["pydantic", v("pydantic"), "Data schemas and validation (single source of truth)"],
        ["Typer", v("typer"), "Command-line interface (mucon)"],
        [
            "openai (client library)",
            v("openai"),
            "OpenAI-compatible client for Ollama and DeepInfra",
        ],
        ["Ollama + Llama 3.1 8B", "–", "Local LLM used during development"],
        ["DeepInfra + Llama-3.3-70B-Instruct-Turbo", "–", "LLM used in the reported experiments"],
        ["Transformers / PyTorch", "–", "DeBERTa-v3 NLI detector (fine-tuning and inference)"],
        ["scikit-learn", v("scikit-learn"), "Agreement and classification metrics"],
        ["pandas", v("pandas"), "Result tables"],
        ["SciPy", v("scipy"), "Wilcoxon signed-rank test"],
        ["Matplotlib", v("matplotlib"), "Figures"],
        ["Graphviz", "–", "Diagrams"],
        ["pytest / Ruff", f"{v('pytest')} / {v('ruff')}", "Automated tests and linting"],
        ["Git / GitHub", "–", "Version control, branches and pull requests"],
    ]


def fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def strategy_rows(df: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for strat in dict.fromkeys(df["strategy"]):
        g = df[df["strategy"] == strat]
        rows.append(
            [
                STRATEGY_NAMES.get(strat, strat),
                len(g),
                fmt(g["task_success"].mean()),
                fmt(g["mean_satisfaction"].mean()),
                fmt(g["min_satisfaction"].mean()),
                fmt(g["satisfaction_gap"].mean()),
                fmt(g["graded_min_satisfaction"].mean()),
                fmt(g["n_interruptions"].mean(), 2),
                fmt(g["n_turns"].mean(), 2),
            ]
        )
    return rows


STRATEGY_HEADER = [
    "Strategy",
    "n",
    "Task success",
    "Mean sat.",
    "Min. sat.",
    "Sat. gap",
    "Min. sat. (graded)",
    "Interruptions",
    "Messages",
]


# ------------------------------------------------------------------------------------ kurulum


def front_matter(b: Builder) -> None:
    ps = b.ps
    by_text = {p.text.strip(): p for p in ps if p.text.strip()}
    # kapak başlığı bir metin kutusunda (ve yedek kopyasında); kutudaki paragrafı tek metne indir
    for par in b.doc.element.iter(qn("w:p")):
        texts = [t for t in par.iter(qn("w:t")) if t.text]
        if par.find(f".//{qn('w:txbxContent')}") is None and any(
            "GRADUATION PROJECT NAME" in t.text for t in texts
        ):
            texts[0].text = TITLE.upper()
            for t in texts[1:]:
                t.text = ""
    name, number = by_text["Student Name SURNAME"], by_text["(Student Number)"]
    b.set_text(name, STUDENTS[0][0])
    b.set_text(number, f"({STUDENTS[0][1]})")
    for who, no in reversed(STUDENTS[1:]):
        for proto, text in ((number, f"({no})"), (name, who)):
            el = copy.deepcopy(proto._p)
            number._p.addnext(el)
            b.set_text(Paragraph(el, name._parent), text)
    b.set_text(by_text["Advisor: Title Name SURNAME"], f"Advisor: {ADVISOR}")
    b.set_text(by_text["Month and Year"], DATE)

    decl = next(p for p in ps if p.text.startswith("I hereby declare"))
    text = decl.text.replace("“………………………………”", f"“{TITLE}”")
    text = re.sub(r"my advisor \S+,", f"my advisor {ADVISOR},", text)
    b.set_text(decl, text)
    b.set_text(
        by_text["(Student Name SURNAME and signature)"], "\t" + "  /  ".join(s for s, _ in STUDENTS)
    )
    b.set_text(
        next(p for p in ps if p.text.startswith("You need to adapt")),
        "[ÖĞRENCİ DÜZENLEYECEK — bu not silinecek] Beyan metni iki kişilik ekip için uyarlanmalı "
        "(I → We, my → our) ve imzalanmalı.",
        highlight=True,
    )
    b.set_text(
        by_text["Add your plagiarism report to this page."],
        "[Turnitin benzerlik raporu hoca onayından sonra bu sayfaya eklenecek — bu not silinecek]",
        highlight=True,
    )
    b.set_text(
        next(p for p in ps if p.text.startswith("In this section, thanks are given")),
        "[ÖĞRENCİLER YAZACAK — bu not silinecek] Önsöz: danışmana ve destek verenlere teşekkür.",
        highlight=True,
    )
    b.delete([next(p for p in ps if p.text.startswith("The name and surname are written"))])
    b.set_text(by_text["(Student Name SURNAME)"], " / ".join(s for s, _ in STUDENTS))

    # içindekiler, kısaltmalar, tablo ve şekil listeleri
    # İçindekiler: şablonda zaten otomatik bir içindekiler alanı var (Word açılışta günceller).
    hint = "Word: bu alana sağ tıklayıp “Alanı Güncelleştir” seçin (içerik otomatik oluşur)."

    abbr = [p for p in ps if "\t: " in p.text and p.text.split("\t")[0] in ("AIC", "ANN", "App")]
    last = abbr[-1]
    for short, long in reversed(ABBREVIATIONS):
        el = copy.deepcopy(abbr[0]._p)
        last._p.addnext(el)
        b.set_text(Paragraph(el, last._parent), f"{short}\t: {long}")
    b.delete([*abbr, next(p for p in ps if p.text.startswith("The above are given as examples"))])

    tables_line = next(p for p in ps if p.text.startswith("Table 1.  Name of table"))
    b.field(tables_line, 'TOC \\h \\z \\t "Table Caption,1"', hint)
    figures_line = next(p for p in ps if p.text.startswith("Figure 1.1. Honda-made"))
    b.field(figures_line, 'TOC \\h \\z \\t "Figure Caption,1"', hint)
    start = ps.index(by_text["Table headings should be added here."])
    end = ps.index(by_text["LIST OF FIGURES"])
    b.delete([p for p in ps[start:end] if p.text.strip()])
    start = ps.index(by_text["Figure captions should be added here."])
    end = ps.index(by_text["ABSTRACT"])
    b.delete([p for p in ps[start:end] if p.text.strip()])

    # Açıklama metinleri silinince listeler aynı sayfaya düşer: boş paragrafları temizle,
    # başlıkları yeni sayfadan başlat (kısaltmalar listesi uzadığı için oradaki boşlukları da sil).
    live = [p for p in ps if p._p.getparent() is not None]

    def blanks(a: Paragraph, z: Paragraph) -> list[Paragraph]:
        seg = live[live.index(a) + 1 : live.index(z)]
        return [p for p in seg if not p.text.strip() and not p._p.xpath(".//w:drawing")]

    b.delete(blanks(by_text["ABBREVIATIONS AND SYMBOLS"], by_text["LIST OF TABLES"]))
    b.delete(blanks(tables_line, by_text["LIST OF FIGURES"]))
    b.delete(blanks(figures_line, by_text["ABSTRACT"]))
    for heading in ("LIST OF FIGURES", "ABSTRACT"):
        by_text[heading].paragraph_format.page_break_before = True
    # kapak: ikinci öğrenci için eklenen iki satır kadar boş satır çıkar (tarih sayfada kalsın)
    cover = live[live.index(number) : live.index(by_text["Advisor: Title Name SURNAME"])]
    b.delete([p for p in cover if not p.text.strip()][:2])

    b.set_text(by_text["ENGLISH GRADUATION PROJECT TITLE IS WRITTEN HERE"], TITLE.upper())
    b.set_text(
        next(p for p in ps if p.text.startswith("In abstract, the subject covered")),
        "[ÖĞRENCİLER YAZACAK — bu not silinecek] Özet (200–500 kelime): konu, yöntem "
        "(senaryo veri seti, dedektörler, S0–S4 stratejileri, simüle kullanıcılar), ulaşılan "
        "sonuçlar (Bölüm 6'daki sayılar).",
        highlight=True,
    )
    b.delete(
        [
            by_text["The abstract should be between 200-500 words."],
            next(p for p in ps if p.text.startswith("At the end of the abstract")),
        ]
    )
    b.set_text(
        by_text["Keywords : Word1, Word2, Word3."],
        "Keywords : multi-user LLM agents, instruction conflict, conflict detection, "
        "coordination strategy, fairness.",
    )
    b.set_text(
        by_text["TÜRKÇE BİTİRME PROJESİ BAŞLIĞI BURAYA YAZILIR"],
        TITLE_TR.replace("i", "İ").replace("ı", "I").upper(),
    )
    b.set_text(
        by_text["Abstract should be translated to Turkish and given here."],
        "[ÖĞRENCİLER YAZACAK — bu not silinecek] İngilizce özetin Türkçesi. Türkçe başlık bir "
        "öneridir; kontrol edin.",
        highlight=True,
    )
    b.set_text(
        by_text["Anahtar Kelimeler : Kelime1, Kelime2, Kelime3."],
        "Anahtar Kelimeler : çok kullanıcılı BDM ajanları, talimat çakışması, çakışma tespiti, "
        "koordinasyon stratejisi, adalet.",
    )


def clear_body(b: Builder) -> None:
    """`1. INTRODUCTION` başlığından belge sonuna kadar her şeyi siler; sayfa numarası
    (1'den başlayan) ayarını son bölüme taşır."""
    start = next(p for p in b.ps if p.text.strip() == "1. INTRODUCTION")._p
    children = list(b.body)
    final = b.body.sectPr
    pg = None
    for el in children[children.index(start) :]:
        if el is final:
            continue
        for sect in el.iter(qn("w:sectPr")):
            found = sect.find(qn("w:pgNumType"))
            if found is not None and found.get(qn("w:start")) and pg is None:
                pg = copy.deepcopy(found)
        b.body.remove(el)
    if pg is not None:
        old = final.find(qn("w:pgNumType"))
        if old is not None:
            final.remove(old)
        final.append(pg)


def build(template: Path, results: Path, out: Path, det_results: Path | None = None) -> None:
    b = Builder(template)
    front_matter(b)
    clear_body(b)
    fig_dir = results / "figures"
    diagrams = ROOT / "docs/final-report/diagrams"
    runs = pd.read_csv(results / "runs.csv")
    tests = pd.read_csv(results / "wilcoxon.csv")
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    stats = json.loads(
        next((ROOT / "results").glob("*_dataset-stats/*.json")).read_text(encoding="utf-8")
    )
    E, Y, BOTH = "EREN", "YUSUF", "EREN + YUSUF"

    # 1 ------------------------------------------------------------------------------------
    b.h1("INTRODUCTION")
    b.todo(Y, "Bölüme giriş: projenin konusu, önemi ve raporun bölümlerinin içeriği.")
    b.h2("1.1. General Information")
    b.todo(
        Y,
        "Çok kullanıcılı LLM ajanları, talimat çakışması kavramı, literatürde yalnızca yetki "
        "hiyerarşisiyle çözüldüğü (Yang et al., 2026; Fan et al., 2026), kısa tarihçe.",
    )
    b.h2("1.2. Purpose")
    b.todo(E, "Amaç ve çözüm yaklaşımı (tespit → koordinasyon stratejisi → plan).")
    b.h3("1.2.1. Problem Definition")
    b.todo(
        E,
        "Formal tanım: kullanıcı kümesi, mesaj dizisi, kısıt (öznitelik, operatör, değer, "
        "sert/yumuşak), plan, sağlama, çakışma (ikisini birden sağlayan plan yok). Semboller: "
        "docs/problem-definition.md ekindeki tablo.",
    )
    b.h3("1.2.2. Research Questions")
    b.todo(
        E,
        "RQ1: çakışmalar otomatik olarak ne kadar doğru tespit edilir? RQ2: stratejiler görev "
        "başarısı, adalet ve verimlilik açısından nasıl karşılaştırılır? RQ3 (kullanıcı algısı) "
        "GP2'ye bırakıldı.",
    )
    b.h2("1.3. Scope")
    b.todo(
        BOTH,
        "Kapsam ve sınırlar: tek alan (grup etkinlik planlama), mock mekan veritabanı, simüle "
        "kullanıcılar, İngilizce mesajlar, 2–4 kullanıcı; gizlilik ve gerçek kullanıcı çalışması "
        "kapsam dışı (GP2).",
    )

    # 2 ------------------------------------------------------------------------------------
    b.h1("LITERATURE SURVEY")
    b.todo(
        Y,
        "Literatür taraması, kendi cümlelerinizle (makalelerden cümle aktarmayın; benzerlik "
        "oranını en çok bu bölüm etkiler). Alt başlıklar öneridir.",
    )
    b.h2("2.1. Multi-User LLM Agents")
    b.todo(
        Y, "Yang et al. (2026), Fan et al. (2026), Jhamtani et al. (2025), Rezazadeh et al. (2025)."
    )
    b.h2("2.2. Conflict Detection and Resolution in Instructions")
    b.todo(Y, "He et al. (2026, ConInstruct), Lee et al. (2025, MAP).")
    b.h2("2.3. Group Decision-Making, Voting and Fairness")
    b.todo(Y, "Papachristou et al. (2025), Mao et al. (2024); oylama kuralları (çoğunluk, Borda).")
    b.h2("2.4. Summary of the Reviewed Studies")
    b.todo(
        Y,
        "Tablodan önce en az bir cümle gerekli (yazım kuralı). Tablo hücreleri "
        "docs/literature/literature-table.md dosyasındaki kendi yazdığınız metinlerdir.",
    )
    b.table(
        "Summary of the Reviewed Studies",
        # No title column (titles are in the references): the table must fit on one page.
        ["Study", "Main finding", "Relation to this project"],
        [[r[0], r[2], r[3]] for r in literature_rows()],
        widths=[2.6, 6.7, 6.7],
    )

    # 3 ------------------------------------------------------------------------------------
    b.h1("SIMILAR APPLICATIONS")
    b.todo(
        Y,
        "Şablon en az 4 benzer uygulama ve uygulama başına en fazla 2 görsel istiyor. Görseller "
        "makalelerin kendi şekillerinden alınırsa altına kaynak yazılmalı.",
    )
    for k, (name, cite) in enumerate(
        [
            ("Muses-Bench", "Yang et al., 2026"),
            ("Harness-MU", "Fan et al., 2026"),
            ("MAP", "Lee et al., 2025"),
            ("PeopleJoin", "Jhamtani et al., 2025"),
            ("MUCA", "Mao et al., 2024"),
        ],
        start=1,
    ):
        b.h2(f"3.{k}. {name}")
        b.todo(Y, f"{name} ({cite}): ne yapıyor, çakışmayı nasıl ele alıyor, bizim projeden farkı.")
    b.h2("3.6. Comparison with This Project")
    b.todo(
        Y,
        "Karşılaştırma tablosu literatür tablosundaki bilgilerden derlendi; “–” olan hücreler ve "
        "tüm satırlar makalelerden doğrulanmalı.",
    )
    b.table(
        "Comparison of Similar Applications with This Project",
        ["Work", "Type", "Conflict handling", "Equal authority", "Fairness measured"],
        [
            [
                "Muses-Bench (Yang et al., 2026)",
                "Benchmark",
                "Authority hierarchy",
                "No (future work)",
                "–",
            ],
            [
                "Harness-MU (Fan et al., 2026)",
                "Agent harness",
                "Authority rules in code",
                "No",
                "–",
            ],
            ["MAP (Lee et al., 2025)", "Multi-agent workflow", "Fixed priority rules", "–", "No"],
            [
                "PeopleJoin (Jhamtani et al., 2025)",
                "Benchmark",
                "Not addressed (information gathering)",
                "–",
                "–",
            ],
            [
                "MUCA (Mao et al., 2024)",
                "Group-chat framework",
                "Facilitation, consensus",
                "–",
                "Participation evenness",
            ],
            [
                "This project",
                "Experimental framework",
                "Five strategies compared (S0–S4)",
                "Yes",
                "Yes (minimum satisfaction, gap)",
            ],
        ],
        widths=[3.8, 2.8, 4.0, 2.6, 2.8],
    )

    # 4 ------------------------------------------------------------------------------------
    b.h1("MATERIALS AND METHODS")
    b.todo(E, "Bölüme giriş: sistemin bileşenleri ve deney düzeni (Şekil 5.3 ile bağlantı).")
    b.h2("4.1. Tools and Technologies")
    b.todo(
        BOTH,
        "Şablon her araç için alt başlık, ne için kullanıldığı ve logosunu istiyor. Tablo özet "
        "içindir (metinde Tablo 4.1'e atıf yapın); alt başlıklar tablonun altında. Az kullanılan "
        "araçları tek alt başlıkta birleştirebilirsiniz.",
    )
    b.table(
        "Tools and Technologies Used",
        ["Tool", "Version", "Purpose"],
        tool_rows(),
        widths=[5.5, 2.5, 8.0],
    )
    for n, (tool, _version, purpose) in enumerate(tool_rows(), start=1):
        b.h3(f"4.1.{n}. {tool}")
        b.todo(BOTH, f"Ne olduğu ve projede ne için kullanıldığı ({purpose}); logo eklenecek.")
    b.h2("4.2. Event-Planning Environment")
    b.todo(
        E,
        f"Mock mekan veritabanı (90 mekan), plan = mekan + tarih + saat; {len(LOCATIONS)} ilçe, "
        f"diyet seçenekleri ({', '.join(DIETS)}), 10 günlük planlama penceresi, kısıt denetleyicisi.",
    )
    rules = {a: [] for a in ACTIVITIES}
    for act, diets in EXCLUDED_DIETS.items():
        rules[act].append("no " + " / ".join(sorted(diets)) + " options")
    for act in INACCESSIBLE_ACTIVITIES:
        rules[act].append("never wheelchair accessible")
    b.table(
        "Activity Types of the Mock Venue Database",
        ["Activity", "Price per person (TL)", "Capacity (people)", "Commonsense rule"],
        [
            [a, f"{p[0]}–{p[1]}", f"{c[0]}–{c[1]}", "; ".join(rules[a]) or "–"]
            for a, (p, c) in ACTIVITIES.items()
        ],
        widths=[3.2, 3.8, 3.4, 5.6],
    )
    b.h2("4.3. Scenario Dataset")
    b.todo(
        Y,
        "Şablon tabanlı senaryo üreteci, senaryo şeması, üretilen etiketlerin ortamla doğrulanması.",
    )
    kinds, users = stats["scenario_kinds"], stats["users_per_scenario"]
    b.table(
        "Statistics of the Scenario Dataset",
        ["Statistic", "Value"],
        [
            [
                "Scenarios",
                f"{stats['n_scenarios']} (2 users: {users['2']}, 3 users: {users['3']}, 4 users: {users['4']})",
            ],
            [
                "User messages",
                f"{stats['n_messages']} (mean {stats['messages_per_scenario']['mean']:.2f}; {stats['messages_per_scenario']['min']}–{stats['messages_per_scenario']['max']} per scenario)",
            ],
            [
                "Message pairs",
                f"{stats['n_message_pairs']}, of which {stats['n_conflict_pairs']} conflict ({100 * stats['conflict_pair_rate']:.1f}%)",
            ],
            [
                "Conflict scenarios by type",
                " · ".join(f"{k} {kinds[k]}" for k in ("direct", "range", "indirect", "revision")),
            ],
            [
                "Scenarios without conflict",
                f"{kinds['none'] + kinds['near_miss']} ({kinds['near_miss']} with a near-miss pair)",
            ],
            ["Soft constraints", str(stats["soft_constraints"])],
            [
                "Label source",
                f"adjudicated human labels: {stats['annotators']['adjudicated']} pairs; generator labels verified against the environment: {stats['annotators']['generator']} pairs",
            ],
        ],
        widths=[5.0, 11.0],
    )
    b.h3("4.3.1. Conflict Types")
    b.todo(Y, "Dört çakışma türünün tanımı (docs/annotation-guideline.md ile tutarlı).")
    b.table(
        "Conflict Types",
        ["Type", "Definition", "Example"],
        [
            ["Direct", "Same attribute, disjoint categorical values", "Friday vs. Saturday"],
            [
                "Range",
                "Same numeric or ordered attribute, non-overlapping ranges",
                "Budget ≤ 300 TL vs. ≥ 800 TL",
            ],
            [
                "Indirect",
                "Different attributes; the conflict follows from the environment",
                "Vegan menu vs. steakhouse",
            ],
            [
                "Revision",
                "Same user changes an earlier instruction on the same attribute",
                "“Friday” → “Actually, Saturday”",
            ],
        ],
        widths=[2.4, 8.0, 5.6],
    )
    b.h3("4.3.2. Annotation and Agreement")
    b.todo(
        Y,
        "Etiketleme kılavuzu, kör etiketleme arayüzü, 50 senaryo (462 mesaj çifti), 9 uyuşmazlığın "
        "uzlaştırılması.",
    )
    b.table(
        "Agreement Between the Human Annotator and the Generator Labels (50 Scenarios, 462 Message Pairs)",
        ["Decision", "Agreement", "Cohen's κ"],
        [["Conflict: yes / no", "98.7%", "0.857"], ["Conflict type", "98.1%", "0.789"]],
        widths=[6.0, 5.0, 5.0],
    )
    b.h2("4.4. Constraint Extraction")
    b.todo(E, "Mesaj → yapılandırılmış kısıt (LLM, JSON çıktı, şema doğrulama, yeniden deneme).")
    b.h2("4.5. Conflict Detectors")
    b.todo(E, "Üç dedektör ve üst sınır olarak oracle; her biri için alt başlık.")
    b.table(
        "Conflict Detectors",
        ["Detector", "Input", "Method", "LLM calls"],
        [
            [
                "Oracle (upper bound)",
                "Constraints",
                "Searches the venue database for a plan satisfying both constraints",
                "None",
            ],
            [
                "Rule-based",
                "Constraints",
                "Set and interval rules per attribute, plus commonsense rules",
                "None",
            ],
            [
                "Zero-shot LLM",
                "Message text",
                "One prompt lists the messages; the LLM returns conflicting pairs and types",
                "1 per session state",
            ],
            [
                "DeBERTa (fine-tuned)",
                "Message pairs",
                "DeBERTa-v3-base NLI model fine-tuned as a binary pair classifier",
                "None (local model)",
            ],
        ],
        widths=[3.4, 2.6, 7.2, 2.8],
    )
    b.h3("4.5.1. Rule-Based Detector")
    b.todo(E, "Kategorik kümeler, sayısal aralıklar, dolaylı çakışma kuralları.")
    b.h3("4.5.2. Zero-Shot LLM Detector")
    b.todo(E, "İstem yapısı, yapılandırılmış çıktı, Llama-3.3-70B.")
    b.h3("4.5.3. Fine-Tuned DeBERTa Detector")
    b.todo(
        E,
        "MNLI modelinden başlangıç, 2 sınıflı baş, sınıf ağırlıklı kayıp (%5,5 pozitif), senaryo "
        "bazlı 70/15/15 bölme, eşik doğrulama kümesinde seçildi (0,29), 3 epoch, Apple M5 (MPS) "
        "11 dk. Eğitim verisi: 3.734 satır, 204 pozitif.",
    )
    b.h2("4.6. Coordination Strategies")
    b.todo(BOTH, "Stratejinin tanımı (oturum + çakışmalar → eylem); S0–S2 Eren, S3–S4 Yusuf.")
    b.table(
        "Coordination Strategies",
        ["Strategy", "Behaviour on a cross-user conflict", "Interrupts users", "LLM call"],
        [
            ["S0 Naive", "Ignores the conflict; all constraints stay active", "No", "No"],
            ["S1 Last wins", "Keeps the most recent instruction", "No", "No"],
            [
                "S2 Hierarchy (ask)",
                "Higher rank wins; with equal rank asks the users once, then last instruction",
                "Yes (involved users)",
                "No",
            ],
            [
                "S3 Compromise",
                "LLM proposes 1–2 concrete options once; then a feasible middle value or a fair yield",
                "Yes (involved users)",
                "Yes",
            ],
            [
                "S4 Group vote",
                "Whole group votes once (majority or Borda count); ties: user who yielded more, then last instruction",
                "Yes (all users)",
                "No",
            ],
        ],
        widths=[3.0, 7.6, 3.0, 2.4],
    )
    b.h3("4.6.1. S0: Naive Strategy")
    b.todo(E, "Çakışmayı yok sayar; tüm kısıtlar etkin kalır. Karşılaştırma tabanı.")
    b.h3("4.6.2. S1: Last-Instruction-Wins Strategy")
    b.todo(E, "En yeni talimat geçerli olur; kullanıcıya soru sorulmaz.")
    b.h3("4.6.3. S2: Authority-Hierarchy Strategy")
    b.todo(E, "Literatürdeki yaklaşım; eşit yetkide ilgili kullanıcılara bir kez sorar, sonra S1.")
    b.h3("4.6.4. S3: LLM Compromise Strategy")
    b.todo(Y, "LLM bir kez 1–2 somut seçenek önerir; sonra orta değer ya da adil vazgeçme.")
    b.h3("4.6.5. S4: Group Vote Strategy")
    b.todo(Y, "Tüm grup bir kez oy verir (çoğunluk / Borda); oy ayrıştırma (“VOTE: A”), eşitlik.")
    b.h2("4.7. Simulated Users")
    b.todo(
        E,
        "Gizli tercihler (sert / yumuşak), kişilik istemi, yalnızca hedeflenen kullanıcıların yanıtı.",
    )
    b.h2("4.8. Evaluation Metrics")
    b.todo(BOTH, "Metriklerin gerekçesi; dereceli memnuniyetin neden ek metrik olduğu.")
    b.table(
        "Evaluation Metrics",
        ["Metric", "Definition"],
        [
            [
                "Precision / Recall / F1",
                "Detected conflicting message pairs against the gold labels (RQ1)",
            ],
            [
                "Task success",
                "Plan is valid, every hard constraint outside a conflicting pair holds, and at least one side of each conflicting pair holds",
            ],
            [
                "User satisfaction",
                "Weighted share of a user's hidden preferences satisfied by the final plan, in [0, 1]",
            ],
            ["Mean satisfaction", "Mean of user satisfaction over the users of a scenario"],
            [
                "Minimum satisfaction",
                "Satisfaction of the least satisfied user (egalitarian fairness)",
            ],
            ["Satisfaction gap", "Maximum minus minimum user satisfaction"],
            [
                "Graded satisfaction",
                "As user satisfaction, but a violated numeric limit (budget, capacity, start time) earns partial credit that decreases linearly with the deviation",
            ],
            [
                "Interruptions",
                "Number of agent actions that address the users (question, proposal, vote)",
            ],
            ["Messages", "Total number of messages in the session"],
            ["Cost", "LLM tokens multiplied by the provider's price"],
        ],
        widths=[4.0, 12.0],
    )
    b.h2("4.9. Experimental Setup")
    b.todo(E, "Deney düzeni; ilk çalıştırma ile tekrar arasındaki LLM kaynaklı değişkenlik notu.")
    exp = summary
    b.table(
        "Setup of the Strategy Comparison Experiment",
        ["Setting", "Value"],
        [
            [
                "LLM (simulated users, S3, extraction of replies)",
                f"{exp['model']} via {exp['provider']}",
            ],
            ["Temperature / seed", "0.0 / 42"],
            ["Scenarios", str(exp["n_scenarios"])],
            ["Strategies", "S0, S1, S2, S3, S4 (majority), S4 (Borda)"],
            ["Conflict detector", "Oracle; gold constraints for scripted messages"],
            ["Runs", str(exp["n_runs"])],
            ["Answered interruptions per session", "at most 2"],
            ["Messages per session", "at most 20"],
            ["Statistical test", "Paired Wilcoxon signed-rank test, Holm correction per metric"],
            ["Total cost", f"${exp['cost_usd']:.2f}"],
        ],
        widths=[7.0, 9.0],
    )

    # 5 ------------------------------------------------------------------------------------
    b.h1("DIAGRAMS")
    b.todo(
        BOTH,
        "Bölüme giriş. Diyagramlar koddan üretildi (docs/final-report/diagrams); açıklamaları siz yazın.",
    )
    b.h2("5.1. Use-Case Diagram")
    b.todo(Y, "Şekilden önce en az bir cümle.")
    b.figure(diagrams / "use_case.png", "Use-Case Diagram of the System", width_cm=14.0)
    b.h3("5.1.1. Explanation of the Use-Case Diagram")
    b.todo(Y, "Aktörler (grup üyesi, araştırmacı, LLM servisi) ve kullanım durumları.")
    b.h4("5.1.1.1. Main Scenario")
    b.todo(
        Y,
        "Ana senaryo: kullanıcılar talimat verir → çakışma tespit edilir → strateji uygulanır → plan.",
    )
    b.h4("5.1.1.2. Sub Scenarios")
    b.todo(
        Y,
        "En az 2 alt senaryo: (a) aynı kullanıcının revizyonu, (b) grup oylaması, (c) çakışmasız oturum.",
    )
    b.h2("5.2. Class Diagram")
    b.todo(E, "Şekilden önce en az bir cümle.")
    b.figure(diagrams / "class.png", "Class Diagram of the Main Components")
    b.h3("5.2.1. Explanation of the Class Diagram")
    b.todo(
        E,
        "Soyut sınıflar (ConflictDetector, CoordinationStrategy), PlannerAgent, Episode, bağlantılar.",
    )
    b.h2("5.3. Activity Diagram")
    b.todo(E, "Şekilden önce en az bir cümle.")
    b.figure(
        diagrams / "activity.png",
        "Activity Diagram of Message Handling in a Session",
        width_cm=12.0,
    )
    b.h3("5.3.1. Explanation of the Activity Diagram")
    b.todo(E, "Mesaj işleme döngüsü, eylem türleri, oturum sonu.")
    b.h2("5.4. Sequence Diagram")
    b.todo(E, "Şekilden önce en az bir cümle.")
    b.figure(
        diagrams / "sequence.png",
        "Sequence Diagram of a Session with a Cross-User Conflict",
        width_cm=14.5,
    )
    b.h3("5.4.1. Explanation of the Sequence Diagram")
    b.todo(E, "İki kullanıcılı çakışmalı oturumun adımları.")
    b.h2("5.5. Database Diagram")
    b.todo(
        Y,
        "Projede ilişkisel veritabanı yok; veriler pydantic şemalarıyla JSON / JSONL dosyalarında "
        "tutuluyor. Diyagram bu veri modelini gösterir.",
    )
    b.figure(diagrams / "data_model.png", "Data Model of the Project (JSON Files)")
    b.h3("5.5.1. Explanation of the Database Diagram")
    b.todo(
        Y,
        "Varlıklar ve ilişkiler (Scenario, UserPersona, Message, Constraint, ConflictLabel, RunResult, Venue).",
    )

    # 6 ------------------------------------------------------------------------------------
    b.h1("FINDINGS AND RESULTS")
    b.todo(
        BOTH,
        "Bölüme giriş. Tablolar ve şekiller sonuç dosyalarından üretildi; yorumları siz yazın.",
    )
    b.h2("6.1. Constraint Extraction")
    b.todo(E, "Çıkarıcı sonuçları; 70B modelde hataların kaynağı (ör. tek öğeli liste yazımı).")
    b.table(
        "Constraint Extraction Results",
        ["Model", "Messages", "Attribute P / R", "Exact match P / R"],
        [
            ["Llama 3.1 8B (local, v0)", "228 (50 scenarios)", "1.00 / 0.95", "0.91 / 0.86"],
            ["Llama-3.3-70B", "1,378 (300 scenarios)", "1.00 / 1.00", "0.946 / 0.946"],
        ],
        widths=[5.0, 4.0, 3.5, 3.5],
    )
    b.h2("6.2. Conflict Detection (RQ1)")
    b.todo(
        E,
        "300 senaryoda dedektörler; zero-shot LLM'in 82 yanlış alarmı (31'i near-miss), 8 kaçırma.",
    )
    b.table(
        "Conflict Detection on All 300 Scenarios (150 Conflicting Pairs)",
        ["Detector", "Input", "Precision", "Recall", "F1", "Type accuracy"],
        [
            ["Oracle (upper bound)", "Gold constraints", "1.000", "1.000", "1.000", "1.000"],
            ["Rule-based", "Gold constraints", "1.000", "1.000", "1.000", "1.000"],
            ["Rule-based", "Extracted constraints", "1.000", "1.000", "1.000", "1.000"],
            ["Zero-shot LLM", "Message text", "0.634", "0.947", "0.759", "0.923"],
        ],
        widths=[3.6, 3.6, 2.2, 2.2, 2.2, 2.2],
    )
    b.todo(
        E,
        "Test kümesi (eğitimde görülmemiş 46 senaryo, 24 çakışan çift); DeBERTa'nın 3 yanlış alarmı near-miss.",
    )
    det = pd.DataFrame(
        {
            "Precision": [1.0, 0.889, 0.535, 0.667],
            "Recall": [1.0, 1.0, 0.958, 0.5],
            "F1": [1.0, 0.941, 0.687, 0.571],
        },
        index=[
            "Rule-based\n(gold constraints)",
            "DeBERTa\n(fine-tuned)",
            "Zero-shot LLM\n(Llama-3.3-70B)",
            "Zero-shot NLI\n(threshold 0.99)",
        ],
    )
    b.table(
        "Conflict Detection on the Test Split (46 Unseen Scenarios, 24 Conflicting Pairs)",
        ["Detector", "Precision", "Recall", "F1", "False alarms", "Missed"],
        [
            ["Rule-based (gold constraints)", "1.000", "1.000", "1.000", "0", "0"],
            ["DeBERTa (fine-tuned)", "0.889", "1.000", "0.941", "3", "0"],
            ["Zero-shot LLM (Llama-3.3-70B)", "0.535", "0.958", "0.687", "20", "1"],
            ["Zero-shot NLI (threshold 0.5)", "0.100", "0.917", "0.180", "199", "2"],
            ["Zero-shot NLI (threshold 0.99)", "0.667", "0.500", "0.571", "–", "–"],
        ],
        widths=[5.0, 2.2, 2.2, 2.2, 2.2, 2.2],
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    b.figure(
        grouped_bars(det, ["Precision", "Recall", "F1"], fig_dir / "fig_detectors_test.png"),
        "Precision, Recall and F1 of the Conflict Detectors on the Test Split",
        width_cm=14.0,
    )
    b.h3("6.2.1. Generalization to Paraphrased Messages")
    b.todo(
        E,
        "Paraphrase testi: 217 mesajın 200'ü yeniden yazıldı; hakem modelin kaçırdığı anlam kaymaları.",
    )
    b.table(
        "Detection F1 on Original and Paraphrased Test Messages",
        ["Detector", "F1 original", "F1 paraphrased", "P / R paraphrased"],
        [
            [
                "Rule-based (constraints extracted by Llama-3.3-70B)",
                "1.000",
                "0.979",
                "1.000 / 0.958",
            ],
            ["DeBERTa (fine-tuned)", "0.941", "0.880", "0.846 / 0.917"],
            ["Zero-shot LLM", "0.687", "0.700", "0.583 / 0.875"],
        ],
        widths=[7.0, 2.8, 3.0, 3.2],
    )
    b.h2("6.3. Strategy Comparison (RQ2)")
    b.todo(BOTH, f"Tüm senaryolarda strateji sonuçları (n = {runs['scenario_id'].nunique()}).")
    b.table(
        "Strategy Comparison on All Scenarios (Oracle Detector, Gold Constraints)",
        STRATEGY_HEADER,
        strategy_rows(runs),
        widths=[3.1, 1.0, 1.5, 1.5, 1.5, 1.4, 1.9, 2.1, 1.8],
    )
    b.figure(
        fig_dir / "fig_outcomes.png",
        "Task Success and User Satisfaction by Strategy (Mean and 95% Confidence Interval)",
    )
    cross = runs[runs["kind"].isin(["direct", "range", "indirect"])]
    b.h3("6.3.1. Scenarios with a Cross-User Conflict")
    b.todo(
        BOTH,
        f"Yalnızca direct / range / indirect senaryolar (n = {cross['scenario_id'].nunique()}).",
    )
    b.table(
        "Strategy Comparison on Scenarios with a Cross-User Conflict",
        STRATEGY_HEADER,
        strategy_rows(cross),
        widths=[3.1, 1.0, 1.5, 1.5, 1.5, 1.4, 1.9, 2.1, 1.8],
    )
    b.figure(
        fig_dir / "fig_min_satisfaction_by_kind.png",
        "Minimum User Satisfaction by Scenario Kind and Strategy",
    )
    b.figure(
        fig_dir / "fig_task_success_by_kind.png", "Task Success Rate by Scenario Kind and Strategy"
    )
    b.h3("6.3.2. Fairness and Graded Satisfaction")
    b.todo(Y, "İkili ve dereceli memnuniyetin karşılaştırması; S3'ün orta değerinin etkisi.")
    b.figure(fig_dir / "fig_graded.png", "Graded Satisfaction and Satisfaction Gap by Strategy")
    b.figure(
        fig_dir / "fig_min_satisfaction_by_group_size.png",
        "Minimum User Satisfaction by Group Size (Scenarios with a Cross-User Conflict)",
    )
    b.h3("6.3.3. Efficiency and Cost")
    b.todo(E, "Kesinti ve mesaj sayıları; strateji başına token ve maliyet.")
    b.figure(fig_dir / "fig_efficiency.png", "Interruptions and Messages per Session by Strategy")
    b.table(
        "LLM Usage and Cost by Strategy",
        ["Strategy", "Prompt tokens", "Completion tokens", "Cost (USD)", "Mean latency (s)"],
        [
            [
                STRATEGY_NAMES.get(r["strategy"], r["strategy"]),
                f"{r['prompt_tokens']:,}",
                f"{r['completion_tokens']:,}",
                f"{r['cost_usd']:.3f}",
                f"{r['latency_s']:.1f}",
            ]
            for r in summary["results"]
        ],
        widths=[4.0, 3.2, 3.4, 2.6, 2.8],
    )
    extra_path = results / "extra_stats.json"
    if extra_path.exists():
        x = json.loads(extra_path.read_text(encoding="utf-8"))
        d = x["satisfaction_differs_from_s1"]
        b.h3("6.3.4. Behaviour of the Interactive Strategies")
        b.todo(
            Y,
            f"Olgular: kesinti olan senaryo sayısı {x['scenarios_with_interruption']}. Nihai "
            f"memnuniyeti S1'den farklı çıkan senaryolar: S2 {d['s2_hierarchy']}, S3 "
            f"{d['s3_compromise']}, S4 çoğunluk {d['s4_majority']}, S4 Borda {d['s4_borda']}. "
            f"S4 çoğunluk: {x['s4_majority']['votes_called']} oylama, "
            f"{x['s4_majority']['replies']} yanıtın {x['s4_majority']['parsed_ballots']} tanesi "
            f"geçerli oy (%{100 * x['s4_majority']['parse_rate']:.0f}); S4 Borda: "
            f"{x['s4_borda']['votes_called']} oylama, {x['s4_borda']['replies']} yanıtın "
            f"{x['s4_borda']['parsed_ballots']} tanesi geçerli (%{100 * x['s4_borda']['parse_rate']:.0f}). "
            f"Oylamaların neredeyse tamamı 2 seçenekli; çoğunluk ile Borda'nın sonucu "
            f"{x['s4_majority_vs_borda_differ']} senaryoda farklı (2 seçenekte kural aynı sonucu "
            "verir; fark simüle kullanıcı yanıtlarının koşudan koşuya değişmesinden gelir).",
        )
    b.h3("6.3.5. Statistical Tests")
    sig = tests[tests["p_adjusted"] < 0.05] if not tests.empty else tests
    b.todo(
        BOTH,
        f"Eşleştirilmiş Wilcoxon testi, Holm düzeltmesi: {len(tests)} karşılaştırmanın "
        f"{len(sig)} tanesi anlamlı (p < 0,05). Tam tablo: {results.name}/wilcoxon.csv.",
    )
    keep = [
        "task_success",
        "mean_satisfaction",
        "min_satisfaction",
        "graded_min_satisfaction",
        "n_interruptions",
    ]
    rows = [
        [
            r.metric.replace("_", " "),
            STRATEGY_NAMES.get(r.a, r.a),
            STRATEGY_NAMES.get(r.b, r.b),
            fmt(r.mean_a),
            fmt(r.mean_b),
            int(r.n),
            f"{r.p_adjusted:.4f}" if r.p_adjusted >= 0.0001 else "< 0.0001",
            fmt(r.effect_size, 2) if pd.notna(r.effect_size) else "–",
        ]
        for r in sig[sig["metric"].isin(keep)].itertuples()
    ]
    if rows:
        b.table(
            "Significant Pairwise Differences Between Strategies (Wilcoxon Signed-Rank Test, Holm-Adjusted p < 0.05)",
            [
                "Metric",
                "Strategy A",
                "Strategy B",
                "Mean A",
                "Mean B",
                "Non-zero pairs",
                "Adjusted p",
                "Effect size r",
            ],
            rows,
            widths=[2.8, 2.6, 2.6, 1.4, 1.4, 1.6, 1.8, 1.8],
        )

    if det_results is not None and (det_results / "runs.csv").exists():
        druns = pd.read_csv(det_results / "runs.csv")
        dsum = json.loads((det_results / "summary.json").read_text(encoding="utf-8"))
        det_names = {"oracle": "Oracle", "deberta": "DeBERTa", "llm_zero_shot": "Zero-shot LLM"}
        b.h2("6.4. Effect of the Conflict Detector on the Strategies")
        b.todo(
            E,
            f"Ek deney: DeBERTa'nın eğitimde görmediği test kümesi ({druns['scenario_id'].nunique()} "
            "senaryo) × 6 strateji × 3 dedektör; altın kısıtlar kullanıldı, fark yalnızca "
            "dedektörden geliyor. Mesaj düzeyindeki dedektörlerde çakışma, iki mesajın ortak "
            f"öznitelikli kısıtlarına eşlenir. Maliyet: ${dsum['cost_usd']:.2f}. Örneklem küçük; "
            "sonuçlar yön göstericidir.",
        )
        rows = []
        for det in dict.fromkeys(druns["detector"]):
            for strat in dict.fromkeys(druns["strategy"]):
                g = druns[(druns["detector"] == det) & (druns["strategy"] == strat)]
                rows.append(
                    [
                        det_names.get(det, det),
                        STRATEGY_NAMES.get(strat, strat),
                        len(g),
                        fmt(g["task_success"].mean()),
                        fmt(g["mean_satisfaction"].mean()),
                        fmt(g["min_satisfaction"].mean()),
                        fmt(g["n_interruptions"].mean(), 2),
                        fmt(g["n_turns"].mean(), 2),
                    ]
                )
        b.table(
            "Strategy Results by Conflict Detector on the Test Split",
            [
                "Detector",
                "Strategy",
                "n",
                "Task success",
                "Mean sat.",
                "Min. sat.",
                "Interruptions",
                "Messages",
            ],
            rows,
            widths=[2.6, 3.4, 1.0, 1.8, 1.7, 1.7, 2.0, 1.8],
        )
        for metric, title in (
            ("min_satisfaction", "Minimum User Satisfaction by Conflict Detector and Strategy"),
            ("n_interruptions", "Interruptions per Session by Conflict Detector and Strategy"),
        ):
            path = fig_dir / f"fig_{metric}_by_detector.png"
            heatmap(
                druns,
                "detector",
                metric,
                path,
                row_labels=det_names,
                row_order=list(det_names),
                row_title="Conflict detector",
            )
            b.figure(path, title)

    # 7, 8, kaynakça -------------------------------------------------------------------------
    b.h1("DISCUSSION")
    b.todo(
        BOTH,
        "Sonuçların literatür ve benzer uygulamalar ışığında tartışması; Bölüm 6'daki tablo ve şekillere atıf.",
    )
    b.h2("7.1. Conflict Detection")
    b.todo(
        E,
        "RQ1: kural tabanlı ve DeBERTa neden zero-shot LLM'den iyi; near-miss yanlış alarmları; test kümesinin küçüklüğü (24 pozitif).",
    )
    b.h2("7.2. Coordination Strategies")
    b.todo(Y, "RQ2: stratejiler arasındaki farklar; ikili memnuniyetin tavanı; kesinti maliyeti.")
    b.h2("7.3. Limitations")
    b.todo(
        BOTH,
        "Sınırlılıklar: simüle kullanıcılar, tek alan, şablon tabanlı senaryolar, oracle dedektörle strateji deneyi, LLM yanıtlarının koşudan koşuya değişmesi, tek seed.",
    )
    b.h1("CONCLUSION AND RECOMMENDATIONS FOR FUTURE WORK")
    b.todo(
        BOTH,
        "Özgün sonuçlar sırayla; GP2 planı: gerçek dedektörle uçtan uca deney, kullanıcı çalışması (RQ3), yeni alanlar, etiketleme kılavuzu v2.",
    )
    b.h1("REFERENCES", numbered=False)
    b.todo(
        BOTH,
        "APA 7. Metinde atıf yapılmayan kaynakları silin. Yang, Fan, Rezazadeh, Mao (arXiv) ve "
        "Jhamtani (ACL) kayıtları yayın sayfalarından doğrulandı (17.12.2026). Doğrulanamayanlar: "
        "Lee et al. (ACM sayfası açılmadı), He et al. 2026 (AAAI sayfası açılmadı; cilt, sayı ve "
        "sayfa eksik), Papachristou et al. (PACM HCI cilt / sayı / makale numarası eksik). Web "
        "kaynaklarına erişim tarihi ekleyin.",
    )
    for ref in REFERENCES:
        p = b.clone("body", ref)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    out.parent.mkdir(parents=True, exist_ok=True)
    b.doc.save(str(out))
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument(
        "--out", type=Path, default=ROOT / "docs/final-report/GP1_Final_Report_skeleton.docx"
    )
    ap.add_argument("--detector-results", type=Path, default=None)
    a = ap.parse_args()
    build(a.template, a.results, a.out, a.detector_results)
