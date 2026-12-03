"""Results and small Word helpers shared by the report and supplement builders.

Numbers are read from reports/, so the documents cannot drift from the code.
"""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
STAGES = {"fresh": "Fresh", "semi_fresh": "Semi-fresh", "rotten": "Rotten"}


def read(name: str):
    return json.loads((REPORTS / name).read_text())


def results() -> dict:
    return {
        "eval": read("metrics.json"),
        "backbones": read("metrics/backbones.json"),
        "ablations": read("metrics/ablations.json"),
        "tuning": read("metrics/tuning.json"),
        "benchmark": read("metrics/benchmark.json"),
    }


def cloud_run() -> dict:
    """The recorded Cloud Run retraining job (docs/cloud/run-<id>/)."""
    folder = sorted((ROOT / "docs" / "cloud").glob("run-*"))[-1]
    history = json.loads((folder / "history.json").read_text())
    return {
        "id": folder.name.removeprefix("run-"),
        "best": json.loads((folder / "val_metrics.json").read_text()),
        "epochs": len(history),
        "seconds_per_epoch": sum(row["seconds"] for row in history) / len(history),
        "package": json.loads((folder / "model.json").read_text()),
    }


def by_run(rows: list) -> dict:
    return {row["run"]: row for row in rows}


class Writer:
    """A US Letter document with numbered figures and tables."""

    def __init__(self):
        self.document = Document()
        self.figures = self.tables = 0
        section = self.document.sections[0]
        section.page_width, section.page_height = Inches(8.5), Inches(11)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Inches(1))
        styles = self.document.styles
        styles["Normal"].font.name = "Calibri"
        styles["Normal"].font.size = Pt(11)
        styles["Normal"].paragraph_format.space_after = Pt(6)
        for name, size in (("Title", 20), ("Heading 1", 15), ("Heading 2", 12.5)):
            styles[name].font.name = "Calibri"
            styles[name].font.size = Pt(size)
            styles[name].font.color.rgb = RGBColor(0x11, 0x33, 0x55)
        self._page_numbers(section)

    @staticmethod
    def _page_numbers(section) -> None:
        paragraph = section.footer.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        paragraph._p.append(field)

    def title(self, text: str, byline: str) -> None:
        # Replace the library's placeholder file properties.
        properties = self.document.core_properties
        properties.author = properties.last_modified_by = "Changhyun Kim"
        properties.title, properties.comments = text, ""
        self.document.add_heading(text, level=0)
        self.document.add_paragraph(byline)

    def h1(self, text: str) -> None:
        self.document.add_heading(text, level=1)

    def h2(self, text: str) -> None:
        self.document.add_heading(text, level=2)

    def p(self, text: str, italic: bool = False) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.add_run(text).italic = italic

    def bullets(self, items: list, numbered: bool = False) -> None:
        for item in items:
            self.document.add_paragraph(item, style="List Number" if numbered else "List Bullet")

    def code(self, text: str) -> None:
        paragraph = self.document.add_paragraph()
        run = paragraph.add_run(text)
        run.font.name, run.font.size = "Courier New", Pt(9)

    def caption(self, text: str) -> None:
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(text)
        run.italic, run.font.size = True, Pt(9.5)

    def figure(self, path: Path, text: str, width: float = 6.5) -> None:
        self.figures += 1
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(str(path), width=Inches(width))
        self.caption(f"Figure {self.figures}. {text}")

    def table(self, header: list, rows: list, text: str, widths: list | None = None) -> None:
        self.tables += 1
        self.caption(f"Table {self.tables}. {text}")
        self.document.paragraphs[-1].paragraph_format.keep_with_next = True
        table = self.document.add_table(rows=1, cols=len(header))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for cell, name in zip(table.rows[0].cells, header):
            cell.text = str(name)
        for row in rows:
            for cell, value in zip(table.add_row().cells, row):
                cell.text = str(value)
        if widths:
            # LibreOffice reads the column grid, Word reads the cells: set both.
            table.autofit = False
            for column, width in zip(table.columns, widths):
                column.width = Inches(width)
        for row in table.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for index, cell in enumerate(row.cells):
                if widths:
                    cell.width = Inches(widths[index])
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(0)
                    for run in paragraph.runs:
                        run.font.size = Pt(9.5)
        # Keep the header with the first row, so it is not left alone at a page end.
        for cell in table.rows[0].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
        # Repeat the header when a table runs onto the next page.
        repeat = OxmlElement("w:tblHeader")
        table.rows[0]._tr.get_or_add_trPr().append(repeat)
        self.document.add_paragraph()

    def save(self, path: Path) -> None:
        self.document.save(path)
        print("wrote", path.relative_to(ROOT))
