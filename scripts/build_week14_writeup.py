"""Build the Week 14 baseline writeup from the frozen study evidence."""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "deliverables/NeuroDrive-Week14-Writeup.docx"


def main():
    metrics = json.loads(
        (
            ROOT / "deliverables/NeuroDrive-Visual-Presentation/evidence/offline-metrics.json"
        ).read_text()
    )
    scores = metrics["scores"]["test"]
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = Inches(0.6)
    sec.left_margin = sec.right_margin = Inches(0.7)
    sec.header_distance = sec.footer_distance = Inches(0.25)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2"):
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.color.rgb = RGBColor(0, 0, 0)
    normal = doc.styles["Normal"]
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.06
    normal.paragraph_format.space_after = Pt(5)
    doc.styles["Title"].font.size = Pt(22)
    doc.styles["Title"].paragraph_format.space_after = Pt(3)
    doc.styles["Heading 1"].font.size = Pt(11)
    doc.styles["Heading 1"].font.bold = True
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(8)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(3)
    doc.add_paragraph("NeuroDrive Week 14 Check In", "Title")
    p = doc.add_paragraph("CSC 2611 AI Tools   |   NeuroDrive project group   |   November 29 2026")
    p.runs[0].font.size = Pt(9)

    def section(title, text):
        doc.add_paragraph(title, "Heading 1")
        doc.add_paragraph(text)

    section(
        "Objective and completed work",
        (
            "We investigate whether classical and deep learning models can predict an "
            "expert’s normalized steering command from road-camera images. We have "
            "completed data collection, preprocessing, a minimally tuned CNN baseline "
            "and an initial model comparison. Our implementation uses locally recorded "
            "MetaDrive demonstrations. This changes the proposal’s planned Udacity "
            "dataset and will be discussed with the professor at the check-in."
        ),
    )
    section(
        "Data and preprocessing",
        (
            "The frozen corpus contains 7,229 retained frames across 14 procedural "
            "route identities: 8 training routes, 3 validation routes and 3 test "
            "routes. We keep neighboring frames together by splitting whole routes and "
            "exclude exact raw or processed image matches across partitions. We remove "
            "the top 30 image rows, resize RGB images to 96 × 48 pixels and normalize "
            "pixels to [−0.5, 0.5]. Inputs also include speed divided by 30 and one-hot"
            " navigation. Shared five-frame endpoints give all models the same 2,154 "
            "test decisions. Procedural routes can still share road motifs."
        ),
    )
    section(
        "Baseline model and measured performance",
        (
            "Our 30,329-parameter CNN uses three strided convolution layers with ELU "
            "activations, average pooling and dense layers to predict steering in [−1, "
            "1]. We train with AdamW at a learning rate of 0.001 and select checkpoints"
            " using validation route-macro MAE. The baseline’s best checkpoint is epoch"
            " 1. Route-macro MAE averages each route’s mean absolute error equally. "
            "RMSE weights larger errors more strongly. Both metrics use normalized "
            "steering-command units, not degrees."
        ),
    )
    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = [3.5, 1.8, 1.8]
    for c, w in zip(table.columns, widths, strict=False):
        c.width = Inches(w)
    for c, value in zip(
        table.rows[0].cells, ["Model", "Test route MAE ↓", "Test RMSE ↓"], strict=False
    ):
        c.text = value
    for key, name in [
        ("always_straight", "Always straight reference"),
        ("cnn_baseline", "Baseline CNN"),
        ("random_forest", "Random Forest"),
        ("cnn_lstm", "CNN LSTM"),
        ("cnn_augmented", "CNN with horizontal reflection"),
    ]:
        row = table.add_row()
        for cell, value in zip(
            row.cells,
            [name, f"{scores[key]['route_macro_mae']:.5f}", f"{scores[key]['rmse']:.5f}"],
            strict=False,
        ):
            cell.text = value
    for ri, row in enumerate(table.rows):
        for ci, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            borders = OxmlElement("w:tcBorders")
            for side in ("top", "left", "bottom", "right"):
                edge = OxmlElement("w:" + side)
                for key, value in [("val", "single"), ("sz", "4"), ("color", "D9D9D9")]:
                    edge.set(qn("w:" + key), value)
                borders.append(edge)
            tcpr.append(borders)
            shade = OxmlElement("w:shd")
            shade.set(
                qn("w:fill"), "262626" if ri == 0 else ("F4F4F4" if ri % 2 == 0 else "FFFFFF")
            )
            tcpr.append(shade)
            margins = OxmlElement("w:tcMar")
            for side in ("top", "bottom", "left", "right"):
                item = OxmlElement("w:" + side)
                item.set(qn("w:w"), "75")
                item.set(qn("w:type"), "dxa")
                margins.append(item)
            tcpr.append(margins)
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1
                for run in para.runs:
                    run.font.size = Pt(9)
                    run.font.bold = ri == 0 or ri == 2
                    run.font.color.rgb = RGBColor(255, 255, 255) if ri == 0 else RGBColor(0, 0, 0)
    section(
        "Interpretation and final week plan",
        (
            "The baseline demonstrates a working learning pipeline, although its "
            "aggregate route MAE exceeds the always-straight reference. The reflection "
            "variant reaches 0.03197 route MAE. Offline prediction does not establish "
            "autonomous driving ability. In separate empty-road trials, the selected "
            "augmented CNN arrived on two of three test routes. City experiments "
            "include recorded successes and collisions, so reliable traffic handling "
            "remains unresolved. These results use one training seed and limited "
            "routes. In the final week, we will complete the labeled notebook and EDA, "
            "explain comparison results and failure cases, document each member’s model"
            " contribution, and prepare the final presentation. City work remains a "
            "separate extension."
        ),
    )
    p = doc.add_paragraph(
        "Evidence: frozen research-v1 dataset; saved experiment-01 scores and "
        "protocol; native driving logs. Simulator source: "
        "github.com/metadriverse/metadrive. No Udacity data was used."
    )
    for r in p.runs:
        r.font.size = Pt(8)
    # Bundled templates may carry paragraph borders in Title or Normal styles.
    for node in list(doc.styles.element.iter(qn("w:pBdr"))) + list(doc.element.iter(qn("w:pBdr"))):
        node.getparent().remove(node)
    doc.core_properties.title = "NeuroDrive Week 14 Check In"
    doc.core_properties.subject = "Baseline model progress and final week plan"
    doc.core_properties.author = "NeuroDrive project group"
    doc.save(DEST)
    print(DEST)


if __name__ == "__main__":
    main()
