"""Build the verified KOA project technical dossier as a polished DOCX."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "Graph_Transformer_KOA_IEEE_Technical_Dossier.docx"
ARCHITECTURE = ROOT / "assets" / "xray_koa_architecture.png"

NAVY = "17365D"
BLUE = "2E75B6"
PALE_BLUE = "EAF3F8"
PALE_GRAY = "F5F7F9"
MID_GRAY = "D9D9D9"
TEXT = RGBColor(0x22, 0x22, 0x22)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=100, bottom=90, end=100) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_table_borders(table, color=MID_GRAY, size="6") -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:color"), color)


def set_font(run, name="Aptos", size=11, bold=False, color=TEXT, italic=False) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    set_font(run, size=9, color=RGBColor(0x66, 0x66, 0x66))
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, end])


def add_heading(doc, text: str, level: int = 1) -> None:
    paragraph = doc.add_heading(text, level=level)
    paragraph.paragraph_format.keep_with_next = True


def add_body(doc, text: str, *, bold_lead: str | None = None) -> None:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.08
    if bold_lead and text.startswith(bold_lead):
        lead = paragraph.add_run(bold_lead)
        set_font(lead, bold=True)
        rest = paragraph.add_run(text[len(bold_lead):])
        set_font(rest)
    else:
        run = paragraph.add_run(text)
        set_font(run)


def add_bullets(doc, items: list[str]) -> None:
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.left_indent = Inches(0.25)
        paragraph.paragraph_format.first_line_indent = Inches(-0.15)
        set_font(paragraph.add_run(item))


def add_numbered(doc, items: list[str]) -> None:
    for index, item in enumerate(items, 1):
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.left_indent = Inches(0.28)
        paragraph.paragraph_format.first_line_indent = Inches(-0.28)
        set_font(paragraph.add_run(f"{index}.  "), bold=True)
        set_font(paragraph.add_run(item))


def add_table(doc, headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    header = table.rows[0]
    set_repeat_table_header(header)
    for index, value in enumerate(headers):
        cell = header.cells[index]
        set_cell_shading(cell, NAVY)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(value)
        set_font(run, size=9, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        if widths:
            cell.width = Inches(widths[index])
    for row_index, values in enumerate(rows):
        cells = table.add_row().cells
        for column, value in enumerate(values):
            cell = cells[column]
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if row_index % 2:
                set_cell_shading(cell, PALE_BLUE)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if column == 0 else WD_ALIGN_PARAGRAPH.CENTER
            set_font(paragraph.add_run(str(value)), size=9)
            if widths:
                cell.width = Inches(widths[column])
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_code_flow(doc, lines: list[str]) -> None:
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table, color="B8C8D8")
    cell = table.cell(0, 0)
    set_cell_shading(cell, PALE_BLUE)
    set_cell_margins(cell, top=150, start=180, bottom=150, end=180)
    for index, line in enumerate(lines):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(2)
        set_font(paragraph.add_run(line), name="Consolas", size=9, bold="↓" not in line)
    doc.add_paragraph()


def build_document() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Aptos")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos")
    normal.font.size = Pt(11)
    normal.font.color.rgb = TEXT
    normal.paragraph_format.space_after = Pt(6)

    title_style = styles["Title"]
    title_style.font.name = "Aptos Display"
    title_style._element.rPr.rFonts.set(qn("w:ascii"), "Aptos Display")
    title_style._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos Display")
    title_style.font.size = Pt(28)
    title_style.font.bold = True
    title_style.font.color.rgb = RGBColor(0, 0, 0)
    title_ppr = title_style._element.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)

    for level, size in ((1, 17), (2, 13), (3, 11)):
        style = styles[f"Heading {level}"]
        style.font.name = "Aptos Display"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Aptos Display")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos Display")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = True

    footer = section.footer
    add_page_number(footer.paragraphs[0])

    # Cover
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(70)
    p.paragraph_format.space_after = Pt(24)
    set_font(p.add_run("TECHNICAL PROJECT DOSSIER"), size=12, bold=True, color=RGBColor(0x2E, 0x75, 0xB6))
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Graph Transformer for KOA Severity Analysis using Medical Images")
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_before = Pt(12)
    subtitle.paragraph_format.space_after = Pt(30)
    set_font(subtitle.add_run("Verified implementation details for IEEE conference paper preparation"), size=14, color=RGBColor(0x44, 0x44, 0x44))
    if ARCHITECTURE.exists():
        image_p = doc.add_paragraph()
        image_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_p.add_run().add_picture(str(ARCHITECTURE), width=Inches(6.45))
    date_p = doc.add_paragraph()
    date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    date_p.paragraph_format.space_before = Pt(20)
    set_font(date_p.add_run("Research prototype documentation  |  September 2026"), size=10, bold=True, color=RGBColor(0x55, 0x55, 0x55))
    doc.add_page_break()

    add_heading(doc, "Document purpose", 1)
    add_body(doc, "This dossier records the implemented dataset pipeline, model architecture, training method, validation results, application behaviour and known limitations of the project. It is intended to support preparation of an IEEE conference manuscript. The central conclusion is that the system demonstrates technically feasible X-ray-only KOA severity analysis and modest clinical-risk discrimination, but it is not yet a clinically validated diagnostic system.")

    add_heading(doc, "Project at a glance", 2)
    add_table(doc, ["Item", "Verified implementation"], [
        ["Input", "One cropped AP or PA knee X-ray"],
        ["Main architecture", "Frozen pretrained ResNet18, four-node spatial graph, two-layer Transformer"],
        ["Matched image cohort", "6,093 radiographs from 3,095 participants"],
        ["Clinical teacher cohort", "14,752 longitudinal knee records from 4,126 participants"],
        ["Primary radiographic output", "Current Kellgren-Lawrence grade 0 to 4"],
        ["Secondary learned outputs", "Current and 24-month effusion presence, pain score, pain change"],
        ["Validation", "Five-fold approximately stratified patient-grouped cross-validation"],
        ["Deployment", "Streamlit research application with JSON report download"],
    ], [2.0, 4.7])

    add_heading(doc, "Contents", 1)
    add_numbered(doc, [
        "Research context and problem definition",
        "Objectives, scope and contributions",
        "Data sources and cohort construction",
        "Clinical label and teacher-model preparation",
        "Image preprocessing and augmentation",
        "Hybrid CNN Graph Transformer architecture",
        "Training strategy and loss functions",
        "Validation and ensemble inference",
        "Experimental results",
        "Application implementation",
        "Discussion, limitations and future work",
        "IEEE manuscript guidance and references",
    ])
    doc.add_page_break()

    add_heading(doc, "1 Research context and problem definition", 1)
    add_heading(doc, "1.1 Background", 2)
    add_body(doc, "Knee osteoarthritis is a progressive musculoskeletal disorder associated with cartilage degeneration, joint-space narrowing, osteophyte formation, subchondral sclerosis, pain and impaired mobility. Plain radiography remains widely used because it is inexpensive and accessible. Radiographic severity is commonly summarized by the Kellgren-Lawrence scale, ranging from grade 0 for no radiographic osteoarthritis to grade 4 for severe disease.")
    add_body(doc, "Manual grading depends on reader experience and is particularly difficult at borderline and early stages. Automated systems may improve consistency, but image-only prediction is constrained by acquisition variation, class imbalance and the limited visibility of soft-tissue conditions such as effusion on X-rays.")
    add_heading(doc, "1.2 Problem statement", 2)
    add_body(doc, "The project addresses automated KOA severity analysis from a single knee radiograph. It investigates whether pretrained convolutional features, structured interaction between spatial knee regions and global Transformer attention can jointly estimate the current KL grade and clinically supervised risk signals without requiring clinical data during application use.")
    add_heading(doc, "1.3 Motivation", 2)
    add_bullets(doc, [
        "Reduce reliance on subjective manual grading for preliminary research screening.",
        "Model both local radiographic patterns and relationships between broad image regions.",
        "Use longitudinal clinical records as supervision while retaining image-only inference.",
        "Evaluate the model with patient-grouped folds to reduce participant-level leakage.",
        "Present outputs through an accessible and transparent research interface.",
    ])

    add_heading(doc, "2 Objectives scope and contributions", 1)
    add_heading(doc, "2.1 Objectives", 2)
    add_numbered(doc, [
        "Estimate the current KL grade from one knee X-ray.",
        "Map the predicted grade to a readable OA-severity category.",
        "Estimate same-visit and 24-month clinical effusion-presence probabilities.",
        "Estimate pain score and 24-month pain change from learned image associations.",
        "Use graph and Transformer components to combine local and global information.",
        "Provide ensemble consistency information and a downloadable research report.",
    ])
    add_heading(doc, "2.2 Scope boundaries", 2)
    add_table(doc, ["Supported", "Not supported"], [
        ["KL-grade estimation", "Clinical diagnosis"],
        ["Radiographic OA-severity categorization", "Direct cartilage measurement"],
        ["Clinical effusion-presence risk estimation", "Synovial-fluid volume in millilitres"],
        ["Image-plane alignment screening", "Clinical hip-knee-ankle angle"],
        ["Image-only research inference", "Validated treatment recommendation"],
    ], [3.35, 3.35])
    add_heading(doc, "2.3 Implemented contributions", 2)
    add_bullets(doc, [
        "A hybrid pretrained CNN, spatial graph and Transformer architecture.",
        "A four-node fixed spatial graph applied before global self-attention.",
        "Multitask learning for KL grade, effusion presence and pain-related outcomes.",
        "Clinical teacher supervision with no manual clinical input at inference.",
        "Five-fold patient-grouped training and five-model ensemble inference.",
        "A Streamlit application with automatic result reset and model-agreement reporting.",
    ])

    add_heading(doc, "3 Data sources and cohort construction", 1)
    add_heading(doc, "3.1 Clinical data", 2)
    add_body(doc, "Converted Osteoarthritis Initiative clinical tables were used at baseline, 24 months and 48 months. The clinical-only teacher dataset contains 14,752 longitudinal knee records from 4,126 participants. These records form baseline-to-24-month and 24-to-48-month pairs. This count must not be confused with the smaller image-matched cohort.")
    add_table(doc, ["Visit code", "Time point", "Use"], [
        ["00", "Baseline", "Current clinical variables and 24-month target"],
        ["03", "24 months", "Target for baseline and current record for 48-month pair"],
        ["06", "48 months", "Target for the 24-to-48-month clinical pair"],
    ], [1.3, 1.5, 3.9])
    add_heading(doc, "3.2 Matched radiograph cohort", 2)
    add_body(doc, "Radiographs were matched to baseline clinical records using a seven-digit participant identifier encoded in the filename and a left or right knee suffix. Records were retained only when current effusion, future effusion, pain score and pain-change targets were available.")
    add_table(doc, ["Cohort characteristic", "Count"], [
        ["Matched radiographs", "6,093"],
        ["Unique participants", "3,095"],
        ["Right knees", "3,047"],
        ["Left knees", "3,046"],
    ], [4.2, 2.5])
    add_heading(doc, "3.3 KL-grade distribution", 2)
    add_table(doc, ["KL grade", "Interpretation", "Images", "Percentage"], [
        ["0", "No radiographic OA", "2,360", "38.73%"],
        ["1", "Doubtful OA", "1,182", "19.40%"],
        ["2", "Mild OA", "1,652", "27.11%"],
        ["3", "Moderate OA", "763", "12.52%"],
        ["4", "Severe OA", "136", "2.23%"],
    ], [0.9, 2.6, 1.4, 1.8])
    add_body(doc, "The small KL4 group and the visual similarity between neighbouring grades create an imbalanced ordinal-classification problem.")

    add_heading(doc, "4 Clinical labels and teacher model", 1)
    add_heading(doc, "4.1 Effusion-presence definition", 2)
    add_body(doc, "A knee is labelled positive for clinical effusion presence when either the recorded knee-effusion bulge sign or patellar-tap test indicates presence. The current target uses the same visit as the baseline X-ray. The future target uses the same participant and knee at 24 months. The labels are binary physical-examination outcomes, not MRI measurements and not fluid volumes.")
    add_table(doc, ["Target", "Positive", "Negative", "Prevalence"], [
        ["Current effusion presence", "936", "5,157", "15.36%"],
        ["24-month effusion presence", "1,058", "5,035", "17.36%"],
    ], [2.8, 1.3, 1.3, 1.3])
    add_heading(doc, "4.2 Clinical teacher variables", 2)
    add_bullets(doc, [
        "Age and body mass index",
        "Current WOMAC-derived pain score and total WOMAC score",
        "Current clinical effusion presence",
        "Pain-score change and WOMAC-score change",
    ])
    add_body(doc, "Missing values are median-imputed from the training partition and standardized using training means and standard deviations. A weighted logistic model produces a soft future-effusion probability. The image model learns from both the hard binary target and this soft teacher target. No clinical record is entered during deployed inference.")
    add_heading(doc, "4.3 Clinical teacher performance", 2)
    add_table(doc, ["Partition", "Records", "AUROC", "Sensitivity", "Specificity"], [
        ["Training", "10,308", "0.627", "49.3%", "69.3%"],
        ["Validation", "2,210", "0.635", "50.4%", "68.8%"],
        ["Test", "2,234", "0.636", "51.1%", "68.1%"],
    ], [1.5, 1.4, 1.2, 1.4, 1.4])

    add_heading(doc, "5 Image preprocessing and augmentation", 1)
    add_heading(doc, "5.1 Standardization", 2)
    add_numbered(doc, [
        "Open the image and convert it to grayscale.",
        "Remove approximately 3.5 percent from each border when image dimensions permit.",
        "Apply automatic contrast enhancement with a 0.5 percent cutoff.",
        "Fit the image to 224 by 224 pixels using Lanczos resampling.",
        "Scale intensities to the zero-to-one range and repeat the channel three times.",
        "Apply ImageNet channel normalization for the pretrained encoder.",
    ])
    add_heading(doc, "5.2 Augmentation", 2)
    add_table(doc, ["Transformation", "Implemented range or probability", "Reason"], [
        ["Rotation", "-5 to +5 degrees", "Simulate small positioning variation"],
        ["Contrast", "0.88 to 1.12", "Improve robustness to exposure variation"],
        ["Brightness", "0.92 to 1.08", "Reduce sensitivity to image intensity"],
        ["Horizontal reflection", "Probability 0.5", "Increase left-right variation"],
        ["Feature noise", "Standard deviation 0.008", "Regularize the trainable head"],
    ], [1.6, 2.2, 2.9])

    add_heading(doc, "6 Hybrid CNN Graph Transformer architecture", 1)
    add_body(doc, "The active model is not a basic standalone artificial neural network. It is a hybrid deep neural network containing a pretrained convolutional encoder, graph message passing, Transformer self-attention and fully connected multitask heads.")
    if ARCHITECTURE.exists():
        figure = doc.add_paragraph()
        figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
        figure.paragraph_format.keep_with_next = True
        figure.add_run().add_picture(str(ARCHITECTURE), width=Inches(6.65))
        caption = doc.add_paragraph()
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.space_after = Pt(10)
        set_font(caption.add_run("Figure 1  End-to-end X-ray analysis architecture"), size=9, italic=True, color=RGBColor(0x55, 0x55, 0x55))
    add_code_flow(doc, [
        "Knee X-ray", "↓", "Preprocessing at 224 × 224", "↓", "Frozen ImageNet-pretrained ResNet18", "↓",
        "Adaptive 2 × 2 pooling and four 512-dimensional tokens", "↓", "Linear projection to 128 dimensions", "↓",
        "Four-node spatial graph message passing", "↓", "Classification token and positional embedding", "↓",
        "Two-layer four-head Transformer", "↓", "Shared representation and five multitask heads", "↓",
        "Five-model calibrated ensemble",
    ])
    add_heading(doc, "6.1 Convolutional encoder", 2)
    add_body(doc, "ResNet18 supplies local radiographic representations related to bone contours, joint-space appearance, osteophyte-like structures and sclerosis-related texture. The final pooling and classification layers are removed. Adaptive average pooling converts the resulting feature map into a two-by-two grid, producing four spatial tokens with 512 features each.")
    add_table(doc, ["Parameter property", "Value"], [
        ["Total parameters", "11,608,393"],
        ["Trainable after freezing backbone", "431,881"],
        ["Input size", "224 × 224 × 3"],
        ["Spatial tokens", "4"],
        ["Token width after projection", "128"],
    ], [4.0, 2.7])
    add_heading(doc, "6.2 Graph mixer", 2)
    add_body(doc, "The four pooled tokens form graph nodes. Each node is connected to itself and its horizontal and vertical neighbours; diagonal-only nodes are not directly connected. Normalized neighbour features are passed through a linear layer, GELU activation and layer normalization, then added residually to the original token. These nodes are fixed image regions, not automatically segmented anatomical structures.")
    add_heading(doc, "6.3 Transformer encoder", 2)
    add_table(doc, ["Transformer property", "Value"], [
        ["Sequence length", "5 tokens including the classification token"],
        ["Embedding dimension", "128"],
        ["Encoder layers", "2"],
        ["Attention heads", "4"],
        ["Feed-forward dimension", "384"],
        ["Transformer dropout", "0.2"],
        ["Shared-head dropout", "0.3"],
        ["Activation", "GELU"],
    ], [3.8, 2.9])
    add_body(doc, "Self-attention enables every spatial token to interact with all other tokens. The graph first provides structured local exchange; the Transformer then provides global interaction. Fully connected neural layers transform the final classification-token representation into task-specific predictions.")

    add_heading(doc, "7 Multitask outputs and loss", 1)
    add_table(doc, ["Head", "Output", "Training objective"], [
        ["KL head", "Five grade logits", "Class-weighted cross-entropy"],
        ["Current effusion head", "One logit", "Weighted focal loss"],
        ["Future effusion head", "One logit", "Weighted focal loss and teacher loss"],
        ["Pain head", "One normalized value", "Smooth L1 loss"],
        ["Pain-change head", "One normalized value", "Smooth L1 loss"],
    ], [1.8, 2.1, 2.8])
    add_body(doc, "The implemented composite objective is the sum of KL loss, 1.5 times future-effusion focal loss, 0.9 times current-effusion focal loss, 0.25 times clinical-teacher binary cross-entropy, 0.45 times pain Smooth L1 loss and 0.30 times pain-change Smooth L1 loss. Focal-loss gamma is 1.5, and positive-class weights are recalculated inside each fold from the negative-to-positive ratio.")
    add_heading(doc, "7.1 Optimisation settings", 2)
    add_table(doc, ["Setting", "Value"], [
        ["Optimizer", "AdamW"], ["Learning rate", "0.0007"], ["Weight decay", "0.0002"],
        ["Maximum epochs", "30"], ["Training batch size", "256"], ["Validation batch size", "512"],
        ["Scheduler", "Cosine annealing"], ["Gradient clipping", "Norm 2.0"],
        ["Random seed", "42"], ["Early stopping", "Patience 6 after epoch 8"],
        ["Selection metric", "Future-effusion AUROC"],
    ], [3.7, 3.0])

    add_heading(doc, "8 Validation calibration and ensemble inference", 1)
    add_heading(doc, "8.1 Patient-grouped folds", 2)
    add_body(doc, "Participants are assigned as complete groups so that the same person cannot appear in both the training and validation partitions of one fold. Approximate stratification uses participant-level current effusion, future effusion and maximum KL-grade information.")
    add_table(doc, ["Fold", "Validation radiographs", "Best future AUROC during selection"], [
        ["1", "1,236", "0.625"], ["2", "1,222", "0.643"], ["3", "1,220", "0.640"],
        ["4", "1,212", "0.669"], ["5", "1,203", "0.635"],
    ], [1.1, 2.5, 3.1])
    add_heading(doc, "8.2 Calibration and threshold selection", 2)
    add_body(doc, "Each fold applies an affine scale and bias to its effusion logits before the sigmoid transformation. The pooled operating threshold is selected by maximizing sensitivity plus specificity minus one, commonly called Youden's J. The stored thresholds are 0.1613 for current effusion and 0.1892 for future effusion.")
    add_heading(doc, "8.3 Ensemble prediction", 2)
    add_body(doc, "At inference, the five calibrated model probabilities are averaged. Pain outputs and pain-change outputs are averaged, while KL softmax vectors are averaged before selecting the largest class. Standard deviation across fold predictions is reported as model spread. High, moderate and low ensemble agreement correspond to spread below 0.05, between 0.05 and 0.10, and above 0.10 respectively. Agreement describes model consistency rather than clinical confidence.")

    add_heading(doc, "9 Experimental results", 1)
    add_heading(doc, "9.1 Current and future effusion presence", 2)
    add_table(doc, ["Metric", "Current", "24-month future"], [
        ["AUROC", "0.641", "0.642"], ["Average precision", "0.234", "0.262"],
        ["Accuracy", "59.61%", "63.01%"], ["Sensitivity", "61.75%", "55.77%"],
        ["Specificity", "59.22%", "64.53%"], ["Precision", "21.56%", "24.83%"],
        ["F1 score", "0.320", "0.344"], ["Brier score", "0.126", "0.138"],
        ["Positive prevalence", "15.36%", "17.36%"],
    ], [2.7, 2.0, 2.0])
    add_heading(doc, "9.2 Effusion confusion matrices", 2)
    add_table(doc, ["Target", "True negative", "False positive", "False negative", "True positive"], [
        ["Current", "3,054", "2,103", "358", "578"],
        ["Future", "3,249", "1,786", "468", "590"],
    ], [1.4, 1.3, 1.4, 1.4, 1.3])
    add_body(doc, "Ordinary accuracy is not emphasized because the negative class dominates. Always predicting absence would produce 84.64 percent current accuracy and 82.64 percent future accuracy while yielding zero sensitivity.")
    add_heading(doc, "9.3 KL-grade performance", 2)
    add_table(doc, ["Metric", "Result"], [
        ["Exact accuracy", "46.32%"], ["Balanced accuracy", "48.32%"],
        ["Within-one-grade accuracy", "81.34%"], ["Mean absolute grade error", "0.755"],
        ["Quadratic weighted kappa", "0.580"],
    ], [4.0, 2.7])
    add_heading(doc, "9.4 KL confusion matrix", 2)
    add_table(doc, ["Actual", "Pred KL0", "Pred KL1", "Pred KL2", "Pred KL3", "Pred KL4"], [
        ["KL0", "1,637", "334", "281", "99", "9"],
        ["KL1", "589", "247", "244", "96", "6"],
        ["KL2", "450", "306", "488", "345", "63"],
        ["KL3", "69", "61", "151", "346", "136"],
        ["KL4", "0", "0", "3", "29", "104"],
    ], [1.0, 1.14, 1.14, 1.14, 1.14, 1.14])
    add_heading(doc, "9.5 Per-grade performance", 2)
    add_table(doc, ["KL grade", "Precision", "Recall", "F1", "Support"], [
        ["0", "0.596", "0.694", "0.641", "2,360"],
        ["1", "0.261", "0.209", "0.232", "1,182"],
        ["2", "0.418", "0.295", "0.346", "1,652"],
        ["3", "0.378", "0.453", "0.412", "763"],
        ["4", "0.327", "0.765", "0.458", "136"],
    ], [1.4, 1.35, 1.35, 1.35, 1.25])
    add_heading(doc, "9.6 Pain results", 2)
    add_table(doc, ["Output", "Metric", "Result"], [
        ["Pain score", "Mean absolute error", "1.166 points on a 0-to-10 scale"],
        ["Pain change", "Mean absolute error", "0.899 points"],
    ], [1.8, 2.1, 2.8])

    add_heading(doc, "10 Application implementation", 1)
    add_body(doc, "The Streamlit interface accepts PNG, JPEG and TIFF images, displays a preview, performs a technical contrast check and runs cached ensemble inference. Prediction state is linked to an SHA-256 image signature; changing or removing the image clears the previous result.")
    add_table(doc, ["Displayed output", "Origin and interpretation"], [
        ["Current KL grade", "Direct five-class neural prediction"],
        ["Current OA severity", "Deterministic mapping from predicted KL grade"],
        ["Current effusion probability", "Same-visit clinical-presence head"],
        ["Future effusion probability", "24-month clinical-presence head"],
        ["Progression proxy", "The future-effusion probability reused as a longitudinal proxy"],
        ["Pain score and trajectory", "Learned score plus rule-based change category"],
        ["Suggested pathway", "Rule-based application wording, not a clinical guideline"],
        ["Alignment estimate", "Separate bright-bone centreline heuristic"],
        ["Ensemble agreement", "Standard deviation across five fold models"],
    ], [2.35, 4.35])
    add_heading(doc, "10.1 Alignment screening", 2)
    add_body(doc, "A separate non-neural heuristic analyses bright-pixel centrelines in the upper femoral and lower tibial shaft regions of a 256-by-256 image. The absolute difference between fitted centreline angles is categorized as near-straight below 3 degrees, mild from 3 to below 7 degrees and marked at 7 degrees or more. It is not a clinical varus, valgus or hip-knee-ankle measurement.")

    add_heading(doc, "11 Discussion", 1)
    add_body(doc, "The results indicate that the model learned meaningful radiographic ordering: 81.34 percent of KL predictions fell within one grade of the reference, and quadratic weighted kappa reached 0.580. Exact grading remained difficult, particularly for KL1 and KL2, which have subtle and overlapping radiographic appearances.")
    add_body(doc, "Current and future effusion AUROCs of approximately 0.64 demonstrate modest discrimination above chance. These results are not sufficient for clinical diagnosis. Effusion is primarily a soft-tissue and fluid-related condition and is not directly visible on plain radiographs. The learned probabilities therefore represent associations between radiographic appearance and clinically recorded physical-examination signs.")
    add_body(doc, "The graph component provides an explicit spatial inductive bias, while Transformer attention permits global interactions. However, the current fixed two-by-two graph is coarse. A future landmark-driven graph could align nodes with medial and lateral compartments, femoral condyles, tibial plateau and intercondylar region.")

    add_heading(doc, "12 Limitations and validity threats", 1)
    add_heading(doc, "12.1 Dataset and labels", 2)
    add_bullets(doc, [
        "Image provenance, original source and redistribution licence must be verified before publication.",
        "Only 136 radiographs belong to KL4, creating strong class imbalance.",
        "No independent hospital dataset has been evaluated.",
        "Effusion targets are physical-examination presence labels, not MRI-confirmed effusion or measured fluid volume.",
        "Pain is subjective and is only indirectly estimated from image appearance.",
        "The 24-month progression proxy is not a directly supervised future KL-grade outcome.",
    ])
    add_heading(doc, "12.2 Model and validation", 2)
    add_bullets(doc, [
        "The ImageNet-pretrained backbone is frozen and not adapted end-to-end to radiographs.",
        "Graph nodes are broad fixed regions rather than localized anatomical structures.",
        "No formal ablation study has yet isolated the contribution of each component.",
        "No demographic fairness or acquisition-centre analysis has been conducted.",
        "Early stopping and fold calibration use the same validation fold later included in pooled reporting; nested calibration or an untouched external test set is needed for a stronger estimate.",
        "Ensemble spread is not equivalent to calibrated clinical uncertainty.",
    ])
    add_heading(doc, "12.3 Software verification", 2)
    add_body(doc, "The active Streamlit application and inference modules load successfully, and the application-level test reports no Streamlit exception. Two tests associated with a deprecated simulated-fluid-volume module currently fail and should be removed or rewritten before public software release. That simulation module is not used by the active application.")

    add_heading(doc, "13 Recommended experiments before IEEE submission", 1)
    add_heading(doc, "13.1 Baselines and ablation", 2)
    add_table(doc, ["Experiment", "CNN", "Graph", "Transformer", "Teacher", "Ensemble"], [
        ["A", "Yes", "No", "No", "No", "No"],
        ["B", "Yes", "Yes", "No", "No", "No"],
        ["C", "Yes", "No", "Yes", "No", "No"],
        ["D", "Yes", "Yes", "Yes", "No", "No"],
        ["E", "Yes", "Yes", "Yes", "Yes", "No"],
        ["F", "Yes", "Yes", "Yes", "Yes", "Yes"],
    ], [1.1, 1.1, 1.1, 1.2, 1.2, 1.2])
    add_heading(doc, "13.2 Additional evaluation", 2)
    add_bullets(doc, [
        "Bootstrap 95 percent confidence intervals for all main metrics.",
        "ROC and precision-recall curves with fold-wise variability.",
        "Calibration plots and expected calibration error.",
        "External validation on a distinct institution or acquisition protocol.",
        "Subgroup analysis by age, sex, body mass index and imaging centre where permitted.",
        "Grad-CAM or attention-map analysis with clinical review.",
        "Duplicate-image detection and complete provenance audit.",
        "Ordinal KL objectives such as CORAL or cumulative-link classification.",
    ])

    add_heading(doc, "14 IEEE manuscript plan", 1)
    add_table(doc, ["Section", "Required content"], [
        ["Introduction", "Clinical motivation, problem, gap, objective and contributions"],
        ["Related work", "KOA grading, progression, Transformers, graphs and multitask learning"],
        ["Materials and methods", "Cohorts, labels, preprocessing, architecture, loss and validation"],
        ["Results", "Distributions, metrics, confusion matrices, curves and ablations"],
        ["Discussion", "Interpretation, comparison, failure modes and clinical boundaries"],
        ["Conclusion", "Technical achievement, verified findings and future validation"],
    ], [2.0, 4.7])
    add_heading(doc, "14.1 Claims permitted by current evidence", 2)
    add_bullets(doc, [
        "The system analyzes one knee X-ray using a hybrid CNN Graph Transformer.",
        "It was evaluated using patient-grouped cross-validation.",
        "It estimates KL grade and clinical effusion-presence probabilities.",
        "The verified results are those reported in this document.",
        "Clinical variables are used during training, not normal application inference.",
    ])
    add_heading(doc, "14.2 Claims that must not be made", 2)
    add_bullets(doc, [
        "The system diagnoses KOA or is ready for hospital deployment.",
        "The model has 80 to 90 percent clinically validated accuracy.",
        "X-rays are used to measure synovial-fluid volume.",
        "The effusion output is MRI-confirmed.",
        "The 24-month output is a directly supervised future KL grade.",
        "The alignment result is a clinical varus or valgus angle.",
    ])

    add_heading(doc, "15 Paper-ready abstract and conclusion", 1)
    add_heading(doc, "15.1 Abstract", 2)
    add_body(doc, "Knee osteoarthritis (KOA) is a progressive musculoskeletal disorder characterised by joint-space narrowing, osteophyte formation, subchondral sclerosis, pain and reduced mobility. Conventional radiographic assessment commonly uses the Kellgren-Lawrence (KL) grading system; however, manual interpretation is time-consuming and subject to inter-observer variability. This work presents a hybrid graph-Transformer framework for automated KOA severity and clinical-risk analysis from a single knee radiograph. The proposed architecture uses an ImageNet-pretrained ResNet18 to extract radiographic features, adaptive pooling to generate four spatial region tokens, graph message passing to exchange information between neighbouring regions and a two-layer Transformer encoder to model global dependencies. Multitask output heads estimate KL grade, current clinical effusion-presence probability, 24-month effusion-presence probability, pain score and pain-score change. Model development used 6,093 knee radiographs matched with longitudinal clinical records from 3,095 participants. Five-fold approximately stratified patient-grouped cross-validation was employed, while weighted focal loss addressed outcome imbalance. The ensemble achieved an out-of-fold KL-grade accuracy of 46.3 percent, within-one-grade accuracy of 81.3 percent, quadratic weighted kappa of 0.580, current-effusion AUROC of 0.641 and 24-month effusion AUROC of 0.642. A Streamlit interface provides image-only inference, model-agreement information and downloadable reports. The system is intended as a research prototype and not as a clinical diagnostic device.")
    add_heading(doc, "15.2 Conclusion", 2)
    add_body(doc, "This project demonstrates a complete X-ray-only research pipeline combining transfer learning, spatial graph interaction, Transformer attention, multitask supervision, grouped cross-validation, probability calibration and ensemble inference. Its strongest current radiographic result is the 81.34 percent within-one-grade KL accuracy, while effusion-risk discrimination remains modest. External validation, stronger anatomical localization, ablation experiments, confidence intervals and clinically reviewed explainability are required before stronger claims can be supported.")

    add_heading(doc, "16 Ethics reproducibility and release checklist", 1)
    add_bullets(doc, [
        "Confirm the data-use agreement and redistribution rights for every clinical and image source.",
        "Remove participant identifiers from figures, demonstrations and public files.",
        "Document whether institutional ethics review or exemption is required.",
        "Record package versions, random seeds, data splits and checkpoint hashes.",
        "Do not publish controlled OAI files unless the applicable agreement permits it.",
        "Report all primary and secondary outcomes, including weak or negative results.",
        "State that the system is a retrospective research prototype, not a medical device.",
    ])

    add_heading(doc, "17 Selected references", 1)
    references = [
        "[1] A. Tiulpin et al., Multimodal Machine Learning-based Knee Osteoarthritis Progression Prediction from Plain Radiographs and Clinical Data, Scientific Reports, vol. 9, art. 20038, 2019. doi: 10.1038/s41598-019-56527-3.",
        "[2] A. Konwer, X. Xu, J. Bae, C. Chen, and P. Prasanna, Temporal Context Matters: Enhancing Single Image Prediction With Disease Progression Representations, Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 18824-18835, 2022.",
        "[3] W. Li et al., Deep learning-assisted knee osteoarthritis automatic grading on plain radiographs: the value of multiview X-ray images and prior knowledge, Quantitative Imaging in Medicine and Surgery, vol. 13, no. 6, pp. 3587-3601, 2023. doi: 10.21037/qims-22-1250.",
        "[4] H. Zhao et al., The value of deep learning-based X-ray techniques in detecting and classifying K-L grades of knee osteoarthritis: a systematic review and meta-analysis, European Radiology, vol. 35, no. 1, pp. 327-340, 2025. doi: 10.1007/s00330-024-10928-9.",
        "[5] Ensemble deep-learning networks for automated osteoarthritis grading in knee X-ray images, PubMed PMID 38129653, 2023.",
        "[6] A. Tiulpin et al., Predicting knee osteoarthritis severity: comparative modeling based on patient's data and plain X-ray images, Scientific Reports, vol. 9, 2019.",
        "[7] K. He, X. Zhang, S. Ren, and J. Sun, Deep Residual Learning for Image Recognition, Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp. 770-778, 2016.",
        "[8] A. Vaswani et al., Attention Is All You Need, Advances in Neural Information Processing Systems, vol. 30, 2017.",
        "[9] T. N. Kipf and M. Welling, Semi-Supervised Classification with Graph Convolutional Networks, International Conference on Learning Representations, 2017.",
        "[10] T. Y. Lin et al., Focal Loss for Dense Object Detection, Proceedings of the IEEE International Conference on Computer Vision, pp. 2980-2988, 2017.",
        "[11] F. Eckstein et al., The Osteoarthritis Initiative Magnetic Resonance Imaging Analyses Overview and Lessons Learned, Radiologic Clinics of North America, vol. 47, no. 4, pp. 641-659, 2009.",
    ]
    for reference in references:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.25)
        paragraph.paragraph_format.first_line_indent = Inches(-0.25)
        paragraph.paragraph_format.space_after = Pt(5)
        set_font(paragraph.add_run(reference), size=9)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_document()
