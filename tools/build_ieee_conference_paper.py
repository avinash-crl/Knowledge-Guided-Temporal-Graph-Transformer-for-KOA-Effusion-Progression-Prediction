from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tmp" / "ieee_paper_build" / "sample_transitional.docx"
OUTPUT = ROOT / "outputs" / "Graph_Transformer_KOA_IEEE_Conference_Paper.docx"
ARCHITECTURE = ROOT / "assets" / "xray_koa_architecture.png"
APP_SCREEN = Path(r"C:\Users\91780\Downloads\WhatsApp Image 2026-09-06 at 2.29.54 AM.jpeg")


def set_run_font(run, size=9, bold=False, italic=False, name="Times New Roman"):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def set_columns(section, count: int, space_twips: int = 360):
    sect_pr = section._sectPr
    cols = sect_pr.xpath("./w:cols")
    element = cols[0] if cols else OxmlElement("w:cols")
    if not cols:
        sect_pr.append(element)
    element.set(qn("w:num"), str(count))
    element.set(qn("w:space"), str(space_twips))


def remove_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = OxmlElement(f"w:{edge}")
        tag.set(qn("w:val"), "nil")
        borders.append(tag)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=55, start=60, bottom=55, end=60):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def clear_body(doc):
    body = doc._element.body
    final_sect_pr = body.sectPr
    for child in list(body):
        if child is not final_sect_pr:
            body.remove(child)


def body(doc, text, *, bold_lead=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.18)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0
    if bold_lead and text.startswith(bold_lead):
        r1 = p.add_run(bold_lead)
        set_run_font(r1, 9, bold=True)
        r2 = p.add_run(text[len(bold_lead):])
        set_run_font(r2, 9)
    else:
        set_run_font(p.add_run(text), 9)
    return p


def main_heading(doc, roman, title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{roman}.    {title.upper()}")
    set_run_font(r, 10, name="Times New Roman")
    r.font.small_caps = True
    return p


def subheading(doc, letter, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(f"{letter}.  {title}"), 9, italic=True)
    return p


def caption(doc, number, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    set_run_font(p.add_run(f"Fig. {number}. {text}"), 8)
    return p


def add_table(doc, headers, rows, widths=None, caption_text=None):
    if caption_text:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        set_run_font(p.add_run(caption_text.upper()), 8, bold=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, value in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_cell_shading(cell, "D9EAF4")
        set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(value), 7.5, bold=True)
    for ridx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cell = cells[i]
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if ridx % 2:
                set_cell_shading(cell, "F4F8FA")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            set_run_font(p.add_run(str(value)), 7.2)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(1)
    return table


def set_picture_alt_text(inline_shape, description):
    """Attach accessible alternative text to an inline picture."""
    doc_pr = inline_shape._inline.docPr
    doc_pr.set("descr", description)
    doc_pr.set("title", description)


def add_authors(doc):
    table = doc.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    remove_table_borders(table)
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    authors = [
        ("Gomathysankar R", "Department of Computer Science and Engineering\nS.A. Engineering College\nTiruvallur, India\n2316046@saec.ac.in"),
        ("Devendhra A", "Department of Computer Science and Engineering\nS.A. Engineering College\nChennai, India\n2316032@saec.ac.in"),
        ("Varun S", "Department of Computer Science and Engineering\nS.A. Engineering College\nChennai, India\n2316171@saec.ac.in"),
        ("Saranya G", "Assistant Professor\nDepartment of Computer Science and Engineering\nS.A. Engineering College\nChennai, India\nsaranyag@saec.ac.in"),
    ]
    for cell, (name, detail) in zip([c for row in table.rows for c in row.cells], authors):
        cell.width = Inches(3.45)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        set_run_font(p.add_run(name), 9)
        for line in detail.split("\n"):
            p.add_run("\n")
            set_run_font(p.add_run(line), 8.5)
    return table


def add_reference(doc, number, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    set_run_font(p.add_run(f"[{number}]  {text}"), 7.5)


def build():
    if not REFERENCE.exists():
        raise FileNotFoundError(REFERENCE)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REFERENCE, OUTPUT)
    doc = Document(OUTPUT)
    clear_body(doc)

    base = doc.sections[0]
    base.page_width = Inches(8.27)
    base.page_height = Inches(11.69)
    base.left_margin = Inches(0.52)
    base.right_margin = Inches(0.52)
    base.top_margin = Inches(0.40)
    base.bottom_margin = Inches(0.65)
    set_columns(base, 1)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(9)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(5)
    title.paragraph_format.space_after = Pt(16)
    title.paragraph_format.keep_with_next = True
    set_run_font(title.add_run("Graph Transformer for KOA Severity Analysis using Medical Images"), 23)
    add_authors(doc)

    two_col = doc.add_section(WD_SECTION.CONTINUOUS)
    two_col.page_width = Inches(8.27)
    two_col.page_height = Inches(11.69)
    two_col.left_margin = Inches(0.52)
    two_col.right_margin = Inches(0.52)
    two_col.top_margin = Inches(0.40)
    two_col.bottom_margin = Inches(0.65)
    set_columns(two_col, 2, 340)

    abstract = (
        "Abstract—Knee osteoarthritis (KOA) is a progressive musculoskeletal disorder characterised by joint-space narrowing, osteophyte formation, subchondral sclerosis, pain and reduced mobility. Manual Kellgren-Lawrence (KL) grading is time-consuming and subject to reader variability. This paper presents a hybrid graph-Transformer framework for automated radiographic KOA severity and clinical-risk analysis from a single knee X-ray. An ImageNet-pretrained ResNet18 extracts local features; adaptive pooling generates four spatial region tokens; graph message passing exchanges information between neighbouring regions; and a two-layer Transformer encoder models global dependencies. Multitask heads estimate KL grade, current clinical effusion-presence probability, 24-month effusion-presence probability, pain score and pain-score change. Development used 6,093 knee radiographs from 3,095 participants matched to longitudinal Osteoarthritis Initiative records. Five-fold approximately stratified patient-grouped cross-validation and class-sensitive losses were used. The ensemble achieved 46.32% exact KL accuracy, 81.34% within-one-grade accuracy, quadratic weighted kappa of 0.580, and AUROC values of 0.641 and 0.642 for current and 24-month effusion presence, respectively. A Streamlit interface provides image-only inference and downloadable results. The system is a feasibility research prototype and is not intended for clinical diagnosis."
    )
    body(doc, abstract, bold_lead="Abstract—")
    body(doc, "Keywords—Knee osteoarthritis, Kellgren-Lawrence grading, knee radiograph, graph neural network, Transformer, transfer learning, multitask learning.", bold_lead="Keywords—")

    main_heading(doc, "I", "Introduction")
    body(doc, "Knee osteoarthritis is a chronic degenerative joint disorder associated with pain, reduced mobility and structural change. Plain radiographs remain widely used because they are inexpensive and accessible. Radiographic assessment commonly uses the KL scale, ranging from grade 0 for no radiographic OA to grade 4 for severe OA. Relevant findings include joint-space narrowing, osteophytes, sclerosis and bone-shape change. The grading process is nevertheless subjective, and subtle early-stage abnormalities are difficult to distinguish consistently [1], [2].")
    body(doc, "Deep convolutional neural networks can learn discriminative radiographic patterns and have demonstrated strong performance for OA grading [2], [3]. A conventional CNN, however, primarily aggregates local texture and shape evidence through fixed receptive fields. KOA assessment also depends on relationships among regions, such as medial-lateral asymmetry and the correspondence of femoral and tibial structures. Graph message passing and Transformer self-attention provide complementary mechanisms for representing these regional dependencies [5], [6].")
    body(doc, "This work investigates a hybrid CNN-Graph-Transformer that estimates radiographic severity and clinically supervised risk signals from one knee X-ray. Clinical data are used during training to construct labels and a soft teacher signal; the deployed application requires no second clinical-data upload. The main contributions are a four-region spatial graph, global attention over region tokens, multitask supervision, participant-grouped validation, calibrated five-model ensemble inference and an interactive research interface.")

    main_heading(doc, "II", "Related Work")
    body(doc, "Tiulpin et al. developed a deep Siamese CNN for automated KL scoring and demonstrated the potential of radiographic deep learning across cohorts [2]. Residual networks later supported joint prediction of KL and individual radiographic features, showing the value of transfer learning and multitask supervision [3]. Prior-knowledge and multiview strategies can further improve grading performance, although they may require additional image views or explicit zonal annotations [4].")
    body(doc, "Graph convolutional networks propagate features through a predefined adjacency structure [5], while Transformers model long-range interactions using self-attention [6]. The present design combines both: graph mixing first encodes local spatial neighbourhoods, and Transformer attention then compares all regions. Unlike multimodal inference systems, the final application operates on one radiograph; the longitudinal clinical information is limited to training supervision.")

    main_heading(doc, "III", "Materials and Methods")
    subheading(doc, "A", "Data Sources and Target Construction")
    body(doc, "Two connected cohorts were prepared. The clinical teacher cohort contained 14,752 longitudinal knee records from 4,126 participants. Image-model development used 6,093 knee radiographs from 3,095 participants that could be matched to complete labels. The image cohort contained 2,360 KL0, 1,182 KL1, 1,652 KL2, 763 KL3 and 136 KL4 radiographs. These unequal frequencies motivated class-sensitive training.")
    body(doc, "Clinical effusion presence was defined as positive when either the knee-effusion bulge-sign field or patellar-tap field indicated presence. Same-visit labels contained 936 positive and 5,157 negative observations. The 24-month target matched the same participant and knee and contained 1,058 positive and 5,035 negative observations. These are binary physical-examination outcomes. They are not MRI measurements, effusion-severity grades or fluid-volume measurements in millilitres.")
    add_table(doc, ["Cohort or target", "Records", "Participants / positives"], [
        ["Clinical teacher", "14,752", "4,126 participants"],
        ["Matched X-rays", "6,093", "3,095 participants"],
        ["Current effusion", "6,093", "936 positive"],
        ["24-month effusion", "6,093", "1,058 positive"],
    ], widths=[1.25, .75, 1.25], caption_text="TABLE I   DATASET SUMMARY")

    subheading(doc, "B", "Image Preprocessing and Augmentation")
    body(doc, "Each radiograph is converted to grayscale, cropped by approximately 3.5% at each border, enhanced using automatic contrast adjustment, resized to 224 x 224 pixels with Lanczos resampling, repeated across three channels and normalized with ImageNet statistics. Training-time augmentation uses small rotations from -5 to +5 degrees, contrast scaling from 0.88 to 1.12, brightness scaling from 0.92 to 1.08 and horizontal reflection with probability 0.5. A small Gaussian perturbation regularises spatial tokens.")

    subheading(doc, "C", "Graph Transformer Architecture")
    body(doc, "The network begins with an ImageNet-pretrained ResNet18. Final pooling and classification layers are removed, producing a spatial feature map. Adaptive average pooling converts this map to a 2 x 2 grid. The four resulting 512-dimensional vectors represent broad fixed image regions and are projected to 128 dimensions. They are not automatically segmented anatomical landmarks.")
    body(doc, "Graph message passing connects each region to its horizontal and vertical neighbours. Normalized neighbour features are processed through a 128-to-128 linear layer with GELU activation and layer normalization before residual addition. A learnable classification token is prepended to the four region tokens. Two Transformer encoder layers, each with four attention heads, 384-dimensional feed-forward width, GELU activation and 0.2 dropout, produce a whole-knee representation.")

    single = doc.add_section(WD_SECTION.CONTINUOUS)
    set_columns(single, 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    architecture_picture = p.add_run().add_picture(str(ARCHITECTURE), width=Inches(7.05))
    set_picture_alt_text(
        architecture_picture,
        "Seven-stage architecture from knee X-ray preprocessing through CNN encoding, graph learning, Transformer attention, multitask outputs, and the clinical dashboard.",
    )
    caption(doc, 1, "Complete processing architecture from a single X-ray to multitask research outputs.")
    two_again = doc.add_section(WD_SECTION.CONTINUOUS)
    set_columns(two_again, 2, 340)

    subheading(doc, "D", "Clinical Teacher and Multitask Learning")
    body(doc, "A weighted logistic-regression teacher implemented as a PyTorch linear layer used seven standardized variables: age, body mass index, WOMAC-derived pain, total WOMAC, current clinical effusion presence, pain-score change and WOMAC-score change. Missing values were median-imputed using the training partition. The teacher achieved an AUROC of 0.636 on 2,234 clinical test records. Its output supplied a soft training target rather than a runtime input.")
    body(doc, "Five prediction heads operate on the shared representation: five KL logits, current-effusion presence, 24-month effusion presence, normalized pain score and normalized pain change. The total objective combines KL cross-entropy, weighted focal losses for current and future effusion, teacher binary cross-entropy, pain Smooth L1 and pain-change Smooth L1. The corresponding weights are 1.0, 0.9, 1.5, 0.25, 0.45 and 0.30. A focal-loss gamma of 1.5 reduces easy-negative dominance [7].")

    subheading(doc, "E", "Training and Validation")
    body(doc, "Participant-grouped five-fold cross-validation prevents records from one individual from appearing in both training and validation partitions. Approximate stratification uses current effusion, future effusion and maximum KL grade. AdamW optimisation uses a learning rate of 0.0007, weight decay of 0.0002, cosine annealing, gradient clipping at 2.0 and at most 30 epochs. Early stopping begins after epoch eight with patience of six epochs. The ResNet backbone is frozen during final training, leaving 431,881 of 11,608,393 parameters trainable.")
    body(doc, "One model is retained for each fold. During inference, calibrated current and future probabilities, pain scores and pain changes are averaged; KL softmax vectors are averaged before grade selection. Each binary head uses affine logit calibration fitted on its fold. Operating thresholds maximise Youden's J statistic. Fold-to-fold standard deviation is displayed as ensemble agreement and must not be interpreted as clinical certainty.")

    main_heading(doc, "IV", "Implementation")
    body(doc, "The implementation uses Python, PyTorch, torchvision, Pillow, NumPy, pandas and Streamlit. The application accepts PNG, JPEG or TIFF knee radiographs, displays an image preview and contrast check, performs cached ensemble inference, reports radiographic OA severity, current and 24-month effusion-presence probabilities, pain-related estimates, progression-proxy information and model agreement, and exports a structured JSON report. Removing or changing the image clears the previous prediction to prevent stale results.")
    body(doc, "A separate non-neural alignment-screening module estimates upper femoral and lower tibial shaft centrelines from bright-pixel row centroids in a resized crop. The absolute difference is reported as an image-plane deviation. Because the input is a cropped knee rather than a full-limb standing radiograph, this value is not a clinical hip-knee-ankle or varus-valgus measurement.")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    application_picture = p.add_run().add_picture(str(APP_SCREEN), width=Inches(3.25))
    set_picture_alt_text(
        application_picture,
        "Streamlit results showing image-derived KOA severity, effusion-presence probabilities, pain estimate, risk level, and unavailable fluid-volume fields.",
    )
    caption(doc, 2, "Streamlit analysis interface showing image-derived severity and longitudinal proxy outputs.")

    main_heading(doc, "V", "Experimental Results")
    body(doc, "Out-of-fold predictions were used for evaluation. The five-grade KL task achieved 46.32% exact accuracy, 48.32% balanced accuracy, mean absolute error of 0.755 grades and quadratic weighted kappa of 0.580. Although exact accuracy is modest, 81.34% of predictions were within one KL grade. Per-grade recall was 0.694, 0.209, 0.295, 0.453 and 0.765 for KL0 through KL4, respectively; KL1 was the most difficult class.")
    add_table(doc, ["Task", "Metric", "Result"], [
        ["KL grade", "Exact accuracy", "46.32%"],
        ["KL grade", "Within one grade", "81.34%"],
        ["KL grade", "Quadratic kappa", "0.580"],
        ["Current effusion", "AUROC / AP", "0.641 / 0.234"],
        ["24-month effusion", "AUROC / AP", "0.642 / 0.262"],
        ["Pain score", "MAE", "1.166 / 10"],
        ["Pain change", "MAE", "0.899 points"],
    ], widths=[1.05, 1.15, 1.05], caption_text="TABLE II   OUT-OF-FOLD PERFORMANCE")
    body(doc, "For current effusion presence, accuracy was 59.61%, sensitivity 61.75%, specificity 59.22%, precision 21.56%, F1 score 0.320, AUROC 0.641 and Brier score 0.126. For the 24-month target, accuracy was 63.01%, sensitivity 55.77%, specificity 64.53%, precision 24.83%, F1 score 0.344, AUROC 0.642 and Brier score 0.138. The modest AUROC values indicate limited discrimination and should not be described as clinical diagnostic accuracy.")

    main_heading(doc, "VI", "Results and Discussion")
    body(doc, "The results support technical feasibility but not clinical deployment. The ordinal KL output retained meaningful structure, as shown by the 81.34% within-one-grade rate and moderate quadratic kappa, while exact classification remained difficult for adjacent grades. Minority representation was especially limited for KL4, and early-grade ambiguity affected KL1 and KL2 performance.")
    body(doc, "Effusion-presence AUROC near 0.64 indicates that radiographs contain only a weak or indirect signal for the physical-examination labels. The model may learn structural correlates of inflammatory burden, but radiographs do not directly visualise synovial fluid. Therefore, the outputs are appropriately framed as clinical-risk probabilities learned from matched records, not fluid volume, synovitis grade or MRI-confirmed effusion. Pain is also subjective; its image-derived estimate cannot replace patient reporting.")
    body(doc, "Graph mixing and self-attention provide a structured mechanism for comparing image regions, while multitask learning shares supervision among related outcomes. However, the current four nodes are fixed pooled regions. Ablation studies are required to determine whether graph and Transformer components improve performance over the ResNet18 backbone alone.")

    main_heading(doc, "VII", "Limitations and Future Work")
    body(doc, "The study has several limitations. Image provenance and redistribution rights require final confirmation. KL4 contains only 136 images. No independent external test cohort or clinician-centre analysis is available. Calibration and model selection use validation-fold information and require nested or external confirmation. The graph nodes are not anatomical landmarks, the backbone is frozen and ImageNet-specific, and no explainability study has yet established which radiographic regions drive each head.")
    body(doc, "Future work should compare CNN-only, CNN-plus-graph, CNN-plus-Transformer and complete models; fine-tune later ResNet stages; report bootstrap 95% confidence intervals, ROC and precision-recall curves; evaluate calibration; perform subgroup analysis; add Grad-CAM or attention-map review; and validate on an untouched external cohort. MRI segmentation masks or measured volumes would be required for a separate fluid-quantification task. They cannot be inferred by converting clinical grades into millilitres.")

    main_heading(doc, "VIII", "Conclusion")
    body(doc, "This paper presented a hybrid ResNet18-Graph-Transformer framework for automated KOA severity and clinically supervised risk analysis from one knee radiograph. Spatial graph message passing models neighbourhood relationships, Transformer attention aggregates global information and multitask heads estimate KL grade, effusion-presence risk and pain-related outcomes. Patient-grouped cross-validation reduced participant leakage, and calibrated five-model averaging supported stable application inference. The results demonstrate a working research pipeline with meaningful ordinal KL behaviour, but modest effusion discrimination and the absence of external validation limit clinical claims. The system should therefore be treated as a research prototype for further validation rather than a diagnostic device.")

    main_heading(doc, "", "References")
    references = [
        "J. H. Kellgren and J. S. Lawrence, 'Radiological assessment of osteo-arthrosis,' Ann. Rheum. Dis., vol. 16, no. 4, pp. 494-502, 1957.",
        "A. Tiulpin, J. Thevenot, E. Rahtu, P. Lehenkari, and S. Saarakkala, 'Automatic knee osteoarthritis diagnosis from plain radiographs: A deep learning-based approach,' Sci. Rep., vol. 8, Art. no. 1727, 2018.",
        "A. Tiulpin and S. Saarakkala, 'Automatic grading of individual knee osteoarthritis features in plain radiographs using deep convolutional neural networks,' Diagnostics, vol. 10, no. 11, Art. no. 932, 2020.",
        "W. Li et al., 'Deep learning-assisted knee osteoarthritis automatic grading on plain radiographs: The value of multiview X-ray images and prior knowledge,' Quant. Imaging Med. Surg., vol. 13, no. 6, pp. 3587-3601, 2023.",
        "T. N. Kipf and M. Welling, 'Semi-supervised classification with graph convolutional networks,' in Proc. Int. Conf. Learn. Representations, 2017.",
        "A. Vaswani et al., 'Attention is all you need,' in Adv. Neural Inf. Process. Syst., vol. 30, 2017.",
        "T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollar, 'Focal loss for dense object detection,' in Proc. IEEE Int. Conf. Comput. Vis., pp. 2980-2988, 2017.",
        "K. He, X. Zhang, S. Ren, and J. Sun, 'Deep residual learning for image recognition,' in Proc. IEEE Conf. Comput. Vis. Pattern Recognit., pp. 770-778, 2016.",
    ]
    for i, ref in enumerate(references, 1):
        add_reference(doc, i, ref)

    # Apply page numbers in each section footer.
    for section in doc.sections:
        footer = section.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.clear()
        run = p.add_run()
        fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
        fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
        text = OxmlElement("w:t"); text.text = "1"
        fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
        for el in (fld_begin, instr, fld_sep, text, fld_end): run._r.append(el)
        set_run_font(run, 8)

    props = doc.core_properties
    props.title = "Graph Transformer for KOA Severity Analysis using Medical Images"
    props.subject = "IEEE-style conference paper on radiographic knee osteoarthritis analysis"
    props.author = "Gomathysankar R; Devendhra A; Varun S; Saranya G"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
