"""Create the complete 46-topic KOA project report requested by the user."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from build_ieee_project_dossier import (
    ARCHITECTURE,
    add_body,
    add_bullets,
    add_heading,
    add_page_number,
    add_table,
    set_font,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "Graph_Transformer_KOA_Complete_46_Topic_Report.docx"


TOPICS = [
    "Final project title", "One line description", "Paper ready abstract", "Keywords", "Background",
    "Problem statement", "Main objectives", "Scope of the project", "Data sources", "KL grade distribution",
    "Effusion label construction", "Clinical variables", "Clinical teacher model", "Image preprocessing",
    "Data augmentation", "Complete model architecture", "ResNet18 image encoder", "Spatial token generation",
    "Graph message passing algorithm", "Transformer encoder", "Use of artificial neural networks",
    "Multitask prediction heads", "Reason for multitask learning", "Training loss", "Optimisation settings",
    "Cross validation design", "Five model ensemble", "Probability calibration", "Threshold selection",
    "Evaluation metrics", "Verified experimental results", "KL grade results", "Pain prediction results",
    "Alignment screening algorithm", "Application outputs", "Streamlit application", "Research contributions",
    "Comparison with related research", "Results interpretation", "Major limitations",
    "Required experiments before IEEE submission", "Ethical and reproducibility requirements",
    "Suggested IEEE paper structure", "Paper ready conclusion", "Claims that may and may not be made",
    "Current software verification status",
]


def configure(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(0.72), Inches(0.65)
    section.left_margin, section.right_margin = Inches(0.8), Inches(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Aptos")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    for level, size in ((1, 16), (2, 12), (3, 11)):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Aptos Display"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Aptos Display")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos Display")
        style.font.size, style.font.bold = Pt(size), True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(11)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = True
    title = doc.styles["Title"]
    title.font.name = "Aptos Display"
    title._element.rPr.rFonts.set(qn("w:ascii"), "Aptos Display")
    title._element.rPr.rFonts.set(qn("w:hAnsi"), "Aptos Display")
    title.font.size, title.font.bold = Pt(28), True
    title.font.color.rgb = RGBColor(0, 0, 0)
    ppr = title._element.get_or_add_pPr()
    border = ppr.find(qn("w:pBdr"))
    if border is not None:
        ppr.remove(border)
    add_page_number(section.footer.paragraphs[0])


def topic(doc: Document, number: int, title: str) -> None:
    add_heading(doc, f"{number} {title}", 1)


def build() -> None:
    doc = Document()
    configure(doc)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(90)
    set_font(p.add_run("COMPLETE PROJECT REPORT"), size=12, bold=True, color=RGBColor(0x2E, 0x75, 0xB6))
    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Graph Transformer for KOA Severity Analysis using Medical Images")
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_before = Pt(14)
    set_font(sub.add_run("All 46 technical topics for IEEE conference paper preparation"), size=14, color=RGBColor(0x44, 0x44, 0x44))
    if ARCHITECTURE.exists():
        pic = doc.add_paragraph()
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.space_before = Pt(30)
        pic.add_run().add_picture(str(ARCHITECTURE), width=Inches(6.4))
    foot = doc.add_paragraph()
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    foot.paragraph_format.space_before = Pt(22)
    set_font(foot.add_run("Verified implementation record  |  September 2026"), size=10, bold=True, color=RGBColor(0x55, 0x55, 0x55))
    doc.add_page_break()

    add_heading(doc, "Contents", 1)
    contents = add_table(doc, ["No", "Topic", "No", "Topic"], [
        [str(i + 1), TOPICS[i], str(i + 24), TOPICS[i + 23]] for i in range(23)
    ], [0.48, 2.85, 0.48, 2.85])
    doc.add_page_break()

    topic(doc, 1, TOPICS[0])
    add_body(doc, "Graph Transformer for KOA Severity Analysis using Medical Images")
    add_body(doc, "For an IEEE manuscript, the more precise alternative Graph Transformer for Knee Osteoarthritis Severity and Clinical Risk Analysis from Knee Radiographs accurately identifies the implemented modality. The current system accepts radiographs only, although the guide-approved title uses the broader term medical images.")

    topic(doc, 2, TOPICS[1])
    add_body(doc, "The project is an image-only knee osteoarthritis research system that combines a pretrained ResNet18, spatial graph message passing, Transformer self-attention, multitask learning and ensemble inference to estimate radiographic severity and associated clinical-risk signals from a single knee X-ray.")

    topic(doc, 3, TOPICS[2])
    add_body(doc, "Knee osteoarthritis (KOA) is a progressive musculoskeletal disorder characterised by joint-space narrowing, osteophyte formation, subchondral sclerosis, pain and reduced mobility. Conventional radiographic assessment commonly uses the Kellgren-Lawrence (KL) grading system; however, manual interpretation is time-consuming and subject to inter-observer variability. This work presents a hybrid graph-Transformer framework for automated KOA severity and clinical-risk analysis from a single knee radiograph. The proposed architecture uses an ImageNet-pretrained ResNet18 to extract radiographic features, adaptive pooling to generate four spatial region tokens, graph message passing to exchange information between neighbouring regions and a two-layer Transformer encoder to model global dependencies. Multitask output heads estimate KL grade, current clinical effusion-presence probability, 24-month effusion-presence probability, pain score and pain-score change. Model development used 6,093 knee radiographs matched with longitudinal clinical records from 3,095 participants. Five-fold approximately stratified patient-grouped cross-validation was employed, while weighted focal loss addressed outcome imbalance. The ensemble achieved an out-of-fold KL-grade accuracy of 46.3 percent, within-one-grade accuracy of 81.3 percent, quadratic weighted kappa of 0.580, current-effusion AUROC of 0.641 and 24-month effusion AUROC of 0.642. A Streamlit interface provides image-only inference, model-agreement information and downloadable reports. The system is intended as a research prototype and not as a clinical diagnostic device.")

    topic(doc, 4, TOPICS[3])
    add_bullets(doc, ["Knee osteoarthritis", "Kellgren-Lawrence grading", "Knee radiograph", "Graph neural network", "Transformer", "Transfer learning", "Multitask learning", "Clinical-risk prediction"])

    topic(doc, 5, TOPICS[4])
    add_body(doc, "KOA affects cartilage, subchondral bone and surrounding joint structures. Important X-ray findings include joint-space narrowing, osteophytes, subchondral sclerosis and bone-shape change. The KL scale ranges from grade 0, representing no radiographic OA, to grade 4, representing severe OA. Manual assessment can vary between readers, and early grades are particularly difficult because the radiographic changes are subtle.")
    add_table(doc, ["KL grade", "Interpretation"], [["0", "No radiographic OA"], ["1", "Doubtful OA"], ["2", "Mild OA"], ["3", "Moderate OA"], ["4", "Severe OA"]], [1.5, 5.2])

    topic(doc, 6, TOPICS[5])
    add_body(doc, "Manual KL grading is subjective, while a conventional CNN may emphasize local texture without explicitly modelling relationships among knee regions. The project investigates whether a hybrid CNN-Graph-Transformer can estimate current radiographic severity and clinically supervised risk signals from one X-ray without requiring clinical data during application use.")

    topic(doc, 7, TOPICS[6])
    add_bullets(doc, ["Estimate current KL grade and OA severity.", "Estimate same-visit and 24-month effusion-presence probabilities.", "Estimate pain score and pain change.", "Combine local CNN features with graph and Transformer interactions.", "Prevent participant leakage through grouped validation.", "Provide a usable application and downloadable report."])

    topic(doc, 8, TOPICS[7])
    add_table(doc, ["The system performs", "The system does not perform"], [["KL-grade estimation", "Clinical diagnosis"], ["Radiographic OA categorisation", "Direct cartilage measurement"], ["Effusion-presence risk estimation", "Fluid-volume measurement in millilitres"], ["Image-plane alignment screening", "Clinical hip-knee-ankle measurement"], ["Research-only inference", "Treatment decision making"]], [3.35, 3.35])

    topic(doc, 9, TOPICS[8])
    add_body(doc, "Two connected cohorts are used. The clinical teacher dataset contains 14,752 longitudinal knee records from 4,126 participants. The final image cohort contains 6,093 radiographs from 3,095 participants that could be matched to complete baseline and follow-up targets. These counts must never be presented as the same dataset.")
    add_table(doc, ["Source", "Participants", "Records or images", "Purpose"], [["OAI clinical teacher", "4,126", "14,752 records", "Clinical soft-target model"], ["Matched radiographs", "3,095", "6,093 X-rays", "Final image-model training and validation"]], [1.75, 1.2, 1.45, 2.3])
    add_table(doc, ["Clinical visit code", "Time"], [["00", "Baseline"], ["03", "24 months"], ["06", "48 months"]], [3.35, 3.35])

    topic(doc, 10, TOPICS[9])
    add_table(doc, ["KL grade", "Images", "Percentage"], [["0", "2,360", "38.73%"], ["1", "1,182", "19.40%"], ["2", "1,652", "27.11%"], ["3", "763", "12.52%"], ["4", "136", "2.23%"]], [2.2, 2.2, 2.3])
    add_body(doc, "KL4 is strongly under-represented, while KL0 is the largest class. Class-weighted cross-entropy is used to reduce majority-class dominance.")

    topic(doc, 11, TOPICS[10])
    add_body(doc, "Clinical effusion presence is labelled positive when either the knee-effusion bulge sign or patellar-tap field indicates presence. The current target is matched to the baseline image visit. The future target uses the same participant and knee at 24 months. These are binary physical-examination outcomes, not MRI measurements, effusion-severity grades or measured fluid volumes.")
    add_table(doc, ["Target", "Positive", "Negative", "Prevalence"], [["Current", "936", "5,157", "15.36%"], ["24-month future", "1,058", "5,035", "17.36%"]], [2.2, 1.4, 1.4, 1.7])

    topic(doc, 12, TOPICS[11])
    add_bullets(doc, ["Age", "Body mass index", "WOMAC-derived pain score", "Total WOMAC score", "Current clinical effusion presence", "Pain-score change", "WOMAC-score change"])
    add_body(doc, "Missing values are median-imputed using the training partition. Each feature is standardized using its training mean and standard deviation. The deployed application does not request these variables.")

    topic(doc, 13, TOPICS[12])
    add_body(doc, "The clinical teacher is a weighted logistic-regression model implemented as a PyTorch linear layer. It predicts future effusion presence using seven standardized clinical variables. Its probability is added as a soft training target for the image model, a form of teacher-student distillation. The teacher achieved test AUROC 0.636, sensitivity 51.1 percent and specificity 68.1 percent on 2,234 clinical records.")

    topic(doc, 14, TOPICS[13])
    add_bullets(doc, ["Convert to grayscale.", "Crop approximately 3.5 percent from each border.", "Apply automatic contrast enhancement with a 0.5 percent cutoff.", "Fit to 224 by 224 pixels with Lanczos resampling.", "Scale pixels to zero through one.", "Repeat grayscale into three channels and apply ImageNet normalization."])
    add_body(doc, "The ImageNet mean values are 0.485, 0.456 and 0.406; the standard deviations are 0.229, 0.224 and 0.225.")

    topic(doc, 15, TOPICS[14])
    add_table(doc, ["Augmentation", "Setting", "Purpose"], [["Rotation", "-5 to +5 degrees", "Position robustness"], ["Contrast", "0.88 to 1.12", "Exposure robustness"], ["Brightness", "0.92 to 1.08", "Intensity robustness"], ["Reflection", "Probability 0.5", "Left-right variation"], ["Token noise", "Standard deviation 0.008", "Head regularisation"]], [1.6, 2.1, 3.0])

    topic(doc, 16, TOPICS[15])
    if ARCHITECTURE.exists():
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(ARCHITECTURE), width=Inches(6.65))
        c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(c.add_run("Figure 1  Complete project architecture"), size=9, italic=True, color=RGBColor(0x55, 0x55, 0x55))
    add_body(doc, "Processing order: X-ray, preprocessing, pretrained ResNet18, adaptive two-by-two pooling, four spatial tokens, 512-to-128 projection, graph mixing, classification token, positional embeddings, two Transformer layers, shared representation, five task heads, probability calibration and five-model ensemble.")

    topic(doc, 17, TOPICS[16])
    add_body(doc, "An ImageNet-pretrained ResNet18 supplies local representations related to bone contours, joint-space appearance and radiographic texture. The final pooling and classifier are removed. The backbone is frozen during final training to reduce computation and overfitting.")
    add_table(doc, ["Property", "Value"], [["Total model parameters", "11,608,393"], ["Trainable after freezing", "431,881"], ["Input", "224 x 224 x 3"], ["Backbone", "ImageNet-pretrained ResNet18"]], [3.7, 3.0])

    topic(doc, 18, TOPICS[17])
    add_body(doc, "Adaptive average pooling converts the convolutional feature map into a two-by-two grid. This creates four 512-dimensional vectors. A learned linear projection maps every vector to 128 dimensions. The tokens are broad fixed image regions rather than clinically segmented anatomical structures.")

    topic(doc, 19, TOPICS[18])
    add_body(doc, "The four tokens form graph nodes. Each node connects to itself and its horizontal and vertical neighbours. Normalized neighbour features pass through a 128-to-128 linear layer, GELU activation and layer normalization, then are added residually to the original token. The graph supplies an explicit local spatial relationship before global attention.")
    add_body(doc, "The normalized adjacency rows are [1,1,1,0]/3, [1,1,0,1]/3, [1,0,1,1]/3 and [0,1,1,1]/3.")

    topic(doc, 20, TOPICS[19])
    add_table(doc, ["Transformer setting", "Value"], [["Sequence", "Four region tokens plus one classification token"], ["Embedding width", "128"], ["Layers", "2"], ["Attention heads", "4"], ["Feed-forward width", "384"], ["Dropout", "0.2"], ["Activation", "GELU"]], [3.7, 3.0])
    add_body(doc, "Self-attention lets every region interact with every other region. The classification-token output is passed through layer normalization, a linear layer, GELU and dropout 0.3 before task-specific prediction.")

    topic(doc, 21, TOPICS[20])
    add_body(doc, "Yes, the project uses artificial neural networks. The complete system is a hybrid deep ANN containing convolutional layers, graph-message linear layers, Transformer feed-forward layers and fully connected output heads. CNN, graph and Transformer components are not four unrelated models; they are connected components of one architecture.")

    topic(doc, 22, TOPICS[21])
    add_table(doc, ["Prediction head", "Output"], [["KL", "Five logits for grades 0 to 4"], ["Current effusion", "One presence logit"], ["Future effusion", "One 24-month presence logit"], ["Pain", "One normalized current score"], ["Pain change", "One normalized follow-up change"]], [3.2, 3.5])

    topic(doc, 23, TOPICS[22])
    add_body(doc, "Related tasks can share useful features. KL severity supplies structural supervision, effusion heads supply same-visit and longitudinal clinical supervision, and pain heads supply symptom-related supervision. Joint learning may regularize the representation, although noisy or weakly related targets can also cause negative transfer.")

    topic(doc, 24, TOPICS[23])
    add_body(doc, "The total objective combines KL cross-entropy, 1.5 times future-effusion focal loss, 0.9 times current-effusion focal loss, 0.25 times clinical-teacher binary cross-entropy, 0.45 times pain Smooth L1 and 0.30 times pain-change Smooth L1. Focal-loss gamma is 1.5. Positive weights are the fold-specific ratio of negative to positive observations.")

    topic(doc, 25, TOPICS[24])
    add_table(doc, ["Setting", "Value"], [["Optimizer", "AdamW"], ["Learning rate", "0.0007"], ["Weight decay", "0.0002"], ["Epoch limit", "30"], ["Training batch", "256"], ["Validation batch", "512"], ["Scheduler", "Cosine annealing"], ["Gradient clip", "2.0"], ["Random seed", "42"], ["Early stopping", "Six epochs of patience after epoch eight"]], [3.5, 3.2])

    topic(doc, 26, TOPICS[25])
    add_body(doc, "Five-fold approximately stratified patient-grouped validation keeps every record from one participant inside one fold. Participant strata use current effusion, future effusion and maximum KL grade. Fold validation sizes are 1,236, 1,222, 1,220, 1,212 and 1,203 radiographs.")

    topic(doc, 27, TOPICS[26])
    add_body(doc, "One head model is trained for every validation fold, producing five ensemble members. During inference their calibrated current and future probabilities, pain scores and pain changes are averaged. KL softmax vectors are averaged before selecting the largest grade. Ensemble standard deviation represents consistency among members, not clinical certainty.")

    topic(doc, 28, TOPICS[27])
    add_body(doc, "Each fold learns an affine calibration scale and bias for current and future effusion logits using LBFGS and binary cross-entropy. The calibrated probability is the sigmoid of scale multiplied by the raw logit plus bias. This attempts to make raw scores more interpretable as probabilities.")

    topic(doc, 29, TOPICS[28])
    add_body(doc, "Operating thresholds maximize Youden's J, defined as sensitivity plus specificity minus one. Saved thresholds are 0.1613 for current effusion and 0.1892 for future effusion. User-interface risk categories use separate explanatory boundaries: low below 35 percent, moderate from 35 to below 65 percent and high at or above 65 percent. These are not clinical treatment boundaries.")

    topic(doc, 30, TOPICS[29])
    add_bullets(doc, ["Accuracy: proportion of all correct predictions.", "Sensitivity: proportion of positive cases correctly identified.", "Specificity: proportion of negative cases correctly identified.", "Precision: proportion of positive predictions that are correct.", "F1: harmonic balance of precision and sensitivity.", "AUROC: discrimination across thresholds.", "Average precision: precision-recall performance for imbalanced outcomes.", "Brier score: mean squared probability error.", "Quadratic weighted kappa: agreement that penalizes distant KL errors more strongly."])

    topic(doc, 31, TOPICS[30])
    add_table(doc, ["Metric", "Current effusion", "24-month effusion"], [["AUROC", "0.641", "0.642"], ["Average precision", "0.234", "0.262"], ["Accuracy", "59.61%", "63.01%"], ["Sensitivity", "61.75%", "55.77%"], ["Specificity", "59.22%", "64.53%"], ["Precision", "21.56%", "24.83%"], ["F1", "0.320", "0.344"], ["Brier score", "0.126", "0.138"]], [2.7, 2.0, 2.0])
    add_table(doc, ["Target", "True negative", "False positive", "False negative", "True positive"], [["Current", "3,054", "2,103", "358", "578"], ["Future", "3,249", "1,786", "468", "590"]], [1.4, 1.3, 1.4, 1.4, 1.3])

    topic(doc, 32, TOPICS[31])
    add_table(doc, ["KL metric", "Result"], [["Exact accuracy", "46.32%"], ["Balanced accuracy", "48.32%"], ["Within-one-grade accuracy", "81.34%"], ["Mean absolute error", "0.755 grades"], ["Quadratic weighted kappa", "0.580"]], [4.1, 2.6])
    add_table(doc, ["Actual", "Pred 0", "Pred 1", "Pred 2", "Pred 3", "Pred 4"], [["KL0", "1,637", "334", "281", "99", "9"], ["KL1", "589", "247", "244", "96", "6"], ["KL2", "450", "306", "488", "345", "63"], ["KL3", "69", "61", "151", "346", "136"], ["KL4", "0", "0", "3", "29", "104"]], [1.0, 1.14, 1.14, 1.14, 1.14, 1.14])
    add_body(doc, "Per-grade recall is 0.694, 0.209, 0.295, 0.453 and 0.765 for KL0 through KL4 respectively. KL1 is the most difficult grade.")

    topic(doc, 33, TOPICS[32])
    add_table(doc, ["Output", "Metric", "Result"], [["Pain score", "Mean absolute error", "1.166 on a 0-to-10 scale"], ["Pain change", "Mean absolute error", "0.899 points"]], [1.8, 2.1, 2.8])
    add_body(doc, "Pain is subjective and patient-reported. The output is an image-derived estimate, not a replacement for asking the patient.")

    topic(doc, 34, TOPICS[33])
    add_body(doc, "A separate non-neural heuristic resizes the image to 256 by 256, extracts bright-pixel centroids in upper femoral and lower tibial shaft regions, fits weighted least-squares centrelines and calculates their absolute angular difference. Values below 3 degrees are near-straight, 3 to below 7 are mild and 7 or above are marked. This is not a clinical hip-knee-ankle or varus-valgus measurement.")

    topic(doc, 35, TOPICS[34])
    add_table(doc, ["Output", "Source"], [["KL grade", "Direct learned output"], ["OA severity", "Rule mapping from KL"], ["Current effusion probability", "Direct learned output"], ["Future effusion probability", "Direct learned output"], ["Progression proxy", "Future-effusion probability reused as proxy"], ["Pain score", "Direct learned estimate"], ["Pain trajectory", "Rule from pain change"], ["Suggested pathway", "Rule-based wording"], ["Alignment", "Separate image heuristic"], ["Agreement", "Five-model standard deviation"]], [2.8, 3.9])

    topic(doc, 36, TOPICS[35])
    add_bullets(doc, ["Single PNG, JPEG or TIFF uploader", "Image preview and contrast check", "Animated analysis sequence", "Severity and probability cards", "Progression timeline", "Alignment screening", "Model intelligence tab", "Downloadable JSON report", "Automatic reset when the image changes or is removed"])
    add_body(doc, "The software stack comprises Python, PyTorch, torchvision, Pillow, NumPy, pandas and Streamlit.")

    topic(doc, 37, TOPICS[36])
    add_bullets(doc, ["Hybrid transfer-learning, graph and Transformer representation.", "Structured four-region interaction before self-attention.", "Multitask KL, clinical-risk and pain supervision.", "Clinical teacher supervision with X-ray-only deployment.", "Patient-grouped five-fold validation.", "Five-member calibrated ensemble.", "Interactive research dashboard and report generation."])
    add_body(doc, "The paper should describe these as investigated contributions rather than claim global architectural novelty without a formal novelty search.")

    topic(doc, 38, TOPICS[37])
    add_table(doc, ["Study", "Approach", "Relation to this project"], [["Tiulpin et al. 2019", "Radiograph CNN plus clinical fusion", "Supports image and clinical progression modelling"], ["Konwer et al. 2022", "Temporal representation and Vision Transformer", "Supports temporal context for single-image inference"], ["Li et al. 2023", "Multiview X-rays and prior knowledge", "Supports structured prior information"], ["Zhao et al. 2025", "Meta-analysis of KL grading", "Confirms difficulty of early KL grades"], ["Ensemble KL study 2023", "Multiple deep networks", "Supports ensemble consistency"]], [1.6, 2.25, 2.85])

    topic(doc, 39, TOPICS[38])
    add_body(doc, "The model learned meaningful ordinal structure: 81.34 percent of predictions were within one KL grade, although exact accuracy was 46.32 percent. Effusion AUROC near 0.64 represents modest discrimination, not diagnosis. Low precision reflects both imperfect discrimination and positive prevalence below 18 percent. The system is best described as a feasibility study.")

    topic(doc, 40, TOPICS[39])
    add_bullets(doc, ["Image provenance and redistribution rights require confirmation.", "KL4 contains only 136 images.", "No independent external validation is available.", "Effusion labels are physical-examination presence signs, not MRI or fluid volume.", "Pain is indirectly estimated.", "The progression proxy is not future KL progression.", "The backbone is frozen and ImageNet-specific.", "Graph nodes are fixed regions, not landmarks.", "No complete ablation, fairness or acquisition-centre analysis exists.", "Calibration and model selection use validation-fold information, requiring nested or external confirmation."])

    topic(doc, 41, TOPICS[40])
    add_bullets(doc, ["Compare CNN-only, CNN plus graph, CNN plus Transformer and the complete model.", "Measure the separate effect of the clinical teacher and ensemble.", "Calculate bootstrap 95 percent confidence intervals.", "Add ROC, precision-recall and calibration curves.", "Use an untouched external test cohort.", "Add subgroup and duplicate-image analyses.", "Add Grad-CAM or attention-map review.", "Evaluate ordinal losses such as CORAL."])

    topic(doc, 42, TOPICS[41])
    add_bullets(doc, ["Verify the licence and data-use agreement for every source.", "Remove participant identifiers from public outputs.", "Confirm institutional ethics or exemption requirements.", "Record package versions, random seeds, splits and checkpoint hashes.", "Do not publicly redistribute controlled OAI data without permission.", "Report weak and negative findings as well as positive results.", "State that the system is retrospective research software, not a medical device."])

    topic(doc, 43, TOPICS[42])
    add_table(doc, ["IEEE section", "Content"], [["Introduction", "Clinical motivation, gap, objectives and contributions"], ["Related work", "KOA grading, progression, graphs, Transformers and multitask learning"], ["Materials and methods", "Cohorts, labels, preprocessing, model, losses and validation"], ["Results", "Metrics, confusion matrices, confidence intervals and ablations"], ["Discussion", "Interpretation, comparison, limitations and clinical boundaries"], ["Conclusion", "Verified achievement and future validation"]], [2.1, 4.6])

    topic(doc, 44, TOPICS[43])
    add_body(doc, "This study developed a hybrid graph-Transformer framework for automated knee osteoarthritis analysis from a single radiograph. A pretrained ResNet18 extracted local image features, graph message passing represented spatial relationships and Transformer self-attention modelled global dependencies. Multitask learning enabled simultaneous estimation of KL grade, clinical effusion-presence risk and pain-related outcomes. Patient-grouped five-fold validation reduced participant-level leakage, while focal loss and class weighting addressed imbalanced targets. The model achieved a KL exact accuracy of 46.3 percent, within-one-grade accuracy of 81.3 percent, quadratic weighted kappa of 0.580 and current and future effusion AUROCs of approximately 0.64. The results demonstrate technical feasibility but require external validation, anatomical localisation, ablation experiments and clinically reviewed explainability before stronger claims can be supported.")

    topic(doc, 45, TOPICS[44])
    add_heading(doc, "Permitted claims", 2)
    add_bullets(doc, ["The model analyses one knee X-ray.", "It combines CNN, graph and Transformer components.", "It was evaluated with patient-grouped folds.", "It estimates KL severity and clinical effusion-presence risk.", "Clinical data are used during training rather than application input."])
    add_heading(doc, "Claims that must not be made", 2)
    add_bullets(doc, ["The system diagnoses KOA.", "It achieves 80 to 90 percent clinical accuracy.", "It measures synovial fluid from X-rays.", "Its output is MRI-confirmed.", "The 24-month output is future KL grade.", "The alignment result is a clinical varus-valgus angle.", "The application is ready for hospital deployment."])

    topic(doc, 46, TOPICS[45])
    add_body(doc, "The active Streamlit application and inference modules load successfully, and the application-level test reports no Streamlit exception. Paper metrics were derived directly from saved grouped out-of-fold predictions. Two tests belonging to a deprecated simulated-fluid-volume module currently fail because that obsolete module expects the previous single-model interface and protected artifact hashes. The simulation module is not used by the active application and should be removed or rewritten before public software release.")

    add_heading(doc, "Selected references", 1)
    refs = [
        "[1] A. Tiulpin et al., Multimodal Machine Learning-based Knee Osteoarthritis Progression Prediction from Plain Radiographs and Clinical Data, Scientific Reports, vol. 9, art. 20038, 2019. doi: 10.1038/s41598-019-56527-3.",
        "[2] A. Konwer et al., Temporal Context Matters: Enhancing Single Image Prediction With Disease Progression Representations, IEEE/CVF CVPR, pp. 18824-18835, 2022.",
        "[3] W. Li et al., Deep learning-assisted knee osteoarthritis automatic grading on plain radiographs: the value of multiview X-ray images and prior knowledge, Quantitative Imaging in Medicine and Surgery, vol. 13, no. 6, pp. 3587-3601, 2023.",
        "[4] H. Zhao et al., The value of deep learning-based X-ray techniques in detecting and classifying K-L grades of knee osteoarthritis: a systematic review and meta-analysis, European Radiology, vol. 35, no. 1, pp. 327-340, 2025.",
        "[5] K. He et al., Deep Residual Learning for Image Recognition, IEEE CVPR, pp. 770-778, 2016.",
        "[6] A. Vaswani et al., Attention Is All You Need, Advances in Neural Information Processing Systems, vol. 30, 2017.",
        "[7] T. N. Kipf and M. Welling, Semi-Supervised Classification with Graph Convolutional Networks, ICLR, 2017.",
        "[8] T. Y. Lin et al., Focal Loss for Dense Object Detection, IEEE ICCV, pp. 2980-2988, 2017.",
    ]
    for ref in refs:
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Inches(0.25); p.paragraph_format.first_line_indent = Inches(-0.25)
        set_font(p.add_run(ref), size=9)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
