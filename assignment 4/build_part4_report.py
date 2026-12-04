"""Build the Part 4 report (PDF) for the portal. Figures are extracted from the executed notebook, so nothing is re-run."""

import base64
import io
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent
NB = OUT / "Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb"
NAVY = colors.HexColor("#17324d")

styles = getSampleStyleSheet()
title = ParagraphStyle("t", parent=styles["Title"], fontSize=16, leading=19, textColor=NAVY, alignment=TA_CENTER, spaceAfter=3)
sub = ParagraphStyle("s", parent=styles["BodyText"], fontSize=9.5, leading=12, alignment=TA_CENTER, spaceAfter=3)
head = ParagraphStyle("h", parent=styles["Heading2"], fontSize=11, leading=13.5, textColor=NAVY, spaceBefore=8, spaceAfter=3)
body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9, leading=11.8, spaceAfter=4)
bullet = ParagraphStyle("bl", parent=body, leftIndent=11, bulletIndent=2, spaceAfter=2)
cell = ParagraphStyle("c", parent=body, fontSize=8, leading=9.8, spaceAfter=0)
cap = ParagraphStyle("cap", parent=body, fontSize=7.8, leading=9.6, textColor=colors.HexColor("#444444"), spaceAfter=5)


def bullets(items):
    return [Paragraph(t, bullet, bulletText="•") for t in items]


def grid(rows, widths, highlight=()):
    data = [[Paragraph(f"<b>{c}</b>" if r == 0 else c, cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths])
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7ef")),
             ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa7b4")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    style += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e7f0eb")) for r in highlight]
    t.setStyle(TableStyle(style))
    return t


nb = json.loads(NB.read_text(encoding="utf8"))


def figure(cell_idx, output_idx, caption, width=17.2):
    out = nb["cells"][cell_idx]["outputs"][output_idx]
    raw = base64.b64decode(out["data"]["image/png"])
    w, h = ImageReader(io.BytesIO(raw)).getSize()
    return KeepTogether([Image(io.BytesIO(raw), width=width * cm, height=width * cm * h / w), Paragraph(caption, cap)])


doc = SimpleDocTemplate(str(OUT / "Part 4 - Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.4 * cm,
                        title="Part 4 - Neural Network, Unsupervised Learning and Interpretability",
                        author="Muzamil Abbas; Abdul Muneeb Maangat")

story = [
    Paragraph("Part 4 | Neural Network, Unsupervised Learning and Interpretability", title),
    Paragraph("Predicting student dropout and academic success", sub),
    Paragraph("<b>CS-13410 Introduction to Machine Learning · Fall 2026 · Assignment 4</b> &nbsp;|&nbsp; <b>Instructor:</b> Salman Ali<br/>"
              "<b>Group members:</b> Muzamil Abbas (70148677); Abdul Muneeb Maangat (70148787)<br/>"
              "<b>Repository:</b> <link href=\"https://github.com/maangatmaangat7-max/IML-7B-Project\" color=\"blue\">github.com/maangatmaangat7-max/IML-7B-Project</link> "
              "(notebook: <i>assignment 4/Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb</i>)",
              ParagraphStyle("hd", parent=body, alignment=TA_CENTER)),

    Paragraph("Summary", head),
    Paragraph("On the same dataset, split and preprocessing as Parts 1-3 (UCI dropout data, 4,424 students, three classes: Dropout / Enrolled / Graduate), "
              "we trained a regularized PyTorch MLP, analysed the unlabelled students with PCA and clustering, compared the network with the best Part 3 model (tuned XGBoost), "
              "and audited both models for interpretability and fairness. <b>The MLP matches XGBoost but does not beat it</b> (nested-CV macro F1 0.716 vs 0.725, not significant). "
              "The clustering isolates an academically inactive group of which 81% drop out. Both models rely mainly on first-year course approvals, and both miss young students' dropouts more often than older students'. "
              "Primary metric is macro F1, as in earlier parts; all numbers are reproducible from the executed notebook.", body),

    Paragraph("1. Neural network with regularization", head),
    Paragraph("The network is a fully connected PyTorch model on the 239 preprocessed columns (<i>Linear → ReLU → Dropout</i> blocks, three softmax logits, AdamW), "
              "wrapped in the scikit-learn API so it uses the identical leakage-free pipeline and folds. Class imbalance is handled by fold-local class weights in the loss, never by resampling. "
              "Three regularizers are used and ablated: <b>dropout</b>, <b>weight decay</b> (AdamW) and <b>early stopping</b> (a stratified 15% slice of each training fold is held out, "
              "patience 15 epochs, best-epoch weights restored). The final configuration, found by 30-draw randomized search inside nested CV, has two hidden layers (128, 64), "
              "dropout 0.56, weight decay 0.0064, learning rate 3·10<super>-4</super>, batch size 256.", body),
    grid([
        ["Model (nested CV, 10 outer folds, training data only)", "Macro F1", "ROC-AUC", "Recall Enrolled"],
        ["MLP, no regularization", "0.674 ± 0.018", "0.852", "0.428"],
        ["MLP, dropout + weight decay", "0.689 ± 0.020", "0.861", "0.442"],
        ["MLP, + early stopping", "0.713 ± 0.011", "0.889", "0.637"],
        ["<b>MLP, tuned</b>", "<b>0.716 ± 0.013</b>", "0.888", "0.618"],
        ["XGBoost, tuned (best Part 3 model)", "0.725 ± 0.012", "0.896", "0.615"],
    ], [8.6, 3.0, 2.6, 3.2], highlight=(4,)),
    Spacer(1, 4),
    figure(7, 0, "Figure 1. Training vs validation loss for three otherwise identical networks. Without regularization the validation loss is lowest at epoch 3, then rises while training loss goes to zero; "
                 "early stopping halts training near the minimum."),
    Paragraph("Early stopping is the regularizer that matters most: relative to dropout + weight decay alone it raises ROC-AUC by +0.028 (corrected paired p = 0.003) and <i>Enrolled</i> recall from 0.44 to 0.64 (p &lt; 0.001). "
              "Dropout and weight decay on their own help only a little (macro F1 +0.015, p = 0.13), and the hyperparameter search adds just +0.003 (p = 0.54). "
              "The ablation is not fully controlled (the early-stopping row also raises the epoch cap, and we did not run early stopping alone), and the selected learning rate and dropout lie at the edge of the search ranges.", body),

    Paragraph("2. Comparison with the best Part 3 model", head),
    grid([
        ["Held-out test set (885 students, scored once)", "Macro F1 [95% CI]", "ROC-AUC", "Recall Dropout / Enrolled / Graduate"],
        ["MLP (tuned)", "0.696 [0.663, 0.728]", "0.885", "0.687 / 0.623 / 0.810"],
        ["XGBoost (tuned, Part 3)", "0.694 [0.661, 0.724]", "0.892", "0.697 / 0.635 / 0.787"],
    ], [5.4, 3.7, 2.0, 6.3]),
    Spacer(1, 3),
    *bullets([
        "<b>Nested CV (the basis for the decision):</b> macro F1 difference MLP − XGBoost = −0.010, corrected paired p = 0.25 (no detectable difference). XGBoost ranks students slightly but significantly better (ROC-AUC 0.896 vs 0.888, p = 0.015). <i>Enrolled</i> recall is equal (0.618 vs 0.615).",
        "<b>Held-out test:</b> the paired-bootstrap difference is +0.002 (95% interval −0.022 to +0.027). Five MLP seeds give test macro F1 0.702 ± 0.006, so seed noise is comparable to the model gap.",
        "<b>Conclusion:</b> a regularized MLP is a competitive alternative, not an improvement. Together with Part 3 (four model families, one ceiling near 0.72-0.73) this suggests the limit is the information in the data, not the model class. "
        "XGBoost remains our best model because it is as accurate, ranks slightly better and supports exact tree-SHAP attributions.",
    ]),

    Paragraph("3. Unsupervised analysis: PCA and clustering", head),
    Paragraph("Labels were not used to fit anything; they only interpret the result afterwards. <b>All 239 columns:</b> PCA and k-means mostly rediscover an artefact. Silhouette picks k = 2 with a 237-student cluster in which every student has transferred credits "
              "(8% in the other cluster); the credited-unit columns are sparse and not clipped by the IQR rule, so they dominate PC1 (37% of variance). The split is unrelated to the outcome (adjusted Rand index −0.008). "
              "<b>Academic and profile columns (24, no one-hot or sparse counts):</b> the structure is meaningful. Silhouette selects k = 2 (0.38), the solution is very stable (ARI 0.994 ± 0.005 over 20 subsamples) and k-means and Ward hierarchical clustering agree (ARI 0.91).", body),
    figure(23, 3, "Figure 2. k-means (k = 2) on the first two principal components, and the Ward dendrogram of the last 16 merges on a 400-student sample.", width=16.0),
    grid([
        ["Cluster", "Students", "Profile", "Outcome mix"],
        ["0: academically inactive", "764 (22%)", "0.18 approved 2nd-semester units, approval rate 0.04, age 26, 19% debtors, 71% tuition up to date", "<b>81% Dropout</b> (82% of the 184 held-out students assigned to it)"],
        ["1: active", "2,775 (78%)", "5.6 approved units per semester, mean grade 12.7, age 22, 9% debtors, 93% tuition up to date", "61% Graduate, 20% Enrolled, 19% Dropout"],
    ], [3.6, 2.0, 7.0, 4.8], highlight=(1,)),
    Spacer(1, 3),
    Paragraph("Without seeing a label, the clustering recovers the most important fact about the problem: who has stopped passing courses. As a classifier this cluster captures about 55% of all dropouts at 81% precision. "
              "Agreement with the three outcomes is modest (ARI 0.20, NMI 0.20) because the in-between <i>Enrolled</i> students are not separated at any k tried; this mirrors the supervised results, where the remaining error sits among students who are passing some courses. "
              "Choosing the 24-column input was done after seeing the 239-column result, so that analysis is exploratory.", body),

    Paragraph("4. Interpretability and fairness discussion", head),
    figure(25, 1, "Figure 3. Mean |SHAP| (XGBoost, test set) for the top 10 raw features per class. The Part 1 feature “2nd approval rate” leads for every class.", width=17.2),
    Paragraph("<b>What the models use.</b> SHAP on XGBoost and permutation importance on both final models agree: the second-semester approval rate (a Part 1 constructed feature) is the largest contributor for all three classes, "
              "followed by tuition fees being up to date, second-semester approved units and the first-semester approval rate; age and course matter much less. Shuffling second-semester approved units costs 0.17 (XGBoost) and 0.19 (MLP) macro F1; "
              "first-semester approved units cost 0.05 and 0.11 and tuition status 0.04 and 0.02; every other raw feature costs about 0.02 or less. In plain terms, the models read how many courses a student passed in the first year. This explains the accuracy ceiling and means importance is predictive, not causal: "
              "a low approval rate is a symptom of disengagement, not a lever.", body),
    figure(30, 1, "Figure 4. Left: dropout recall by group with 95% Wilson intervals. Right: share flagged as Dropout vs actual dropout rate per group (diagonal = perfectly matched).", width=17.2),
    Paragraph("<b>Who is missed and who is falsely alarmed.</b> Dropout base rates differ strongly across groups (55% for students over 25 vs 22% for those 20 or younger; 55% for debtors vs 29%; 46% for men vs 24% for women), and both models' flag rates follow them. "
              "Error rates are the sharper comparison. For XGBoost, dropout recall is 0.85 for students over 25 but 0.55 for those aged 20 or younger, and 0.87 for debtors vs 0.65 for non-debtors, while the false-positive rate is 0.125 vs 0.055 across the age bands and 0.22 vs 0.06 for debtors. "
              "Young dropouts are therefore missed more often, and older or indebted students receive more unnecessary alarms; the MLP shows the same pattern. The gender recall gap is small (0.72 vs 0.68). "
              "Groups with fewer than 30 test students (international, special-needs) cannot be assessed.", body),
    Paragraph("<b>Removing personal attributes is not a remedy.</b> XGBoost refit without gender, age, marital status, nationality and the international flag performs the same (test macro F1 0.701 vs 0.694, difference +0.007, interval −0.006 to +0.021), "
              "but the age-band recall gap only falls from 0.30 to 0.22, because the information is recoverable from the remaining columns (age above 25 predicted with ROC-AUC 0.96, gender 0.78). "
              "The disparities largely inherit real base-rate differences, so equalising them would trade off against accuracy. <b>Responsible use:</b> the model is an early-warning prompt for student support, never an input to admission, funding or disciplinary decisions; "
              "it uses second-semester data so it is an end-of-year-one tool, and recall and false-positive rate should be monitored by age band and debt status every cohort.", body),

    Paragraph("5. Limitations", head),
    *bullets([
        "The test set has 885 students (159 <i>Enrolled</i>), so macro-F1 differences below about 0.03 are within noise; decisions were therefore made on nested CV, and the test set was scored once.",
        "Many comparisons were run without multiple-testing correction, so borderline p-values (0.01-0.1) should be read with caution.",
        "The data come from a single Portuguese institution; results may not transfer to other institutions or cohorts.",
    ]),
]

doc.build(story)
print("Wrote", OUT / "Part 4 - Report.pdf")
