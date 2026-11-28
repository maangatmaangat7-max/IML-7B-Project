"""Build the Part 5 final written report (PDF). Figures are taken from the executed notebooks of Parts 1, 3 and 4."""

import base64
import json
import tempfile
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
NAVY = colors.HexColor("#17324d")

# DejaVu ships with matplotlib and covers the symbols used below (≈, ±, −, ≤).
font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"),
                   ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(font_dir / file)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

styles = getSampleStyleSheet()
title = ParagraphStyle("t", parent=styles["Title"], fontName="DV-B", fontSize=16, leading=20, textColor=NAVY, alignment=TA_CENTER, spaceAfter=4)
sub = ParagraphStyle("s", parent=styles["BodyText"], fontName="DV", fontSize=8.6, leading=11.5, alignment=TA_CENTER, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="DV-B", fontSize=12.5, leading=15, textColor=NAVY, spaceBefore=11, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="DV-B", fontSize=10.2, leading=13, textColor=NAVY, spaceBefore=7, spaceAfter=3)
body = ParagraphStyle("b", parent=styles["BodyText"], fontName="DV", fontSize=9.3, leading=13.0, alignment=TA_JUSTIFY, spaceAfter=5)
bullet = ParagraphStyle("bl", parent=body, leftIndent=11, bulletIndent=2, spaceAfter=2)
cell = ParagraphStyle("c", parent=body, fontSize=7.9, leading=10.0, spaceAfter=0, alignment=0)
caption = ParagraphStyle("cap", parent=body, fontSize=8.0, leading=10.2, textColor=colors.HexColor("#333333"), spaceAfter=6, alignment=TA_CENTER)
ref = ParagraphStyle("ref", parent=body, fontSize=8.0, leading=10.4, leftIndent=12, firstLineIndent=-12, spaceAfter=2, alignment=0)

tmp = Path(tempfile.mkdtemp())


def figure(notebook, cell_index, name):
    """Return the first PNG output of a notebook cell as a file path."""
    nb = json.loads((ROOT / notebook).read_text(encoding="utf-8"))
    for output in nb["cells"][cell_index].get("outputs", []):
        if "image/png" in output.get("data", {}):
            path = tmp / f"{name}.png"
            path.write_bytes(base64.b64decode(output["data"]["image/png"]))
            return path
    raise ValueError(f"No figure in {notebook} cell {cell_index}")


def picture(path, width_cm):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def fig(path, width_cm, text):
    return KeepTogether([picture(path, width_cm), Paragraph(text, caption)])


def bullets(items):
    return [Paragraph(text, bullet, bulletText="•") for text in items]


def grid(rows, widths, highlight=(), caption_text=None):
    data = [[Paragraph(f"<b>{c}</b>" if r == 0 else c, cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7ef")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa7b4")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    style += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#e7f0eb")) for r in highlight]
    t.setStyle(TableStyle(style))
    parts = [t]
    if caption_text:
        parts.append(Paragraph(caption_text, caption))
    return KeepTogether(parts)


P1 = "assignment 1/Part 1 - Data Preparation.ipynb"
P3 = "assignment 3/Part 3 - Ensembles and Hyperparameter Optimisation.ipynb"
P4 = "assignment 4/Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb"
F_CLASSES = figure(P1, 5, "classes")
F_UNITS = figure(P1, 7, "units")
F_BOX3 = figure(P3, 9, "box3")
F_CURVES = figure(P4, 7, "curves")
F_BOX4 = figure(P4, 10, "box4")
F_PCA = figure(P4, 21, "pca")
F_CLUSTERS = figure(P4, 23, "clusters")
F_SHAP = figure(P4, 25, "shap")
F_PERM = figure(P4, 27, "perm")
F_FAIR = figure(P4, 30, "fair")

doc = SimpleDocTemplate(str(OUT / "Final Report - Predicting Student Dropout and Academic Success.pdf"), pagesize=A4,
                        leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2.0 * cm, bottomMargin=1.9 * cm,
                        title="Predicting Student Dropout and Academic Success - Final Report",
                        author="Muzamil Abbas; Abdul Muneeb Maangat")


def footer(canvas, document):
    canvas.saveState()
    canvas.setFont("DV", 7)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2.2 * cm, 1.1 * cm, "CS-13410 Introduction to Machine Learning · Fall 2026 · Final project report")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.1 * cm, f"Page {document.page}")
    canvas.restoreState()


story = [
    Paragraph("Predicting Student Dropout and Academic Success", title),
    Paragraph("From a leakage-free pipeline to tuned ensembles, a neural network, unsupervised structure, interpretability and fairness", sub),
    Paragraph("<b>CS-13410 Introduction to Machine Learning · Fall 2026 · BSCS · The University of Lahore</b><br/>"
              "<b>Instructor:</b> Salman Ali &nbsp;|&nbsp; <b>Group members:</b> Muzamil Abbas (70148677); Abdul Muneeb Maangat (70148787)<br/>"
              "<b>Repository:</b> <link href=\"https://github.com/maangatmaangat7-max/IML-7B-Project\" color=\"blue\">github.com/maangatmaangat7-max/IML-7B-Project</link>",
              ParagraphStyle("hd", parent=sub)),
    Spacer(1, 4),

    Paragraph("Abstract", h1),
    Paragraph(
        "We ask whether the information available at the end of a student's second semester can predict whether the student will <i>drop out</i>, "
        "stay <i>enrolled</i> or <i>graduate</i>, using the public UCI dropout dataset (4,424 students, 36 predictors). We build a leakage-free preprocessing "
        "pipeline, compare Naive Bayes, decision trees, Random Forest, AdaBoost, XGBoost, regularized logistic regression and a PyTorch multilayer perceptron (MLP) "
        "under one nested cross-validation protocol, and score a held-out test set once. Tuned ensembles and the MLP reach a nested-CV macro F1 of about 0.72 "
        "(XGBoost 0.725, MLP 0.716); XGBoost's gain of 0.047 over the best simple baseline (0.678) is significant, but the tuned models are statistically close to one another, which suggests "
        "that the ceiling is set by the information in the data rather than by the model. PCA and clustering show that unlabeled students separate mainly by academic progress; "
        "SHAP and permutation importance show that every model reads first- and second-semester course results; and a subgroup audit finds unequal error rates across age and "
        "debt status that dropping personal attributes does not remove. We close with a deployment and monitoring note and a responsible-use statement.", body),

    Paragraph("1. Introduction", h1),
    Paragraph(
        "Student dropout is costly for students and institutions, and support such as tutoring, financial advice or counselling is most useful when it reaches the right students early. "
        "A model that flags students at risk after the first year can help advisers prioritise limited capacity, provided it is accurate, well calibrated for the people it flags, "
        "and used with care. This project takes one real-world dataset through the complete machine-learning lifecycle, in five parts that build on each other: "
        "data preparation (Part 1), probabilistic and tree baselines (Part 2), ensembles, regularization and tuning (Part 3), a neural network with unsupervised analysis, interpretability and fairness (Part 4), "
        "and this integrated report (Part 5).", body),
    Paragraph("We address three questions:", body),
    *bullets([
        "<b>RQ1.</b> How well can the eventual outcome be predicted from data available by the end of semester 2, and how much do stronger model families add over simple baselines?",
        "<b>RQ2.</b> Does a regularized neural network improve on the best tree ensemble, under the same evaluation protocol?",
        "<b>RQ3.</b> What structure does the unlabeled data have, which features do the models rely on, and are their errors distributed fairly across student groups?",
    ]),
    Paragraph("Section 2 describes the data and pipeline, Section 3 the methods and evaluation protocol, Section 4 the results, Section 5 discusses them together with deployment and "
              "responsible-use considerations, and Section 6 concludes.", body),

    Paragraph("2. Dataset and preprocessing", h1),
    Paragraph(
        "<b>Data.</b> We use the supplied <i>data.csv</i>, which matches the UCI <i>Predict Students' Dropout and Academic Success</i> dataset [1, 2] (CC BY 4.0, DOI 10.24432/C5MC89) from a Portuguese higher-education institution: "
        "4,424 students, 36 predictors and the target <i>Target</i> with classes Graduate (2,209), Dropout (1,421) and Enrolled (794). The predictors combine demographics (age, gender, marital status, nationality), "
        "application and family background (application mode, parents' qualification and occupation), financial indicators (scholarship, debtor, tuition fees up to date), the local economic context, "
        "and per-semester curricular results (units enrolled, evaluated, approved and their mean grade) for the first and second semesters. The file has no missing cells and no exact duplicates. "
        "Because second-semester results are included, the task is an <b>end-of-first-year early-warning</b> problem, not an enrollment-time forecast.", body),
    Paragraph(
        "<b>Success metric.</b> Macro F1 (the unweighted mean of the three per-class F1 scores) is the primary metric, so the small <i>Enrolled</i> class counts as much as the large <i>Graduate</i> class. "
        "We also report accuracy, balanced accuracy, one-vs-rest ROC-AUC and per-class recall.", body),
    Paragraph(
        "<b>Split and pipeline.</b> A stratified 80/20 split (random state 42) gives 3,539 training and 885 test students; the test set is touched only for the final evaluation. "
        "All preprocessing sits inside a scikit-learn <i>Pipeline/ColumnTransformer</i> and is fitted on training data only (inside each fold during cross-validation): two constructed features "
        "(approval rate = approved ÷ enrolled units, per semester); median imputation, Tukey-fence (IQR) clipping and robust scaling for the 21 continuous columns; most-frequent imputation and one-hot encoding "
        "for the ten integer-coded categorical fields (course, application mode, parents' occupation and so on); and pass-through of the seven binary flags. The result has 239 columns. "
        "Class imbalance is handled by class or sample weights computed inside each training fold, never by resampling, so no synthetic data can leak into validation folds.", body),
    Table([[picture(F_CLASSES, 7.4), picture(F_UNITS, 8.3)]], colWidths=[7.8 * cm, 8.7 * cm]),
    Paragraph("Figure 1. Training-set class counts (left) and second-semester approved units by eventual outcome (right). The second-semester academic record separates the classes strongly, "
              "and <i>Enrolled</i> students sit between dropouts and graduates.", caption),

    Paragraph("3. Methods", h1),
    Paragraph("3.1 Evaluation protocol", h2),
    Paragraph(
        "Every candidate is evaluated on the same 10 outer folds (5-fold stratified cross-validation repeated twice) of the training partition. Models that are tuned are scored with <b>nested cross-validation</b>: "
        "inside each outer training fold a search selects hyperparameters on that fold alone (3 inner folds, macro F1), and the outer test fold is scored with the winner, so tuning cannot inflate the score. "
        "Because overlapping folds make the raw fold standard deviation too optimistic, differences are tested with a paired <i>t</i>-test on identical folds with the Nadeau–Bengio variance correction [3]. "
        "The held-out test set is scored once, after all choices are fixed, and 95% bootstrap intervals (2,000 resamples of the 885 test students) quantify the test noise.", body),
    Paragraph("3.2 Models", h2),
    *bullets([
        "<b>Part 2 baselines</b> (scikit-learn [18]). Gaussian and Bernoulli Naive Bayes (the latter on quantile-binned numerics plus one-hot indicators) and an unpruned and a tuned decision tree. "
        "A split of the tree was worked by hand from class counts (entropy and Gini) and checked against scikit-learn.",
        "<b>Part 3 ensembles and regularized linear model.</b> Random Forest [4], AdaBoost [5] and XGBoost [6], tuned by randomized search [7] (15 draws inside each nested fold, 40 for the final fit); "
        "multinomial logistic regression with Ridge (L2), Elastic-Net and Lasso (L1) penalties [8-10] tuned by grid search over strength and mixing ratio.",
        "<b>Part 4 neural network.</b> A PyTorch [11] MLP on the 239 prepared columns: <i>Linear-ReLU-Dropout</i> blocks, a three-way softmax, class-weighted cross-entropy and the AdamW optimizer [12]. "
        "Three regularizers are used and ablated: <b>dropout</b> [13], <b>weight decay</b>, and <b>early stopping</b> (a stratified 15% slice of the training fold is held out inside <i>fit</i>; training stops after 15 epochs without improvement of validation loss "
        "and the best weights are restored). Width/depth, dropout rate, weight decay, learning rate and batch size are tuned by randomized search (12 draws per nested fold, 30 for the final fit).",
    ]),
    Paragraph("3.3 Unsupervised analysis, interpretability and fairness", h2),
    Paragraph(
        "PCA and k-means / Ward hierarchical clustering are fitted on training students only, without labels; k is chosen by the silhouette score [14] over k = 2…8, "
        "stability is checked by refitting on 80% subsamples, and agreement with the outcome is measured by the adjusted Rand index (ARI) [15] and normalised mutual information. "
        "For interpretability we use <b>SHAP</b> values [16] for the XGBoost model (summed over one-hot columns back to the original feature) and <b>permutation importance</b> "
        "(drop in test macro F1 when one raw column is shuffled) for both final models. The fairness audit compares, across groups defined by gender, age band, nationality, marital status, scholarship, "
        "debt, displacement and special needs, the actual and flagged dropout rate, dropout recall (equal-opportunity view [17], with Wilson intervals) and false-positive rate. "
        "Finally, XGBoost is refit without the five personal attributes to test whether \"fairness through unawareness\" helps.", body),

    Paragraph("4. Results", h1),
    Paragraph("4.1 Baselines and the value of ensembles (Parts 2 and 3)", h2),
    Paragraph(
        "The hand-worked split in Part 2 already shows where the signal is: only 8% of students with at most 3 approved second-semester units graduate (96 of 1,175), against 71% of the rest (1,671 of 2,364). "
        "A tuned decision tree and a Bernoulli Naive Bayes model tie at macro F1 ≈ 0.67 (corrected paired p = 0.69); Gaussian Naive Bayes on the full one-hot matrix fails (macro F1 0.217, below the "
        "0.222 majority-class reference) because 34% of its within-class variances are below 10<super>−3</super>, which makes any rare category an overwhelming piece of evidence.", body),
    Paragraph(
        "Ensembles and regularization improve clearly on these baselines (Table 1, Figure 2). Tuned XGBoost beats the tuned tree by +0.047 macro F1 (p = 0.003) and +0.049 ROC-AUC (p &lt; 0.001). "
        "Among the Part 3 models the macro-F1 differences are not significant (XGBoost vs Random Forest p = 0.22, vs logistic regression p = 0.40); XGBoost's clear advantage is ranking quality, "
        "with ROC-AUC significantly above the other three (p between 0.004 and 0.025). A Lasso-regularized <i>linear</i> model matches the ensembles with only about 95 of the 239 columns, "
        "which is the first sign that the ceiling is a property of the data. Tuning added +0.009 to +0.024 macro F1 over defaults (none individually significant) but changed the error profile: "
        "default Random Forest recalled only 35% of <i>Enrolled</i> students against 61% after tuning.", body),
    fig(F_BOX3, 12.5, "Figure 2. Macro F1 across the 10 outer folds for the Part 2 baselines (blue), untuned ensembles (sand) and tuned models (green) (Part 3)."),
    grid([
        ["Model (nested CV, 10 outer folds)", "Macro F1", "Accuracy", "Balanced acc.", "ROC-AUC", "Recall Enrolled"],
        ["Part 2: Bernoulli Naive Bayes", "0.671 ± 0.012", "0.713", "0.679", "0.858", "0.583"],
        ["Part 2: decision tree (tuned)", "0.678 ± 0.018", "0.724", "0.682", "0.847", "0.561"],
        ["Regularized logistic regression (Lasso)", "0.720 ± 0.015", "0.760", "0.727", "0.890", "0.621"],
        ["Random Forest (tuned)", "0.721 ± 0.012", "0.763", "0.726", "0.890", "0.610"],
        ["AdaBoost (tuned)", "0.715 ± 0.018", "0.752", "0.726", "0.884", "0.658"],
        ["<b>XGBoost (tuned)</b>", "<b>0.725 ± 0.012</b>", "0.766", "0.731", "<b>0.896</b>", "0.615"],
        ["MLP (tuned, PyTorch)", "0.716 ± 0.013", "0.756", "0.723", "0.888", "0.618"],
    ], [5.0, 2.9, 2.0, 2.3, 2.1, 2.3], highlight=(6,),
        caption_text="Table 1. Nested cross-validation results on the training partition (mean ± standard deviation over 10 outer folds). All rows use identical folds."),

    Paragraph("4.2 Neural network (Part 4)", h2),
    Paragraph(
        "An unregularized MLP overfits within a few epochs: validation loss is lowest at epoch 3 and then climbs while training loss goes to zero (Figure 3), and its cross-validated macro F1 is only 0.674 (Table 2). "
        "Adding dropout and weight decay helps a little (0.689, p = 0.13) but a network trained for a fixed number of epochs still overfits. <b>Early stopping</b> is the most useful regularizer here: "
        "macro F1 rises to 0.713, ROC-AUC by +0.028 (p = 0.003) and <i>Enrolled</i> recall from 0.44 to 0.64 (p &lt; 0.001). Tuning the architecture adds little (+0.003, p = 0.54). "
        "This ablation is not fully controlled (the early-stopping row also raises the epoch cap from 100 to 200, and we did not test early stopping alone), so it should be read as \"early stopping matters most in this setting\", not as a clean decomposition.", body),
    fig(F_CURVES, 16.5, "Figure 3. Training and validation loss of a wide MLP (256-128 units) without regularization, with dropout and weight decay, and with early stopping added."),
    grid([
        ["MLP variant (default hyperparameters unless tuned)", "Macro F1", "ROC-AUC", "Recall Enrolled"],
        ["No regularization", "0.674 ± 0.018", "0.852", "0.428"],
        ["Dropout + weight decay", "0.689 ± 0.020", "0.861", "0.442"],
        ["Dropout + weight decay + early stopping", "0.713 ± 0.011", "0.889", "0.637"],
        ["Tuned (nested search over architecture and rates)", "0.716 ± 0.013", "0.888", "0.618"],
        ["XGBoost, tuned (Part 3 best)", "0.725 ± 0.012", "0.896", "0.615"],
    ], [8.2, 2.6, 2.3, 2.9], highlight=(5,),
        caption_text="Table 2. MLP regularization ablation and comparison with the best Part 3 model on identical folds (nested CV for the tuned rows)."),
    Paragraph(
        "<b>Against the best Part 3 model.</b> The tuned MLP is statistically indistinguishable from XGBoost on macro F1 (−0.010, corrected p = 0.25) but ranks students slightly worse "
        "(ROC-AUC 0.888 vs 0.896, p = 0.015). On the held-out test set the two coincide: macro F1 0.696 vs 0.694 (paired bootstrap difference +0.002, 95% interval [−0.022, +0.027]). "
        "A neural network's result also depends on its random initialisation: five seeds of the chosen configuration give test macro F1 0.702 ± 0.006 (range 0.695–0.710), the same order as the gap being measured. "
        "The selected learning rate (3·10<super>−4</super>) and dropout (0.56) sit at the edge of the search ranges, so a wider search might gain a little; we did not extend it.", body),
    fig(F_BOX4, 12.5, "Figure 4. Macro F1 across the 10 outer folds: MLP regularization ablation, tuned MLP and tuned XGBoost."),

    Paragraph("4.3 Held-out test performance", h2),
    grid([
        ["Model (test set, 885 students)", "Accuracy", "Macro F1 [95% CI]", "ROC-AUC", "Recall Enrolled"],
        ["Part 2: Bernoulli Naive Bayes", "0.719", "0.678 [0.646, 0.709]", "0.860", "0.610"],
        ["Part 2: decision tree (tuned)", "0.707", "0.674 [0.642, 0.704]", "0.848", "0.648"],
        ["Regularized logistic regression", "0.740", "0.701 [0.668, 0.731]", "0.886", "0.635"],
        ["Random Forest (tuned)", "0.765", "<b>0.721 [0.689, 0.751]</b>", "0.889", "0.604"],
        ["AdaBoost (tuned)", "0.722", "0.685 [0.653, 0.714]", "0.866", "0.623"],
        ["XGBoost (tuned)", "0.731", "0.694 [0.661, 0.724]", "<b>0.892</b>", "0.635"],
        ["MLP (tuned, PyTorch)", "0.737", "0.696 [0.663, 0.728]", "0.885", "0.623"],
    ], [5.7, 1.9, 3.6, 1.9, 2.6], highlight=(4,),
        caption_text="Table 3. Held-out test results (each model scored once). Bootstrap intervals are about ±0.03 wide and overlap for all Part 3 and Part 4 models."),
    Paragraph(
        "The test ranking differs from the cross-validation ranking: Random Forest leads on test (0.721) while XGBoost leads in nested CV. With only 159 <i>Enrolled</i> students in the test set and intervals of about ±0.03, "
        "we treat this as noise and do not re-select on test; the pooled nested-CV estimate uses four times as many students. Among the Part 3 models, only Random Forest's gain over the Part 2 tree has a paired interval excluding zero (+0.047 [+0.019, +0.074]). "
        "<i>Enrolled</i> remains the hardest class for every model: the XGBoost test recall of 0.635 comes with precision of only 0.42.", body),

    Paragraph("4.4 Unsupervised structure", h2),
    Paragraph(
        "<b>PCA and clustering on all 239 columns</b> mostly find an artefact. PC1 explains 37% of the variance, and silhouette selects k = 2 (0.588) with a 237-student cluster in which <i>every</i> student has transferred credits "
        "(against 8% in the large cluster); the columns that differ most are the credited-unit counts, which are zero for most students and are not clipped by the IQR rule because their interquartile range is zero. "
        "This split is unrelated to the outcome (ARI −0.008). We therefore repeated the analysis on the 24 academic and student-profile columns (no one-hot categories, no credited or unevaluated-unit counts); "
        "this change was made after seeing the first result, so it is an exploratory refinement rather than a pre-registered analysis.", body),
    Paragraph(
        "<b>On the academic/profile columns</b> 8 components keep 80% of the variance and silhouette again chooses k = 2 (0.382; k = 3 to 8 are all near 0.21). The solution is very stable (ARI 0.994 ± 0.005 over 20 subsamples) and "
        "k-means and Ward agree (ARI 0.91). Cluster 0 (764 students, 22%) is <i>academically inactive</i>: on average 0.18 approved second-semester units, an approval rate of 0.04, older (26 vs 22 years), "
        "more often debtors (19% vs 9%) and less often up to date with tuition (71% vs 93%); cluster 1 (2,775 students) passes about 5.6 units per semester with a mean grade of 12.7. "
        "In the training set <b>81% of cluster 0 drop out</b> (82% of the 184 test students assigned to it) against 19% in cluster 1, so, without using a single label, the clustering recovers the most important fact about the problem. As a classifier this cluster captures about 55% of all dropouts at 81% precision; agreement with the three outcomes is modest (ARI 0.20, NMI 0.20) because the in-between <i>Enrolled</i> students are not separated by any k we tried (k = 4 raises the ARI to 0.31, but the silhouette stays at 0.21).", body),
    fig(F_PCA, 16.5, "Figure 5. PCA of the 24 academic/profile columns: cumulative variance, the first two components coloured by outcome (labels not used in fitting) and the largest PC1 loadings."),
    fig(F_CLUSTERS, 14.5, "Figure 6. k-means clusters on PC1-PC2 (k = 2) and a truncated Ward dendrogram of 400 sampled students."),

    Paragraph("4.5 Interpretability", h2),
    Paragraph(
        "SHAP on the XGBoost model (test students) and permutation importance on both final models tell the same story (Figures 7 and 8). The <b>second-semester approval rate</b>, a feature constructed in Part 1, has the largest mean |SHAP| for all three classes "
        "(about 0.46 log-odds for <i>Dropout</i>), followed by tuition fees being up to date (about 0.25 for <i>Dropout</i>), second-semester approved units, the first-semester approval rate and, further down, age and course. "
        "Shuffling second-semester approved units costs 0.17 (XGBoost) and 0.19 (MLP) macro F1, first-semester approved units 0.05 and 0.11, tuition status 0.04 and 0.02; every other raw feature costs about 0.02 or less. "
        "The two models agree on the top three features and share 6 of their top 10, but the rank correlation over all 37 features is weak (Spearman 0.21, p = 0.21) because most features carry near-zero, noisy importance. "
        "In plain terms, the models read how many courses a student passed in the first year. This explains the accuracy ceiling (students who have already stopped passing courses are easy, those in between are not) and also means that importance is "
        "<i>predictive, not causal</i>: a low approval rate is a symptom of disengagement, not a cause that an intervention on the number itself could fix.", body),
    fig(F_SHAP, 16.5, "Figure 7. Mean |SHAP value| of the top 10 raw features per class for the tuned XGBoost model (test students)."),
    fig(F_PERM, 16.0, "Figure 8. Permutation importance (drop in test macro F1) for XGBoost and the MLP, and the agreement between the two models."),

    Paragraph("4.6 Fairness audit", h2),
    Paragraph(
        "Dropout base rates differ strongly across groups in the test set: 55% for students over 25 versus 22% for those aged 20 or younger, 46% for men versus 24% for women, 55% for debtors versus 29%, and 9% for scholarship holders versus 39%. "
        "The models flag groups at rates that track these base rates (Figure 9, right), so the more informative comparison is the error rate. For XGBoost the dropout recall is 0.85 for students over 25 but only 0.55 for those aged 20 or younger (gap 0.30), "
        "and 0.87 for debtors versus 0.65 for non-debtors; conversely the false-positive rate is 0.125 versus 0.055 across the same age bands and 0.22 versus 0.06 for debtors. "
        "Young students who will drop out are therefore missed more often, while older and indebted students receive more unnecessary alarms. The gender gap in recall is small (0.72 for women, 0.68 for men), though men are flagged more often (36% vs 22%). "
        "The MLP shows the same pattern (recall gap 0.24 across age bands, 0.20 across debt status). Groups with fewer than 30 test students (international students, special-needs students) cannot be assessed, and "
        "the scholarship-holder recall rests on only about 19 dropouts (interval 0.36–0.77).", body),
    fig(F_FAIR, 16.5, "Figure 9. Dropout recall with 95% Wilson intervals by group (left) and flagged versus actual dropout rate per group (right), for XGBoost and the MLP."),
    Paragraph(
        "<b>Removing personal attributes does not remove the disparity.</b> XGBoost refit without gender, age, marital status, nationality and the international flag has the same test performance (macro F1 0.701 vs 0.694, paired difference +0.007 [−0.006, +0.021]; ROC-AUC 0.890 vs 0.892), "
        "but the age-band recall gap only falls from 0.30 to 0.22 and the marital-status gap is unchanged (0.14 vs 0.13), because the removed information is recoverable from what remains: "
        "age above 25 can be predicted from the remaining columns with ROC-AUC 0.96 (plausibly through application mode, previous qualification or semester workload; we did not trace which columns carry it), gender with 0.78 and international status with 0.79. "
        "Fairness through unawareness is therefore not a remedy here.", body),

    Paragraph("5. Discussion", h1),
    Paragraph("5.1 What the evidence supports", h2),
    Paragraph(
        "<b>RQ1.</b> Outcomes can be predicted moderately well from end-of-year-one data: about 76% accuracy, macro F1 0.72 and ROC-AUC 0.89–0.90 in nested CV, against 0.68 macro F1 for the best simple baseline. The improvement over the Part 2 baselines is real "
        "(p = 0.003 for XGBoost), but four very different families (boosting, bagging, a Lasso-penalised linear model and a neural network) end within 0.01 of one another, and the test-set ordering of the top models disagrees with the cross-validation ordering. "
        "The most economical reading is that the remaining error comes from information that is not in the data (for example, why an apparently average student stops). "
        "<b>RQ2.</b> The regularized MLP is competitive with, but not better than, tuned XGBoost; XGBoost keeps a small advantage in ranking quality and needs less care (early stopping and seed choice matter for the MLP). "
        "We would deploy XGBoost, or a Lasso logistic model if a simple, auditable score were preferred, since it matches the ensembles using fewer than half of the columns. "
        "<b>RQ3.</b> Students separate mainly by academic activity, the models use that same information, and their errors are uneven across age and debt status.", body),
    Paragraph("5.2 Deployment and monitoring note", h2),
    *bullets([
        "<b>Serving.</b> Ship the whole fitted scikit-learn <i>Pipeline</i> (preprocessing plus model) as one versioned artifact so that training and serving share exactly the same transformations. Scoring is a <b>batch job</b> run once, after second-semester results are final, "
        "that writes each student's class probabilities and a risk flag to the advising system; no real-time service is needed. The flag threshold should be set from the cross-validated probabilities to reach an agreed recall for <i>Dropout</i> within the advisers' capacity.",
        "<b>Human in the loop.</b> The output is a prompt for a supportive conversation, shown with the top contributing factors (SHAP), never an automatic decision.",
        "<b>Monitoring.</b> (i) <i>Data drift:</i> track the distribution of the key inputs (approved units, approval rates, tuition status, course mix) with the population stability index and alert on shifts. "
        "(ii) <i>Performance:</i> outcomes arrive with a delay of one to several years, so compare predictions with realised outcomes as they accrue and track calibration and macro F1 on rolling cohorts; use the share of students flagged as a leading indicator. "
        "(iii) <i>Fairness:</i> report dropout recall and false-positive rate by age band, debt status, gender and scholarship each cohort, with intervals, and review any gap that widens beyond the values in Section 4.6. "
        "(iv) <i>Operations:</i> log inputs and scores with the model version, retrain on a yearly schedule with the same nested-CV protocol, and keep the previous model available for rollback.",
    ]),
    Paragraph("5.3 Responsible use and limitations", h2),
    *bullets([
        "<b>Intended use.</b> Offering support to students likely to struggle. The model should not be used for admission, scholarship withdrawal, discipline or any decision that disadvantages a student, and a flag must never be disclosed as a prediction that a student \"will fail\".",
        "<b>Timing.</b> The model needs second-semester results; it cannot support enrollment-time decisions, and by that time some students have already stopped attending.",
        "<b>Generalisation.</b> The data come from one Portuguese institution; performance, base rates and fairness gaps may differ elsewhere or in later cohorts, and the model has not been validated outside this dataset.",
        "<b>Statistical limits.</b> The test set has 885 students (159 <i>Enrolled</i>), so single-split differences below about 0.03 macro F1 are uninformative. We ran many comparisons without adjusting for multiple testing; borderline p-values (0.01–0.1) should be read with caution. "
        "The clustering refinement and several ablations were chosen after looking at results, as noted where they appear.",
        "<b>Fairness limits.</b> Equal error rates across groups cannot generally be achieved together with calibration when base rates differ; choices about thresholds are policy choices that should involve advisers and students. "
        "Small groups (international and special-needs students) cannot be audited with this data, and data about gender, age, marital status and nationality are personal data that require a lawful basis and minimisation in any real deployment.",
        "<b>Causality.</b> All associations are observational; interventions should be evaluated by a controlled trial before conclusions are drawn about what helps.",
    ]),

    Paragraph("6. Conclusion", h1),
    Paragraph(
        "A leakage-free pipeline, nested cross-validation and a single test evaluation show that end-of-year-one data support a useful but imperfect early-warning model for student dropout: about 0.72 macro F1, well above the 0.68 of the best simple baseline. "
        "Gradient boosting, a Lasso-penalised linear model and a carefully regularized neural network are statistically close, with early stopping the most important regularizer for the network. "
        "The models rely on the first-year academic record, the unlabeled students separate mainly into academically active and inactive groups, and the errors are uneven across age and debt status, which dropping personal attributes does not fix. "
        "Used as a supportive prompt, with monitoring of drift and subgroup error rates, such a model can help advisers prioritise; used as an automatic judge it would be neither accurate nor fair enough.", body),

    Paragraph("Acknowledgements and AI assistance", h1),
    Paragraph(
        "The code, notebooks and this report were developed with the assistance of Claude (Anthropic) through Claude Code. The dataset is the UCI <i>Predict Students' Dropout and Academic Success</i> dataset; "
        "open-source libraries used are scikit-learn, XGBoost, PyTorch, SHAP, pandas, NumPy, SciPy, matplotlib and ReportLab. All code and results are in the repository linked above.", body),

    Paragraph("References", h1),
    *[Paragraph(t, ref) for t in [
        "[1] Realinho, V., Machado, J., Baptista, L. and Martins, M. V. (2022). Predicting student dropout and academic success. <i>Data</i>, 7(11), 146.",
        "[2] Realinho, V. et al. (2021). Predict Students' Dropout and Academic Success. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89.",
        "[3] Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error. <i>Machine Learning</i>, 52, 239–281.",
        "[4] Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45, 5–32.",
        "[5] Freund, Y. and Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. <i>J. Computer and System Sciences</i>, 55, 119–139.",
        "[6] Chen, T. and Guestrin, C. (2016). XGBoost: a scalable tree boosting system. <i>Proc. KDD</i>, 785–794.",
        "[7] Bergstra, J. and Bengio, Y. (2012). Random search for hyper-parameter optimization. <i>J. Machine Learning Research</i>, 13, 281–305.",
        "[8] Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. <i>Technometrics</i>, 12, 55–67.",
        "[9] Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. <i>J. Royal Statistical Society B</i>, 58, 267–288.",
        "[10] Zou, H. and Hastie, T. (2005). Regularization and variable selection via the elastic net. <i>J. Royal Statistical Society B</i>, 67, 301–320.",
        "[11] Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep learning library. <i>NeurIPS</i> 32.",
        "[12] Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization. <i>ICLR</i>.",
        "[13] Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I. and Salakhutdinov, R. (2014). Dropout: a simple way to prevent neural networks from overfitting. <i>J. Machine Learning Research</i>, 15, 1929–1958.",
        "[14] Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. <i>J. Computational and Applied Mathematics</i>, 20, 53–65.",
        "[15] Hubert, L. and Arabie, P. (1985). Comparing partitions. <i>Journal of Classification</i>, 2, 193–218.",
        "[16] Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting model predictions. <i>NeurIPS</i> 30.",
        "[17] Hardt, M., Price, E. and Srebro, N. (2016). Equality of opportunity in supervised learning. <i>NeurIPS</i> 29.",
        "[18] Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. <i>J. Machine Learning Research</i>, 12, 2825–2830.",
    ]],
]

doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", doc.filename)
