"""Build the Part 5 group presentation (PowerPoint) with slide transitions and entrance animations.

Figures are read from the executed Part 4 notebook, so nothing is re-run. Requires python-pptx.
"""

import base64
import io
import json
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB4 = ROOT / "assignment 4" / "Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb"
OUT = HERE / "Final Presentation - Predicting Student Dropout.pptx"

INK, PAPER, TINT = "12263A", "FFFFFF", "EDF1F5"
RUST, GOLD, GREEN, SLATE = "C8602B", "D9A441", "3F8A6E", "56677A"
HEAD, BODY = "Cambria", "Calibri"
NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
nb4 = json.loads(NB4.read_text(encoding="utf8"))


def nb_image(cell, k):
    return base64.b64decode(nb4["cells"][cell]["outputs"][k]["data"]["image/png"])


# --------------------------------------------------------------------------- building blocks
def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(INK if dark else PAPER)
    s._anims = []
    return s


def run(p, text, size, color, bold=False, italic=False, font=BODY):
    r = p.add_run()
    r.text = text
    r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, font
    r.font.color.rgb = rgb(color)
    return r


def textbox(s, x, y, w, h, text, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run(p, line, size, color, bold, font=font)
    if name:
        tb.name = name
    return tb


def title(s, text, dark=False):
    textbox(s, 0.6, 0.42, 10.9, 0.9, text, size=32, color=PAPER if dark else INK, bold=True, font=HEAD, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    for i, c in enumerate((RUST, GOLD, GREEN)):  # motif: the three outcome classes
        d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(11.95 + i * 0.4), Inches(0.72), Inches(0.26), Inches(0.26))
        d.fill.solid()
        d.fill.fore_color.rgb = rgb(c)
        d.line.fill.background()
        d.name = f"Dot {i + 1}"


def card(s, x, y, w, h, head, body, accent=RUST, fill=TINT, head_size=18, body_size=15, name=None, dark=False):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.07
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb("1D3A55" if dark else fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.2)
    tf.margin_top, tf.margin_bottom = Inches(0.15), Inches(0.1)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run(p, head, head_size, GOLD if dark else accent, bold=True, font=HEAD)
    for line in (body.split("\n") if body else []):
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        p2.space_before = Pt(5)
        run(p2, line, body_size, PAPER if dark else INK)
    sh.name = name or f"Card - {head[:24]}"
    return sh


def stat(s, x, y, w, h, number, label, color=RUST, num_size=40, dark=False, name=None):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb("1D3A55" if dark else TINT)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run(p, number, num_size, color, bold=True, font=HEAD)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    run(p2, label, 14, PAPER if dark else INK)
    sh.name = name or f"Stat - {number}"
    return sh


def picture(s, data, x, y, w, name):
    iw, ih = Image.open(io.BytesIO(data)).size
    pic = s.shapes.add_picture(io.BytesIO(data), Inches(x), Inches(y), width=Inches(w), height=Inches(w * ih / iw))
    pic.name = name
    return pic, w * ih / iw


def caption(s, x, y, w, text):
    return textbox(s, x, y, w, 0.3, text, size=11, color=SLATE, name="Caption")


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


def anim(s, shape, effect="fade", mode="click"):
    s._anims.append((shape.shape_id, effect, mode))


# --------------------------------------------------------------------------- transitions & animations
TRANSITIONS = {
    "fade": "<p:fade/>", "push_up": '<p:push dir="u"/>', "push_left": '<p:push dir="l"/>',
    "wipe": '<p:wipe dir="r"/>', "cover": '<p:cover dir="l"/>', "split": '<p:split orient="vert" dir="out"/>',
    "zoom": '<p:zoom dir="in"/>',
}


def set_transition(slide, kind):
    el = etree.fromstring(f'<p:transition xmlns:p="{NS}" spd="med">{TRANSITIONS[kind]}</p:transition>')
    slide._element.append(el)


def _effect_xml(ids, spid, effect):
    """Returns (presetID, presetSubtype, behaviours xml, duration ms)."""
    tgt = f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>'
    vis = (f'<p:set><p:cBhvr><p:cTn id="{next(ids)}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>{tgt}'
           f'<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>')

    def filt(f, dur=500):
        return f'<p:animEffect transition="in" filter="{f}"><p:cBhvr><p:cTn id="{next(ids)}" dur="{dur}"/>{tgt}</p:cBhvr></p:animEffect>'

    def anim_attr(attr, frm, to, dur=500):
        return (f'<p:anim calcmode="lin" valueType="num"><p:cBhvr additive="base"><p:cTn id="{next(ids)}" dur="{dur}" fill="hold"/>{tgt}'
                f'<p:attrNameLst><p:attrName>{attr}</p:attrName></p:attrNameLst></p:cBhvr><p:tavLst>'
                f'<p:tav tm="0"><p:val><p:strVal val="{frm}"/></p:val></p:tav>'
                f'<p:tav tm="100000"><p:val><p:strVal val="{to}"/></p:val></p:tav></p:tavLst></p:anim>')

    if effect == "fade":
        return 10, 0, vis + filt("fade"), 500
    if effect == "wipe_left":
        return 22, 8, vis + filt("wipe(left)"), 500
    if effect == "wipe_up":
        return 22, 1, vis + filt("wipe(up)"), 500
    if effect == "fly_up":
        return 2, 4, vis + anim_attr("ppt_x", "#ppt_x", "#ppt_x") + anim_attr("ppt_y", "1+#ppt_h/2", "#ppt_y"), 500
    if effect == "zoom":
        return 53, 16, vis + anim_attr("ppt_w", "0", "#ppt_w") + anim_attr("ppt_h", "0", "#ppt_h") + filt("fade"), 500
    raise ValueError(effect)


def build_timing(slide):
    items = slide._anims
    if not items:
        return
    ids = iter(range(3, 10_000))
    outers, cur = [], None
    for spid, effect, mode in items:
        if mode in ("click", "auto") or cur is None:
            cur = {"auto": mode == "auto", "inners": [], "delays": [], "elapsed": 0}
            outers.append(cur)
            new_inner = True
        else:
            new_inner = mode == "after"
        if new_inner:
            cur["inners"].append([])
            cur["delays"].append(cur["elapsed"])
        node_type = {"click": "clickEffect", "auto": "afterEffect", "after": "afterEffect", "with": "withEffect"}[mode]
        preset, sub, inner, dur = _effect_xml(ids, spid, effect)
        cur["inners"][-1].append((preset, sub, node_type, inner))
        if new_inner:
            cur["elapsed"] += dur
    body = ""
    for o in outers:
        cond = '<p:cond delay="indefinite"/>' + ('<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond>' if o["auto"] else "")
        inner_xml = ""
        for effs, delay in zip(o["inners"], o["delays"]):
            pars = ""
            for preset, sub, nt, inner in effs:
                pars += (f'<p:par><p:cTn id="{next(ids)}" presetID="{preset}" presetClass="entr" presetSubtype="{sub}" fill="hold" nodeType="{nt}">'
                         f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>{inner}</p:childTnLst></p:cTn></p:par>')
            inner_xml += f'<p:par><p:cTn id="{next(ids)}" fill="hold"><p:stCondLst><p:cond delay="{delay}"/></p:stCondLst><p:childTnLst>{pars}</p:childTnLst></p:cTn></p:par>'
        body += f'<p:par><p:cTn id="{next(ids)}" fill="hold"><p:stCondLst>{cond}</p:stCondLst><p:childTnLst>{inner_xml}</p:childTnLst></p:cTn></p:par>'
    xml = (f'<p:timing xmlns:p="{NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
           f'<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>{body}</p:childTnLst></p:cTn>'
           f'<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
           f'<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
           f'</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
    slide._element.append(etree.fromstring(xml))


# --------------------------------------------------------------------------- slides
# 1 ---- title
s = new_slide(dark=True)
for i, (c, x, y, d) in enumerate([(RUST, 9.6, 0.9, 2.6), (GOLD, 11.3, 3.0, 1.6), (GREEN, 9.4, 3.9, 3.0)]):
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    o.fill.solid()
    o.fill.fore_color.rgb = rgb(c)
    o.line.fill.background()
    o.name = f"Outcome circle {i + 1}"
t1 = textbox(s, 0.8, 1.5, 8.2, 2.4, "Predicting Student Dropout and Academic Success", size=42, color=PAPER, bold=True, font=HEAD, anchor=MSO_ANCHOR.BOTTOM, name="Title")
t2 = textbox(s, 0.8, 4.15, 8.0, 1.2, "Pipeline, ensembles, neural network, clustering, interpretability and fairness on 4,424 students", size=20, color="C9D6E3", name="Subtitle")
t3 = textbox(s, 0.8, 5.7, 8.2, 1.1, "Muzamil Abbas (70148677) · Abdul Muneeb Maangat (70148787)\nCS-13410 Introduction to Machine Learning · Instructor: Salman Ali", size=15, color=GOLD, name="Team")
anim(s, t1, "fade", "auto")
anim(s, t2, "wipe_left", "after")
anim(s, t3, "fade", "after")
notes(s, "[0:00-0:40 | Speaker 1] We asked one question: from what a university knows about a student at the end of semester 2, can we predict whether they will drop out, stay enrolled or graduate? "
         "Over five parts we built a leakage-free pipeline, compared seven model families under one protocol, added a neural network and clustering, and audited the models for interpretability and fairness.")
set_transition(s, "fade")

# 2 ---- the problem
s = new_slide()
title(s, "The question: who needs support, and when?")
c1 = card(s, 0.6, 1.6, 6.6, 1.45, "RQ1  Can outcomes be predicted?", "Using only data available by the end of semester 2. How much does a model beat simple baselines?", RUST)
c2 = card(s, 0.6, 3.2, 6.6, 1.45, "RQ2  Does a neural network help?", "A regularized MLP against the best ensemble, under the same evaluation protocol.", GOLD)
c3 = card(s, 0.6, 4.8, 6.6, 1.55, "RQ3  What structure and what bias?", "Which students cluster together, which features drive predictions, and are errors fair across groups?", GREEN)
cd = CategoryChartData()
cd.categories = ["Graduate", "Dropout", "Enrolled"]
cd.add_series("Students", (2209, 1421, 794))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.7), Inches(2.0), Inches(5.0), Inches(4.2), cd)
ch = gf.chart
gf.name = "Chart - class balance"
ch.has_legend = False
ch.has_title = False
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
pl.data_labels.font.size = Pt(16)
pl.data_labels.font.bold = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
for i, c in enumerate((GREEN, RUST, GOLD)):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(c)
ch.value_axis.visible = False
ch.value_axis.has_major_gridlines = False
ch.value_axis.maximum_scale = 2600
ch.category_axis.tick_labels.font.size = Pt(15)
ch.category_axis.format.line.color.rgb = rgb("9AA7B4")
textbox(s, 7.7, 1.6, 5.0, 0.4, "4,424 students · 36 predictors · imbalanced classes", size=14, color=SLATE, bold=True, name="Chart heading")
caption(s, 7.7, 6.3, 5.0, "UCI Predict Students' Dropout and Academic Success (Realinho et al., 2022)")
anim(s, c1, "wipe_left", "click")
anim(s, c2, "wipe_left", "click")
anim(s, c3, "wipe_left", "click")
anim(s, gf, "wipe_up", "click")
notes(s, "[0:40-1:30 | Speaker 1] Three research questions. The data are a Portuguese higher-education dataset: 4,424 students, 36 predictors, three outcomes. Graduate is about half, Dropout a third, "
         "and Enrolled only 18%, which is why accuracy is a poor yardstick and we use macro F1. Because second-semester data are included, this is an end-of-year-one early-warning tool, not an enrollment-time predictor.")
set_transition(s, "push_up")

# 3 ---- pipeline
s = new_slide()
title(s, "A leakage-free pipeline, rebuilt inside every fold")
steps = [("1  Split", "Stratified 80/20, seed 42. Test set untouched until the end.", RUST),
         ("2  Engineer", "First- and second-semester approval rates.", GOLD),
         ("3  Clean", "Median impute, train-fitted IQR clipping, robust scaling.", GREEN),
         ("4  Encode", "One-hot categoricals: 239 columns in total.", RUST),
         ("5  Model", "The classifier sits inside the same sklearn Pipeline.", GOLD)]
for i, (h, b, c) in enumerate(steps):
    sh = card(s, 0.6 + i * 2.45, 1.7, 2.3, 2.7, h, b, c, head_size=19, body_size=15)
    anim(s, sh, "wipe_left", "click" if i == 0 else "after")
k1 = card(s, 0.6, 4.75, 5.95, 1.95, "Why it matters", "Every transformer is fitted on the training part of each fold only, so cross-validation scores are honest estimates for unseen students.", GREEN, body_size=15)
k2 = card(s, 6.75, 4.75, 5.95, 1.95, "Metric and imbalance", "Macro F1 is primary (each class counts equally), with per-class recall. Imbalance is handled by fold-local class weights, never by resampling.", RUST, body_size=15)
anim(s, k1, "fade", "click")
anim(s, k2, "fade", "after")
notes(s, "[1:30-2:30 | Speaker 1] Part 1. The key discipline is leakage: all preprocessing lives inside a scikit-learn Pipeline, so it is re-fitted on each training fold. "
         "We constructed two approval-rate features, which turned out to be the most important features later. Macro F1 is our primary metric; we never oversample, we weight the loss.")
set_transition(s, "cover")

# 4 ---- models and protocol
s = new_slide()
title(s, "Seven model families, one evaluation protocol")
cols = [("Part 2 · baselines", "Bernoulli / Gaussian Naive Bayes\nDecision tree (Gini and information gain checked by hand)", RUST),
        ("Part 3 · ensembles", "Random Forest · AdaBoost · XGBoost\nRidge / Lasso / Elastic-Net logistic regression", GOLD),
        ("Part 4 · neural network", "PyTorch MLP\nDropout, weight decay (AdamW), early stopping", GREEN)]
for i, (h, b, c) in enumerate(cols):
    cc = card(s, 0.6 + i * 4.15, 1.7, 3.95, 2.4, h, b, c, body_size=15)
    anim(s, cc, "fly_up", "click" if i == 0 else "after")
for i, (n, l, c) in enumerate([("5 × 2", "nested cross-validation, tuning inside each training fold", RUST),
                               ("10", "outer folds shared by every model, so tests are paired", GOLD),
                               ("p", "Nadeau-Bengio corrected paired t-test", GREEN),
                               ("1", "look at the 885-student test set, after all choices are fixed", RUST)]):
    st = stat(s, 0.6 + i * 3.1, 4.5, 2.95, 1.95, n, l, c, num_size=36)
    anim(s, st, "zoom", "click" if i == 0 else "after")
notes(s, "[2:30-3:30 | Speaker 1] Everything is compared under the same nested cross-validation: five folds, two repeats, hyperparameters tuned inside each training fold, so no model gets an optimistic score. "
         "Differences are tested with a corrected paired t-test because overlapping folds make naive tests overconfident. The test set is looked at once.")
set_transition(s, "wipe")

# 5 ---- results chart
s = new_slide()
title(s, "Results: the tuned models all land near 0.72")
names = ["Naive Bayes (Bernoulli)", "Decision tree", "AdaBoost", "MLP (Part 4)", "Lasso logistic", "Random Forest", "XGBoost"]
vals = (0.671, 0.678, 0.715, 0.716, 0.720, 0.721, 0.725)
cd = CategoryChartData()
cd.categories = names
cd.add_series("Nested-CV macro F1", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.55), Inches(7.6), Inches(4.85), cd)
ch = gf.chart
gf.name = "Chart - nested CV macro F1"
ch.has_legend = False
ch.has_title = False
pl = ch.plots[0]
pl.gap_width = 45
pl.has_data_labels = True
pl.data_labels.number_format = "0.000"
pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(14)
pl.data_labels.font.bold = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
for i in range(len(vals)):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(RUST if i < 2 else (GREEN if i == 6 else GOLD if i == 3 else "7F9CB5"))
va = ch.value_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0.60, 0.76, 0.04
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb("D5DCE3")
va.tick_labels.font.size = Pt(12)
ch.category_axis.tick_labels.font.size = Pt(14)
ch.category_axis.format.line.color.rgb = rgb("9AA7B4")
caption(s, 0.6, 6.5, 7.6, "Mean macro F1 over 10 outer folds. Axis starts at 0.60 to show the gaps; ±0.012 to 0.018 spreads overlap among the top five.")
r1 = stat(s, 8.6, 1.6, 4.1, 1.5, "+0.047", "XGBoost over best Part 2 model (p = 0.003)", GREEN, num_size=36)
r2 = card(s, 8.6, 3.3, 4.1, 1.5, "Top models are tied", "XGBoost vs Random Forest p = 0.22; vs Lasso logistic p = 0.40.", GOLD, head_size=17, body_size=14)
r3 = card(s, 8.6, 5.0, 4.1, 1.5, "A ceiling of the data", "A linear model using about 95 of 239 features matches the ensembles.", RUST, head_size=17, body_size=14)
anim(s, gf, "wipe_left", "click")
anim(s, r1, "zoom", "click")
anim(s, r2, "fade", "click")
anim(s, r3, "fade", "click")
notes(s, "[3:30-5:00 | Speaker 1] Parts 2 and 3. Naive Bayes and the decision tree sit near 0.67. XGBoost reaches 0.725, a real +0.047 improvement over the best baseline. "
         "But the top five models are statistically close to each other, and a sparse Lasso linear model matches the ensembles. So the ceiling around 0.72-0.73 is set by the information in the data, not by model class. "
         "XGBoost was chosen from nested CV before looking at test; Random Forest happens to score higher on test (0.721) but intervals are about +-0.03, so we do not re-select on test.")
set_transition(s, "fade")

# 6 ---- MLP regularization
s = new_slide()
title(s, "Neural network: early stopping does the regularizing")
pic, h = picture(s, nb_image(7, 0), 0.6, 1.55, 12.1, "Figure - loss curves")
anim(s, pic, "wipe_left", "click")
y = 1.55 + h + 0.3
for i, (n, l, c) in enumerate([("0.674", "macro F1 with no regularization; validation loss is lowest at epoch 3", RUST),
                               ("0.689", "+ dropout and weight decay (p = 0.13); still overfits", GOLD),
                               ("0.713", "+ early stopping; Enrolled recall 0.44 → 0.64 (p < 0.001)", GREEN)]):
    st = stat(s, 0.6 + i * 4.1, y, 3.9, 1.75, n, l, c, num_size=34)
    anim(s, st, "fly_up", "click")
notes(s, "[5:00-6:15 | Speaker 2] Part 4. A PyTorch MLP on the same 239 columns with dropout, AdamW weight decay and early stopping. Left panel: with no regularization the validation loss is lowest at epoch 3 and then climbs while training loss goes to zero. "
         "Dropout plus weight decay alone still overfit. Early stopping is the step that matters: macro F1 0.713, ROC-AUC +0.028 and Enrolled recall from 0.44 to 0.64. "
         "Caveat: the ablation is not fully controlled, the early-stopping row also raises the epoch cap.")
set_transition(s, "push_left")

# 7 ---- MLP vs XGBoost
s = new_slide()
title(s, "MLP vs the best Part 3 model: a tie")
textbox(s, 0.6, 1.5, 12.1, 0.5, "Tuned MLP  vs  tuned XGBoost (Part 3 best), same 10 folds", size=20, color=SLATE, bold=True, name="Subheading")
rows = [("Nested-CV macro F1", "0.716 ± 0.013", "0.725 ± 0.012", "difference −0.010, corrected p = 0.25"),
        ("Nested-CV ROC-AUC", "0.888", "0.896", "XGBoost ranks students slightly better, p = 0.015"),
        ("Test macro F1 (885 students)", "0.696", "0.694", "paired bootstrap difference +0.002 [−0.022, +0.027]"),
        ("MLP across 5 seeds (test)", "0.702 ± 0.006", "", "seed noise is as large as the model gap")]
for i, (lab, a, b, note) in enumerate(rows):
    yy = 2.15 + i * 1.08
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(yy), Inches(12.1), Inches(0.95))
    box.adjustments[0] = 0.12
    box.fill.solid()
    box.fill.fore_color.rgb = rgb(TINT)
    box.line.fill.background()
    box.shadow.inherit = False
    box.name = f"Row - {lab}"
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.25)
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run(p, lab + "   ", 16, SLATE, bold=True)
    run(p, a, 22, "9A6B14", bold=True, font=HEAD)
    if b:
        run(p, "   vs   ", 16, SLATE)
        run(p, b, 22, GREEN, bold=True, font=HEAD)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.LEFT
    run(p2, note, 15, INK)
    anim(s, box, "wipe_left", "click")
v = card(s, 0.6, 6.55, 12.1, 0.75, "", "", fill=INK)
v.text_frame.margin_top = Inches(0.12)
p = v.text_frame.paragraphs[0]
run(p, "Verdict: ", 17, GOLD, bold=True, font=HEAD)
run(p, "a regularized MLP is a competitive alternative, not an improvement. Keep XGBoost.", 16, PAPER)
v.name = "Verdict"
anim(s, v, "fade", "click")
notes(s, "[6:15-7:30 | Speaker 2] The comparison uses the same 10 folds as Part 3. In nested CV the MLP is 0.010 lower in macro F1, not significant; XGBoost ranks students slightly better, which is significant. "
         "On the test set the two are indistinguishable, and five random seeds of the MLP vary by +-0.006. So the answer to RQ2 is: comparable, not better. We keep XGBoost because it is as accurate and gives exact tree-SHAP explanations.")
set_transition(s, "fade")

# 8 ---- clustering
s = new_slide()
title(s, "Unsupervised: clustering finds who stopped passing")
pic, h = picture(s, nb_image(23, 3), 1.2, 1.5, 10.8, "Figure - k-means clusters and dendrogram")
anim(s, pic, "wipe_left", "click")
y = 1.5 + h + 0.3
items = [("22%", "of students form one academically inactive cluster (764)", RUST),
         ("81%", "of that cluster drop out, vs 19% in the other", RUST),
         ("55%", "of all dropouts captured, at 81% precision", GREEN),
         ("ARI 0.20", "agreement with the 3 outcomes: Enrolled is not separable", GOLD)]
for i, (n, l, c) in enumerate(items):
    st = stat(s, 0.6 + i * 3.1, y, 2.95, 1.7, n, l, c, num_size=30)
    anim(s, st, "zoom", "click" if i == 0 else "after")
notes(s, "[7:30-8:30 | Speaker 2] Labels were not used to fit anything. On all 239 columns PCA and k-means mostly find an artefact, students with transferred credits, unrelated to the outcome. "
         "On the 24 academic and profile columns the structure is real and stable: one cluster of 764 students, 22%, who pass almost nothing, and 81% of them drop out. Clustering misses the Enrolled students, which mirrors the supervised results. "
         "Choosing the 24-column input after seeing the first run makes this part exploratory.")
set_transition(s, "split")

# 9 ---- SHAP
s = new_slide()
title(s, "What the models read: first-year course approvals")
pic, h = picture(s, nb_image(25, 1), 0.6, 1.5, 12.1, "Figure - SHAP importance by class")
anim(s, pic, "wipe_left", "click")
y = 1.5 + h + 0.3
for i, (hd, b, c) in enumerate([("Approval rate leads", "The Part 1 feature “2nd-semester approval rate” is #1 for all three classes.", RUST),
                                ("Then tuition and units", "Tuition fees up to date, approved units, 1st-semester rate.", GOLD),
                                ("Predictive, not causal", "A low approval rate is a symptom of disengagement, not a lever.", GREEN)]):
    cc = card(s, 0.6 + i * 4.1, y, 3.9, 1.8, hd, b, c, head_size=18, body_size=14)
    anim(s, cc, "fly_up", "click")
notes(s, "[8:30-9:30 | Speaker 2] SHAP on XGBoost and permutation importance on both final models agree. The second-semester approval rate, a feature we built in Part 1, is the top contributor for all three classes, "
         "followed by tuition status and approved units. Shuffling second-semester approved units costs 0.17 macro F1 for XGBoost and 0.19 for the MLP. In plain terms: the models read how many courses a student passed. That explains the ceiling, and it is not causal.")
set_transition(s, "fade")

# 10 ---- fairness
s = new_slide()
title(s, "Fairness audit: young students are missed more often")
pic, h = picture(s, nb_image(30, 1), 0.6, 1.55, 7.9, "Figure - fairness audit")
anim(s, pic, "wipe_left", "click")
tk = card(s, 0.6, 1.55 + h + 0.25, 7.9, 1.55, "Removing attributes is not a remedy", "Age over 25 is still predictable from the other columns (ROC-AUC 0.96). The gaps inherit real base-rate differences, so equalising them trades off accuracy.", GREEN, head_size=17, body_size=14)
f1 = stat(s, 8.9, 1.55, 3.8, 1.6, "0.55 vs 0.85", "dropout recall, aged ≤ 20 vs > 25 (XGBoost)", RUST, num_size=28)
f2 = stat(s, 8.9, 3.3, 3.8, 1.6, "0.65 vs 0.87", "dropout recall, non-debtors vs debtors", RUST, num_size=28)
f3 = stat(s, 8.9, 5.05, 3.8, 1.6, "0.30 → 0.22", "age-band recall gap after dropping 5 personal attributes", GOLD, num_size=28)
anim(s, f1, "fly_up", "click")
anim(s, f2, "fly_up", "click")
anim(s, f3, "fly_up", "click")
anim(s, tk, "fade", "click")
notes(s, "[9:30-10:30 | Speaker 2] Dropout base rates differ strongly by group, and both models follow them. The sharper test is error rates: dropout recall is 0.85 for students over 25 but only 0.55 for those aged 20 or younger; "
         "indebted students also receive more false alarms. Dropping the five personal attributes barely helps, the gap goes from 0.30 to 0.22, because age is recoverable from the other columns. So fairness has to be handled by how the model is used, not by deleting columns.")
set_transition(s, "push_up")

# 11 ---- deployment
s = new_slide()
title(s, "Deployment and monitoring: how it would run")
dm = [("Serve", "One versioned scikit-learn Pipeline (preprocessing + XGBoost). Batch-score all students after semester 2; output class probabilities plus the top SHAP reasons.", RUST),
      ("Monitor", "Data drift on approved units, tuition status and course mix. Delayed-label performance each cohort. Recall and false-positive rate by age band and debt status.", GOLD),
      ("Act", "A human advisor reviews each flag and offers support. Retrain yearly with the same nested-CV protocol; roll back if the new model is not better.", GREEN)]
for i, (h, b, c) in enumerate(dm):
    cc = card(s, 0.6 + i * 4.15, 1.7, 3.95, 3.7, h, b, c, head_size=22, body_size=16)
    anim(s, cc, "wipe_left", "click")
ft = card(s, 0.6, 5.7, 12.1, 1.2, "Timing", "The model needs second-semester data, so it is an end-of-year-one early-warning tool, not an enrollment-time predictor.", SLATE, head_size=17, body_size=15)
anim(s, ft, "fade", "click")
notes(s, "[10:30-11:15 | Speaker 1] Required deployment note. We would ship the whole fitted Pipeline as one versioned artifact and score students in a batch after semester 2. "
         "Monitoring covers input drift, performance once outcomes are known, and subgroup error rates. A human advisor acts on each flag; the model never decides alone.")
set_transition(s, "cover")

# 12 ---- responsible use
s = new_slide()
title(s, "Responsible use and limitations")
do = card(s, 0.6, 1.6, 5.95, 3.0, "Use it to", "• prompt supportive outreach\n• prioritise advisor time\n• monitor equity by age and debt every cohort", GREEN, head_size=22, body_size=17)
dont = card(s, 6.75, 1.6, 5.95, 3.0, "Never use it for", "• admission or scholarship decisions\n• disciplinary action\n• telling a student they “will fail”", RUST, head_size=22, body_size=17)
lim = card(s, 0.6, 4.85, 12.1, 2.05, "Limitations", "One Portuguese institution, so no evidence it transfers. 885 test students (159 Enrolled): differences under about 0.03 macro F1 are noise. "
           "Observational data: importance is not causation. Many tests, no multiple-comparison correction. The clustering input was chosen after a first look.", GOLD, head_size=20, body_size=16)
anim(s, do, "fly_up", "click")
anim(s, dont, "fly_up", "after")
anim(s, lim, "fade", "click")
notes(s, "[11:15-11:50 | Speaker 1] The model is a prompt for support. It must not feed admission, funding or disciplinary decisions. Honest limits: one institution, a small test set, observational data, uncorrected multiple comparisons.")
set_transition(s, "fade")

# 13 ---- conclusions
s = new_slide(dark=True)
title(s, "Conclusions", dark=True)
pts = [("RQ1", "Outcomes are predictable: macro F1 ≈ 0.72 vs 0.68 for the best baseline. XGBoost is best, statistically tied with its peers.", RUST),
       ("RQ2", "A regularized MLP matches XGBoost but does not beat it; early stopping is what makes it work.", GOLD),
       ("RQ3", "Students separate by academic progress, models read first-year approvals, and errors are unequal by age and debt.", GREEN)]
for i, (h, b, c) in enumerate(pts):
    cc = card(s, 0.6, 1.55 + i * 1.65, 12.1, 1.5, h, b, c, body_size=17, head_size=22, dark=True)
    anim(s, cc, "wipe_left", "click")
last = textbox(s, 0.6, 6.7, 12.1, 0.5, "Next: richer early-term signals, calibrated thresholds per subgroup, and a prospective pilot with advisors.", size=16, color="C9D6E3", name="Next steps")
anim(s, last, "fade", "click")
notes(s, "[11:50-12:00 | Speaker 2] Summarise: predictable but capped by the data; neural network ties; structure and bias are tied to first-year progress. Then hand over to questions.")
set_transition(s, "zoom")

# 14 ---- questions
s = new_slide(dark=True)
for i, (c, x) in enumerate([(GREEN, 0.8), (GOLD, 2.2), (RUST, 3.6)]):
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(5.2), Inches(1.2), Inches(1.2))
    o.fill.solid()
    o.fill.fore_color.rgb = rgb(c)
    o.line.fill.background()
    o.name = f"Outcome circle {i + 1}"
q = textbox(s, 0.8, 1.6, 11.5, 1.5, "Questions?", size=60, color=PAPER, bold=True, font=HEAD, anchor=MSO_ANCHOR.BOTTOM, name="Title")
r = textbox(s, 0.8, 3.5, 11.5, 1.2, "github.com/maangatmaangat7-max/IML-7B-Project\nNotebook, report and all code are in the repository", size=20, color=GOLD, name="Repository")
anim(s, q, "zoom", "auto")
anim(s, r, "fade", "after")
notes(s, "Questions and viva. Every member should be ready to explain any part of the pipeline: preprocessing choices, why XGBoost vs MLP, how to read the held-out metrics, and the fairness risks.")
set_transition(s, "fade")

for sl in prs.slides:
    build_timing(sl)

prs.core_properties.title = "Predicting Student Dropout and Academic Success - Final presentation"
prs.core_properties.author = "Muzamil Abbas; Abdul Muneeb Maangat"
prs.save(OUT)
print("Wrote", OUT, "-", len(prs.slides), "slides")
