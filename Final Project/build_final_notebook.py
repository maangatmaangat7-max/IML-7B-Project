"""Assemble the final integrated notebook from the four executed part notebooks (outputs are kept as they are)."""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
NOTEBOOK = OUT / "Final Integrated Notebook.ipynb"

PARTS = [
    ("Part 1 — Data preparation and leakage-free pipeline", "assignment 1/Part 1 - Data Preparation.ipynb"),
    ("Part 2 — Supervised learning baseline: Naive Bayes vs. decision tree", "assignment 2/Part 2 - Supervised Learning Baseline.ipynb"),
    ("Part 3 — Ensembles, regularization and hyperparameter optimisation", "assignment 3/Part 3 - Ensembles and Hyperparameter Optimisation.ipynb"),
    ("Part 4 — Neural network, unsupervised learning and interpretability", "assignment 4/Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb"),
]

final = nbf.v4.new_notebook()
final.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}
final.cells.append(nbf.v4.new_markdown_cell("""# Predicting Student Dropout and Academic Success — final integrated notebook

**CS-13410 Introduction to Machine Learning · Fall 2026 · Final project (Part 5)**
Group: Muzamil Abbas (70148677), Abdul Muneeb Maangat (70148787) · Instructor: Salman Ali
Repository: <https://github.com/maangatmaangat7-max/IML-7B-Project> · Written report: `Final Report - Predicting Student Dropout and Academic Success.pdf` (same folder).

One dataset (UCI *Predict Students' Dropout and Academic Success*, 4,424 students, three-class target) is taken through the whole lifecycle:

| Part | Content | Source folder |
|---|---|---|
| 1 | Problem framing, EDA, leakage-free preprocessing pipeline | `assignment 1/` |
| 2 | Naive Bayes vs. decision tree, hand-worked split, cross-validation | `assignment 2/` |
| 3 | Random Forest, AdaBoost, XGBoost, Ridge/Lasso/Elastic-Net, nested-CV tuning | `assignment 3/` |
| 4 | PyTorch MLP, PCA and clustering, SHAP / permutation importance, fairness audit | `assignment 4/` |

**How this notebook was assembled.** The four sections below are the executed part notebooks, concatenated in order with all their outputs preserved; no cell was edited. Each part restates the Part 1 split (`random_state=42`) and preprocessing at its start, so that every part also runs on its own from its folder — these restatements are deliberate, not duplicated work. The per-part notebooks, run from their own folders with `python build_partN.py`, are the authoritative executed versions; this combined file has **not** been re-executed as a single kernel session (the full run takes well over an hour, dominated by Part 3's nested cross-validation).

**Headline results (nested-CV macro F1, 10 outer folds):** Bernoulli NB 0.671, tuned tree 0.678, regularized logistic regression 0.720, Random Forest 0.721, AdaBoost 0.715, **XGBoost 0.725**, MLP 0.716. XGBoost improves on the Part 2 tree by +0.047 (corrected paired p = 0.003); the Part 3 and Part 4 models are statistically close to one another, and the held-out test set (885 students) gives the same picture (macro F1 0.69–0.72, bootstrap intervals about ±0.03).

**Deployment, monitoring and responsible-use notes** are in Sections 5.2 and 5.3 of the written report."""))

for title, path in PARTS:
    part = nbf.read(ROOT / path, as_version=4)
    final.cells.append(nbf.v4.new_markdown_cell(f"---\n\n# {title}\n\n*Source: `{path}`*"))
    final.cells.extend(part.cells)

nbf.write(final, NOTEBOOK)
print("Wrote", NOTEBOOK, "with", len(final.cells), "cells")
