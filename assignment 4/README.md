# Assignment 4 — Part 4: neural network, unsupervised learning and interpretability

A PyTorch MLP with dropout, weight decay and early stopping, compared with the best Part 3 model; PCA and clustering of the unlabelled students; and an interpretability and fairness analysis on the project dataset (UCI Predict Students' Dropout and Academic Success).

- `Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb` — the executed deliverable: the MLP and its regularization ablation, nested-CV and held-out comparison with XGBoost, PCA / k-means / Ward analysis, SHAP and permutation importance, the subgroup fairness audit, and the written discussion (Section 7).
- `Part 4 - Report.pdf` — the 3-page report for the portal (MLP, comparison, clustering/PCA, interpretability and fairness).
- `build_part4_report.py` — rebuilds the report from the executed notebook's outputs (needs `reportlab`).
- `build_part4.py` — regenerates and executes the notebook.
- `discussion.md` — source text of the Section 7 write-up (embedded by the build script).
- `requirements.txt` — dependencies.

## Task coverage (project brief, Part 4)

| Requirement | Where |
|---|---|
| MLP in Keras or PyTorch with regularization (dropout / weight decay / early stopping) | Section 1 (PyTorch `TorchMLP`, AdamW weight decay, dropout, early stopping on a held-out slice of each training fold); Section 1.1 and Section 2 ablate each regularizer |
| Clustering and/or PCA on the same data, interpreted | Section 4: PCA, k-means and Ward hierarchical clustering with silhouette selection, stability check, cluster profiles and outcome mix |
| Compare the neural network with the best Part 3 model | Sections 2-3: nested CV on the same 10 folds as Part 3 (corrected paired tests) and a single held-out test evaluation with paired bootstrap |
| Short interpretability and fairness discussion | Section 5 (SHAP, permutation importance), Section 6 (subgroup audit, sensitive-attribute removal, proxy check) and Section 7.3 |

## Reproducing

```bash
pip install -r "assignment 4/requirements.txt"
cd "assignment 4"
python build_part4.py                 # rebuilds and executes the notebook (about 25 minutes on 4 cores)
python build_part4.py --no-execute    # rebuild the notebook without running it
python build_part4.py --refresh-text  # re-render the markdown (e.g. after editing discussion.md) into the executed notebook, keeping outputs
```

All random choices are seeded (`random_state=42`, PyTorch seed from the estimator). The notebook locates `data.csv` from either the repository root or this folder, repeats the Part 1 split and preprocessing, and keeps preprocessing inside each model pipeline so cross-validation folds do not leak. Class imbalance is handled by fold-local class weights in the loss, never by resampling. Re-running the notebook reproduces every number exactly, apart from the printed timings.

## Headline results

Nested-CV macro F1 (10 outer folds, same folds as Part 3): **XGBoost 0.725 ± 0.012**, tuned MLP 0.716 ± 0.013; the difference is not significant (corrected paired p = 0.25) while XGBoost ranks better (ROC-AUC 0.896 vs 0.888, p = 0.015). Test-set macro F1: MLP 0.696, XGBoost 0.694 (paired bootstrap difference +0.002, 95% interval [−0.022, +0.027]); five MLP seeds give 0.702 ± 0.006. Early stopping is the regularizer that matters most (macro F1 0.689 → 0.713, `Enrolled` recall 0.44 → 0.64).

PCA/clustering on the full 239-column matrix mostly finds a small cluster of students with transferred credits (unrelated to outcome); on the 24 academic and profile columns the clustering isolates an academically inactive group (22% of students) of which 81% drop out. Both models rely mainly on first- and second-semester approved units and tuition status. The fairness audit finds unequal error rates across age band (dropout recall 0.55 for students aged 20 or younger vs 0.85 for those over 25) and debt status; removing the five personal attributes does not remove the gap (0.30 → 0.22) because they are recoverable from the remaining columns. See Section 7 of the notebook for the analysis and caveats.
