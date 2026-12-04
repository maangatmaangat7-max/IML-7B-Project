# Viva preparation: who can be asked what

Each member is asked at least one question on a part of the pipeline they did not primarily own, so everyone should be able to answer all of these. Numbers are from the executed notebooks (`Final Integrated Notebook.ipynb`).

| Topic | Question | Short answer |
|---|---|---|
| Preprocessing | Why is everything inside a Pipeline? | Fitting imputers, clippers and scalers on all data would leak test information into cross-validation. Inside a Pipeline they are re-fitted on each training fold. |
| Preprocessing | Why robust scaling and IQR clipping? | Several count variables are heavy-tailed. Median/IQR statistics are not distorted by outliers; clipping bounds are fitted on training data only. |
| Metric | Why macro F1, not accuracy? | `Enrolled` is only 18% of students. Macro F1 gives each class equal weight, so ignoring `Enrolled` is penalised. |
| Imbalance | Why class weights, not SMOTE? | Resampling inside cross-validation is easy to get wrong and adds synthetic rows; fold-local class weights change only the loss. |
| Protocol | What is nested CV and why? | An inner loop tunes hyperparameters, an outer loop scores the tuned model on data it never saw, so the reported score is not optimistic. 5 folds × 2 repeats here. |
| Protocol | Why a corrected paired t-test? | Fold training sets overlap, so the naive variance is too small and p-values too optimistic (Nadeau-Bengio correction). |
| Baselines | Why did Gaussian Naive Bayes fail? | Macro F1 0.217, below the majority-class reference 0.222. 34% of the within-class variances of the 239 columns are below 1e-3 (one-hot columns are almost always 0), so a rare category value becomes overwhelming evidence. Restricting to the 21 numeric columns gives 0.651; quantile-binned Bernoulli NB gives 0.671. |
| Ensembles | Why did XGBoost win, and by how much? | +0.047 macro F1 over the best baseline (p = 0.003), but it is statistically tied with Random Forest (p = 0.22) and Lasso logistic regression (p = 0.40). |
| Ensembles | Why did Random Forest beat XGBoost on test? | Test intervals are about ±0.03; the difference is noise. We chose XGBoost from nested CV before looking at test and did not re-select. |
| Regularization | What does Lasso do here? | L1 shrinks coefficients to zero: about 95 of 239 features survive, and it matches the ensembles. |
| Neural net | Which regularizer mattered? | Early stopping (macro F1 0.689 → 0.713, `Enrolled` recall 0.44 → 0.64). Without it validation loss rises after epoch 3. |
| Neural net | Did the MLP beat XGBoost? | No: 0.716 vs 0.725 in nested CV (p = 0.25); on test 0.696 vs 0.694; five seeds vary by ±0.006. |
| Clustering | What did k-means find? | On 24 academic/profile columns, an inactive cluster (22% of students) with 81% dropout. On all 239 columns it only found students with transferred credits (unrelated to the outcome). |
| Interpretability | What do the models rely on? | The second-semester approval rate (a Part 1 feature), tuition status and approved units. Importance is predictive, not causal. |
| Fairness | Where are errors unequal? | Dropout recall 0.55 for age ≤ 20 vs 0.85 for age > 25; 0.65 for non-debtors vs 0.87 for debtors (XGBoost). |
| Fairness | Why not just drop age and gender? | The gap only fell from 0.30 to 0.22: age over 25 is predictable from the other columns (ROC-AUC 0.96). |
| Deployment | How would it be served and monitored? | One versioned Pipeline, batch scoring after semester 2, monitoring drift, cohort performance and subgroup recall/FPR; a human acts on each flag. |
| Limits | What would you not claim? | Generalisation beyond this institution, causal effects, or differences below about 0.03 macro F1 on the 885-student test set. |
