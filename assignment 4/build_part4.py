"""Build and execute the Part 4 notebook (neural network, unsupervised learning, interpretability and fairness)."""

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient
import time

OUT = Path(__file__).resolve().parent
NOTEBOOK = OUT / "Part 4 - Neural Network, Unsupervised Learning and Interpretability.ipynb"
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}


def md(value):
    nb.cells.append(nbf.v4.new_markdown_cell(value))


def code(value):
    nb.cells.append(nbf.v4.new_code_cell(value))


# Written after inspecting the executed results; see assignment 4/discussion.md.
DISCUSSION = (OUT / "discussion.md").read_text(encoding="utf-8") if (OUT / "discussion.md").exists() else "_Discussion pending executed results._"

md("""# Part 4 — Neural network, unsupervised learning and interpretability

**Project:** Predict Students' Dropout and Academic Success (UCI dataset 697, CC BY 4.0). **Task:** three-class classification (`Dropout`, `Enrolled`, `Graduate`) from information available by the end of semester 2. **Primary metric:** macro F1, with accuracy, balanced accuracy, one-vs-rest ROC-AUC and per-class recall alongside it.

**Part 3 model to beat:** tuned XGBoost, the best model by nested-CV macro F1 in Part 3 (0.725; Random Forest 0.721, regularized logistic regression 0.720, AdaBoost 0.715; Part 2 tree 0.678).

This notebook

1. trains a **multilayer perceptron in PyTorch** with three regularizers (**dropout**, **weight decay**, **early stopping**), shows what each one does, tunes it, and compares it with tuned XGBoost under **nested cross-validation** and on the **held-out test set** (scored once);
2. applies **PCA** and **clustering** (k-means and Ward hierarchical) to the same students, without using the labels, and interprets the result;
3. opens up the models with **SHAP**, **permutation importance** and a **subgroup fairness audit**, and asks whether removing sensitive attributes helps.

Part 1's split and preprocessing are restated unchanged in Section 0. Preprocessing lives **inside** every model pipeline, so each fold learns its own imputation, clip fences, scaling and encodings.""")

md("""## 0. Setup — Part 1 split and preprocessing (unchanged)""")

code(r'''import os
os.environ['PYTHONWARNINGS'] = 'ignore'   # inherited by joblib worker processes

import copy
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import torch
from torch import nn
from IPython.display import display
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, adjusted_rand_score, balanced_accuracy_score,
                             classification_report, f1_score, make_scorer, normalized_mutual_info_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
torch.set_num_threads(1)
SEED = 42
CLASSES = ['Dropout', 'Enrolled', 'Graduate']
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}   # XGBoost and PyTorch need integer labels


def locate_data():
    for path in (Path('../data.csv'), Path('data.csv')):
        if path.exists():
            return path
    raise FileNotFoundError('Run from assignment 4/ or the repository root; data.csv is required')

data = pd.read_csv(locate_data())
assert data.shape == (4424, 37)
X = data.drop(columns='Target')
y = data['Target'].map(CLASS_ID)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)  # identical to Parts 1-3
print('Training/test rows:', len(X_train), len(X_test), '| class ids:', CLASS_ID)
print('Class shares (train):', (y_train.value_counts(normalize=True).sort_index().round(3)).to_dict())''')

code(r'''class AcademicFeatures(BaseEstimator, TransformerMixin):
    """Per-semester approval rates; a zero denominator becomes NaN and is imputed downstream."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X.copy()
        for semester in ('1st', '2nd'):
            prefix = f'Curricular units {semester} sem'
            denominator = out[f'{prefix} (enrolled)'].replace(0, np.nan)
            out[f'{semester} approval rate'] = out[f'{prefix} (approved)'] / denominator
        return out


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip to training-fitted Tukey fences."""
    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(values, [25, 75], axis=0)
        spread = q3 - q1
        self.lower_ = np.where(spread > 0, q1 - 1.5 * spread, -np.inf)
        self.upper_ = np.where(spread > 0, q3 + 1.5 * spread, np.inf)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


categorical = [
    'Marital status', 'Application mode', 'Course', 'Daytime/evening attendance',
    'Previous qualification', 'Nacionality', "Mother's qualification",
    "Father's qualification", "Mother's occupation", "Father's occupation",
]
binary = [
    'Displaced', 'Educational special needs', 'Debtor', 'Tuition fees up to date',
    'Gender', 'Scholarship holder', 'International',
]
constructed = ['1st approval rate', '2nd approval rate']
numeric = [c for c in X_train.columns if c not in categorical + binary] + constructed


def continuous_preprocessing(drop=()):
    """Part 1 preprocessing: median impute, IQR clip, robust scale; one-hot categories.
    `drop` removes raw columns from the model input (used only by the Section 6 sensitive-attribute experiment)."""
    keep = lambda columns: [c for c in columns if c not in drop]
    return Pipeline([
        ('features', AcademicFeatures()),
        ('preprocess', ColumnTransformer([
            ('numeric', Pipeline([
                ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                ('clip', IQRClipper()),
                ('scale', RobustScaler())]), keep(numeric)),
            ('categorical', Pipeline([
                ('impute', SimpleImputer(strategy='most_frequent')),
                ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), keep(categorical)),
            ('binary', SimpleImputer(strategy='most_frequent'), keep(binary)),
        ], remainder='drop')),
    ])


def with_model(preprocessing, model):
    return Pipeline([('prep', preprocessing), ('model', model)])

print('Prepared feature count:', continuous_preprocessing().fit_transform(X_train).shape[1])''')

md("""## 1. The multilayer perceptron

A fully connected network on the 239 preprocessed columns, written in **PyTorch** and wrapped in the scikit-learn estimator API so that it drops into the same pipelines, folds and searches as every earlier model.

* **Architecture:** `Linear → ReLU → Dropout` blocks (tuned width/depth), then a linear layer producing three logits; softmax cross-entropy loss.
* **Class imbalance:** the loss is weighted by balanced class weights computed from the labels of each training fold (never by resampling), consistent with Part 3.
* **Optimiser:** AdamW, which applies **weight decay** (L2 shrinkage decoupled from the gradient step).
* **Regularization:** three separate mechanisms, each ablated in Section 1.1 —
  1. **dropout** (random unit removal during training),
  2. **weight decay** (AdamW),
  3. **early stopping** — a stratified 15 % slice of the *training fold* is held out inside `fit`, validation loss is monitored every epoch, training stops after 15 epochs without improvement, and the weights from the best epoch are restored. The outer test fold never takes part.""")

code(r'''class TorchMLP(ClassifierMixin, BaseEstimator):
    """Multilayer perceptron with dropout, AdamW weight decay and optional early stopping."""

    def __init__(self, hidden=(128, 64), dropout=0.3, weight_decay=0.05, lr=1e-3, batch_size=128,
                 max_epochs=200, patience=15, val_fraction=0.15, early_stopping=True, random_state=SEED):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.early_stopping = early_stopping
        self.random_state = random_state

    def fit(self, X, y):
        torch.set_num_threads(1)
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, np.asarray(y))
        torch.manual_seed(self.random_state)
        generator = torch.Generator().manual_seed(self.random_state)
        # The validation slice is always held out so that learning curves are comparable; it only
        # influences training when early_stopping=True.
        X_tr, X_va, y_tr, y_va = train_test_split(X, y_idx, test_size=self.val_fraction, stratify=y_idx,
                                                  random_state=self.random_state)
        weights = torch.tensor(compute_class_weight('balanced', classes=np.arange(len(self.classes_)), y=y_tr),
                               dtype=torch.float32)
        layers, width = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(self.dropout)]
            width = h
        net = nn.Sequential(*layers, nn.Linear(width, len(self.classes_)))
        optimiser = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()
        Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va).long()

        self.history_ = {'train': [], 'val': []}
        best_loss, best_state, wait, self.best_epoch_ = np.inf, None, 0, 0
        for epoch in range(1, self.max_epochs + 1):
            net.train()
            order = torch.randperm(len(Xt), generator=generator)
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                optimiser.zero_grad()
                loss_fn(net(Xt[idx]), yt[idx]).backward()
                optimiser.step()
            net.eval()
            with torch.no_grad():
                self.history_['train'].append(loss_fn(net(Xt), yt).item())   # eval mode: dropout off, comparable to val
                val_loss = loss_fn(net(Xv), yv).item()
            self.history_['val'].append(val_loss)
            if val_loss < best_loss - 1e-4:
                best_loss, best_state, wait, self.best_epoch_ = val_loss, copy.deepcopy(net.state_dict()), 0, epoch
            else:
                wait += 1
            if self.early_stopping and wait >= self.patience:
                break
        if self.early_stopping and best_state is not None:
            net.load_state_dict(best_state)
        self.n_epochs_ = epoch
        self.net_ = net.eval()
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            logits = self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class BalancedXGB(XGBClassifier):
    """XGBoost fitted with balanced per-sample weights computed from the labels it is given (as in Part 3)."""
    def fit(self, X, y, **kwargs):
        kwargs.setdefault('sample_weight', compute_sample_weight('balanced', y))
        return super().fit(X, y, **kwargs)


def make_xgb(**kw):
    return BalancedXGB(objective='multi:softprob', tree_method='hist', n_jobs=1, random_state=SEED,
                       eval_metric='mlogloss', **kw)


SPACES = {   # the XGBoost space is identical to Part 3
    'xgb': {
        'model__n_estimators': randint(100, 600),
        'model__learning_rate': loguniform(0.02, 0.3),
        'model__max_depth': randint(2, 7),
        'model__min_child_weight': randint(1, 12),
        'model__subsample': uniform(0.6, 0.4),
        'model__colsample_bytree': uniform(0.4, 0.6),
        'model__reg_lambda': loguniform(0.5, 20),
        'model__reg_alpha': loguniform(1e-3, 5),
    },
    'mlp': {
        'model__hidden': [(64,), (128,), (64, 32), (128, 64), (256, 128)],
        'model__dropout': uniform(0.1, 0.5),
        'model__weight_decay': loguniform(1e-3, 3e-1),
        'model__lr': loguniform(3e-4, 5e-3),
        'model__batch_size': [64, 128, 256],
    },
}

def inner_cv(k):
    return StratifiedKFold(k, shuffle=True, random_state=SEED)

def randomized(name, estimator, n_iter=15, cv=3, n_jobs=1):
    return RandomizedSearchCV(with_model(continuous_preprocessing(), estimator), SPACES[name], n_iter=n_iter,
                              scoring='f1_macro', cv=inner_cv(cv), n_jobs=n_jobs, random_state=SEED, refit=True)

# A quick smoke test of the estimator on one split
start = time.time()
smoke = with_model(continuous_preprocessing(), TorchMLP()).fit(X_train, y_train)
mlp = smoke.named_steps['model']
print(f'Fit in {time.time() - start:.1f}s: stopped after {mlp.n_epochs_} epochs, best epoch {mlp.best_epoch_}; '
      f'train-partition macro F1 = {f1_score(y_train, smoke.predict(X_train), average="macro"):.3f}')''')

md("""### 1.1 What each regularizer does

Three otherwise identical wide networks (256-128 units, 150 epochs maximum) are trained on the same split of the training partition: with **no regularization**, with **dropout + weight decay**, and with **dropout + weight decay + early stopping**. The curves show training and validation loss (class-weighted cross-entropy) per epoch. This is an illustration on one split; the cross-validated effect on macro F1 follows in Section 2. (For this figure only, the preprocessing is fitted on the whole training partition; the validation slice is the network's own held-out 15 %.)""")

code(r'''Xp = continuous_preprocessing().fit_transform(X_train)
curve_models = {
    'No regularization': TorchMLP(hidden=(256, 128), dropout=0.0, weight_decay=0.0, early_stopping=False, max_epochs=150),
    'Dropout + weight decay': TorchMLP(hidden=(256, 128), dropout=0.4, weight_decay=0.1, early_stopping=False, max_epochs=150),
    'Dropout + weight decay + early stopping': TorchMLP(hidden=(256, 128), dropout=0.4, weight_decay=0.1,
                                                         early_stopping=True, patience=15, max_epochs=150),
}
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for ax, (name, model) in zip(axes, curve_models.items()):
    model.fit(Xp, y_train)
    h = model.history_
    ax.plot(range(1, len(h['train']) + 1), h['train'], label='training loss', color='#5b7fa6')
    ax.plot(range(1, len(h['val']) + 1), h['val'], label='validation loss', color='#c9622b')
    ax.axvline(model.best_epoch_, color='grey', ls='--', lw=1, label=f'lowest validation loss (epoch {model.best_epoch_})')
    ax.set(title=f'{name}\n(stopped at epoch {model.n_epochs_}, min val loss {min(h["val"]):.3f})', xlabel='epoch')
    ax.legend(fontsize=8)
axes[0].set_ylabel('class-weighted cross-entropy')
plt.tight_layout()
plt.show()''')

md("""## 2. Evaluation design — the same folds as Part 3

* **Outer loop:** 5-fold stratified cross-validation repeated twice (10 folds) on the **training** partition, with the same random state as Part 3, so the folds are identical to the ones that produced the Part 3 scores.
* **Tuned models are scored with nested CV:** inside each outer training fold, a randomized search (3 inner folds) picks hyperparameters from that fold's data only, and the outer test fold is scored with the winner. MLP search: 12 sampled configurations of width/depth, dropout, weight decay, learning rate and batch size; XGBoost: the Part 3 space with 15 draws.
* **Ablation rows** (default hyperparameters, no search) isolate the contribution of each regularizer.
* **Part 3 reference:** XGBoost is re-run here with the Part 3 code, so that paired tests use per-fold scores on identical folds; its macro F1 should reproduce the Part 3 value.
* **Test set:** untouched until Section 3, and scored once.""")

code(r'''def class_recall(y_true, y_pred, label):
    return recall_score(y_true, y_pred, labels=[label], average='macro', zero_division=0)

SCORING = {
    'accuracy': 'accuracy',
    'balanced_accuracy': 'balanced_accuracy',
    'f1_macro': 'f1_macro',
    'roc_auc_ovr': 'roc_auc_ovr',
    **{f'recall_{c}': make_scorer(class_recall, label=i) for c, i in CLASS_ID.items()},
}
OUTER_CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)

CANDIDATES = {
    'MLP (no regularization)': with_model(continuous_preprocessing(), TorchMLP(
        dropout=0.0, weight_decay=0.0, early_stopping=False, max_epochs=100)),
    'MLP (dropout + weight decay)': with_model(continuous_preprocessing(), TorchMLP(
        early_stopping=False, max_epochs=100)),
    'MLP (+ early stopping)': with_model(continuous_preprocessing(), TorchMLP()),
    'MLP (tuned)': randomized('mlp', TorchMLP(), n_iter=12),
    'XGBoost (tuned, Part 3)': randomized('xgb', make_xgb()),
}

results, timings = {}, {}
for name, estimator in CANDIDATES.items():
    start = time.time()
    results[name] = cross_validate(estimator, X_train, y_train, cv=OUTER_CV, scoring=SCORING, n_jobs=4)
    timings[name] = time.time() - start
    r = results[name]
    print(f'{name:32s} macro F1 = {r["test_f1_macro"].mean():.4f} (+/- {r["test_f1_macro"].std():.4f})   [{timings[name]:.0f}s]')''')

code(r'''METRICS = ['accuracy', 'balanced_accuracy', 'f1_macro', 'roc_auc_ovr'] + [f'recall_{c}' for c in CLASSES]
summary = pd.DataFrame({
    name: {m: f'{r[f"test_{m}"].mean():.3f} ± {r[f"test_{m}"].std():.3f}' for m in METRICS}
    for name, r in results.items()
}).T
summary.columns = ['Accuracy', 'Balanced acc.', 'Macro F1', 'ROC-AUC (OvR)', 'Recall Dropout', 'Recall Enrolled', 'Recall Graduate']
print('Mean ± standard deviation over 10 stratified outer folds (training partition only; searched rows are nested)')
display(summary)

fig, ax = plt.subplots(figsize=(10, 4.4))
names = list(results)
bp = ax.boxplot([results[n]['test_f1_macro'] for n in names], patch_artist=True, widths=.6,
                tick_labels=[n.replace(' (', '\n(') for n in names])
for patch, colour in zip(bp['boxes'], ['#d8c8a0', '#c9b27a', '#b09a55', '#c9622b', '#4b8a72']):
    patch.set(facecolor=colour, alpha=.9)
ax.set(ylabel='Macro F1 across 10 outer folds', title='Macro F1: MLP regularization ablation, tuned MLP and tuned XGBoost')
ax.tick_params(axis='x', labelsize=8)
plt.tight_layout()
plt.show()''')

code(r'''# Paired comparisons on identical folds, with the Nadeau-Bengio correction for overlapping training sets
def corrected_paired_t(a, b, n_test_over_train=0.25):
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + n_test_over_train) * d.var(ddof=1))
    return d.mean(), t, 2 * stats.t.sf(abs(t), df=k - 1)

pairs = [('MLP (tuned)', 'XGBoost (tuned, Part 3)'),
         ('MLP (dropout + weight decay)', 'MLP (no regularization)'),
         ('MLP (+ early stopping)', 'MLP (dropout + weight decay)'),
         ('MLP (tuned)', 'MLP (+ early stopping)')]
rows = []
for a, b in pairs:
    for metric in ['f1_macro', 'roc_auc_ovr', 'recall_Enrolled']:
        diff, t, p = corrected_paired_t(results[a][f'test_{metric}'], results[b][f'test_{metric}'])
        rows.append({'A': a, 'B': b, 'metric': metric, 'mean(A-B)': round(diff, 4), 't': round(t, 2), 'p (corrected)': round(p, 4)})
display(pd.DataFrame(rows))''')

md("""## 3. Final models and held-out test evaluation (one look, after every choice is fixed)

The final searches run on the **full training partition** (5 inner folds): 30 sampled MLP configurations, and the 40-draw XGBoost search of Part 3 (same space, folds and seed, so it re-selects the Part 3 configuration). The test set holds 885 students (159 `Enrolled`), so each macro F1 is reported with a **95 % bootstrap interval** (2,000 resamples of the test students), and the **paired** difference between the MLP and XGBoost gets its own interval. A neural network's result also depends on its random initialisation, so the chosen MLP is refit with five different seeds to show how much the test score moves because of that alone.""")

code(r'''mlp_search = RandomizedSearchCV(with_model(continuous_preprocessing(), TorchMLP()), SPACES['mlp'], n_iter=30,
                                scoring='f1_macro', cv=inner_cv(5), n_jobs=4, random_state=SEED).fit(X_train, y_train)
xgb_search = RandomizedSearchCV(with_model(continuous_preprocessing(), make_xgb()), SPACES['xgb'], n_iter=40,
                                scoring='f1_macro', cv=inner_cv(5), n_jobs=4, random_state=SEED).fit(X_train, y_train)

def show(search, label):
    scores = search.cv_results_['mean_test_score']
    params = {k.replace('model__', ''): (round(v, 4) if isinstance(v, float) else v) for k, v in search.best_params_.items()}
    print(f'{label}: best inner macro F1 = {search.best_score_:.4f} | sampled range {scores.min():.3f}-{scores.max():.3f}')
    print('   ', params)

show(mlp_search, 'MLP')
show(xgb_search, 'XGBoost')
final = {'MLP (tuned)': mlp_search.best_estimator_, 'XGBoost (tuned, Part 3)': xgb_search.best_estimator_}
final_mlp = final['MLP (tuned)'].named_steps['model']
print(f'Final MLP stopped after {final_mlp.n_epochs_} epochs (best epoch {final_mlp.best_epoch_}).')''')

code(r'''preds = {n: m.predict(X_test) for n, m in final.items()}
probas = {n: m.predict_proba(X_test) for n, m in final.items()}
rows = []
for name in final:
    rows.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, preds[name]),
        'Balanced acc.': balanced_accuracy_score(y_test, preds[name]),
        'Macro F1': f1_score(y_test, preds[name], average='macro'),
        'ROC-AUC (OvR)': roc_auc_score(y_test, probas[name], multi_class='ovr', average='macro'),
        **{f'Recall {c}': class_recall(y_test, preds[name], i) for c, i in CLASS_ID.items()},
    })
test_table = pd.DataFrame(rows).set_index('Model')

rng = np.random.default_rng(SEED)
y_arr = y_test.to_numpy()
boot = rng.integers(0, len(y_arr), size=(2000, len(y_arr)))
f1_boot = {n: np.array([f1_score(y_arr[idx], p[idx], average='macro') for idx in boot]) for n, p in preds.items()}
ci = {n: np.percentile(v, [2.5, 97.5]) for n, v in f1_boot.items()}
test_table['Macro F1 95% CI'] = [f'[{ci[n][0]:.3f}, {ci[n][1]:.3f}]' for n in test_table.index]
diff = f1_boot['MLP (tuned)'] - f1_boot['XGBoost (tuned, Part 3)']
print(f'Paired bootstrap, MLP minus XGBoost macro F1: {diff.mean():+.3f}  95% CI [{np.percentile(diff, 2.5):+.3f}, {np.percentile(diff, 97.5):+.3f}]')
display(test_table.round(3))

# Seed sensitivity of the chosen MLP configuration
seed_rows = []
for s in range(5):
    m = clone(final['MLP (tuned)']).set_params(model__random_state=s).fit(X_train, y_train)
    seed_rows.append({'seed': s, 'test macro F1': f1_score(y_test, m.predict(X_test), average='macro'),
                      'test ROC-AUC': roc_auc_score(y_test, m.predict_proba(X_test), multi_class='ovr'),
                      'epochs': m.named_steps['model'].n_epochs_})
seeds = pd.DataFrame(seed_rows)
display(seeds.round(3))
print(f'Across seeds: macro F1 {seeds["test macro F1"].mean():.3f} ± {seeds["test macro F1"].std():.3f}, '
      f'range {seeds["test macro F1"].min():.3f}-{seeds["test macro F1"].max():.3f}')''')

code(r'''fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, name in zip(axes[:2], final):
    ConfusionMatrixDisplay.from_predictions(y_test, preds[name], display_labels=CLASSES, normalize='true',
                                            cmap='Blues', values_format='.2f', ax=ax, colorbar=False)
    ax.set_title(name, fontsize=10)
h = final_mlp.history_
axes[2].plot(h['train'], label='training loss', color='#5b7fa6')
axes[2].plot(h['val'], label='validation loss', color='#c9622b')
axes[2].axvline(final_mlp.best_epoch_ - 1, color='grey', ls='--', lw=1, label='epoch kept')
axes[2].set(title='Tuned MLP: learning curve (final fit)', xlabel='epoch', ylabel='class-weighted cross-entropy')
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.show()
print(classification_report(y_test, preds['MLP (tuned)'], target_names=CLASSES, digits=3))''')

md("""## 4. Unsupervised analysis: PCA and clustering

The labels are **not** used to fit anything in this section. Everything is fitted on the preprocessed **training** students and the held-out students are only *assigned* to the learned structure at the end. The question: does the unlabelled student population fall into groups, and do those groups line up with the outcome the supervised models predict?

* **PCA** summarises the columns by a few directions of largest variance; **k-means** and **Ward hierarchical** clustering are run on the leading components that carry 80 % of the variance. The number of clusters is chosen by the **silhouette** score over k = 2…8 (rule fixed in advance), with the elbow shown as a cross-check; stability is checked by refitting on random 80 % subsamples.
* **4.1** runs this on the full 239-column Part 1 matrix. **4.2** repeats it on the 24 academic and student-profile columns, after 4.1 shows what dominates the full matrix. Both are reported; the change of input was made after seeing 4.1, so 4.2 is an exploratory refinement, not a pre-registered analysis.
* Interpretation uses each cluster's mean **raw** (unscaled) features and its outcome mix, and agreement with the outcome is measured with the adjusted Rand index (ARI) and normalised mutual information (NMI).""")

md("""### 4.1 All 239 columns""")

code(r'''prep_u = continuous_preprocessing().fit(X_train)
Z = prep_u.transform(X_train)
Z_test = prep_u.transform(X_test)
feature_names = [n.split('__', 1)[1] for n in prep_u.named_steps['preprocess'].get_feature_names_out()]

pca_full = PCA(random_state=SEED).fit(Z)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n80 = int(np.searchsorted(cum, 0.80) + 1)
n90 = int(np.searchsorted(cum, 0.90) + 1)
print(f'{Z.shape[1]} features -> {n80} components keep 80 % of the variance, {n90} keep 90 %; '
      f'PC1 = {pca_full.explained_variance_ratio_[0]:.1%}, PC2 = {pca_full.explained_variance_ratio_[1]:.1%}')

palette = {0: '#c9622b', 1: '#c9a14a', 2: '#4b8a72'}
cluster_colours = ['#5b7fa6', '#c9622b', '#4b8a72', '#c9a14a', '#8a6bb0', '#777777', '#b0467a', '#3aa6b9']

def pca_overview(Zmat, names, title):
    full = PCA(random_state=SEED).fit(Zmat)
    cumulative = np.cumsum(full.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cumulative, 0.80) + 1)
    scores = full.transform(Zmat)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    shown = min(40, len(cumulative))
    axes[0].plot(range(1, shown + 1), cumulative[:shown], marker='o', ms=3, color='#5b7fa6')
    axes[0].axhline(0.8, color='grey', ls='--', lw=1)
    axes[0].axvline(n_keep, color='grey', ls='--', lw=1)
    axes[0].set(xlabel='number of principal components', ylabel='cumulative explained variance', title=f'{title}: PCA scree')
    for c, name in enumerate(CLASSES):
        m = (y_train == c).to_numpy()
        axes[1].scatter(scores[m, 0], scores[m, 1], s=7, alpha=.45, color=palette[c], label=name)
    axes[1].set(xlabel=f'PC1 ({full.explained_variance_ratio_[0]:.0%})', ylabel=f'PC2 ({full.explained_variance_ratio_[1]:.0%})',
                title='Students on PC1-PC2 (colour = outcome, not used in fitting)')
    axes[1].legend(markerscale=2)
    loads = pd.DataFrame(full.components_[:2].T, index=names, columns=['PC1', 'PC2'])
    top = loads.reindex(loads['PC1'].abs().sort_values(ascending=False).index).head(8)
    top[::-1].plot.barh(ax=axes[2], color=['#5b7fa6', '#c9a14a'])
    axes[2].set(title='Largest PC1 loadings (with their PC2 loadings)', xlabel='loading')
    plt.tight_layout()
    plt.show()
    print('Largest PC2 loadings:', loads['PC2'].abs().sort_values(ascending=False).head(6).round(2).to_dict())
    return n_keep

pca_overview(Z, feature_names, 'All 239 columns')''')

code(r'''def silhouette_sweep(P, title):
    ks = list(range(2, 9))
    inertia, silhouette = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(P)
        inertia.append(km.inertia_)
        silhouette.append(silhouette_score(P, km.labels_))
    chosen = ks[int(np.argmax(silhouette))]
    print('Silhouette by k:', {k: round(v, 3) for k, v in zip(ks, silhouette)}, '-> chosen k =', chosen)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(ks, inertia, marker='o', color='#5b7fa6')
    axes[0].set(xlabel='k', ylabel='within-cluster sum of squares', title=f'{title}: elbow')
    axes[1].plot(ks, silhouette, marker='o', color='#4b8a72')
    axes[1].axvline(chosen, color='grey', ls='--', lw=1)
    axes[1].set(xlabel='k', ylabel='mean silhouette', title='Silhouette (chosen k dashed)')
    plt.tight_layout()
    plt.show()
    return chosen

pca = PCA(n_components=n80, random_state=SEED).fit(Z)
P = pca.transform(Z)
K = silhouette_sweep(P, 'All 239 columns')
km_full = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(P)
credited = (X_train['Curricular units 1st sem (credited)'] > 0) | (X_train['Curricular units 2nd sem (credited)'] > 0)
diagnosis = pd.DataFrame({'students': np.bincount(km_full.labels_),
                          'share with transferred credits': credited.groupby(km_full.labels_).mean(),
                          'Dropout': y_train.eq(0).groupby(km_full.labels_).mean(),
                          'Enrolled': y_train.eq(1).groupby(km_full.labels_).mean(),
                          'Graduate': y_train.eq(2).groupby(km_full.labels_).mean()})
display(diagnosis.round(3))
print(f'Adjusted Rand vs outcome: {adjusted_rand_score(y_train, km_full.labels_):.3f}; '
      f'NMI: {normalized_mutual_info_score(y_train, km_full.labels_):.3f}')
print('Columns that differ most between the clusters (robust-scaled mean difference):')
gap = pd.DataFrame(Z, columns=feature_names).groupby(km_full.labels_).mean().diff().iloc[-1].abs().sort_values(ascending=False)
print(gap.head(6).round(2).to_dict())''')

md("""### 4.2 Academic and student-profile columns

The one-hot categories and the sparse count columns (credited units, units without evaluations) are left out; what remains are the 24 columns that describe prior attainment, age, semester workload and results, the economic context and the flags. This is the structure the supervised models mostly rely on, and PCA/k-means can now respond to student performance.""")

code(r'''sparse_counts = ('credited', 'without evaluations')
profile_idx = [i for i, n in enumerate(feature_names)
               if not any(n.startswith(c + '_') for c in categorical) and not any(w in n for w in sparse_counts)]
profile_names = [feature_names[i] for i in profile_idx]
Z2, Z2_test = Z[:, profile_idx], Z_test[:, profile_idx]
print(len(profile_names), 'columns:', ', '.join(profile_names))
n80_2 = pca_overview(Z2, profile_names, 'Academic/profile columns')''')

code(r'''pca2 = PCA(n_components=n80_2, random_state=SEED).fit(Z2)
P2 = pca2.transform(Z2)
K2 = silhouette_sweep(P2, 'Academic/profile columns')

kmeans = KMeans(n_clusters=K2, n_init=20, random_state=SEED).fit(P2)
ward = AgglomerativeClustering(n_clusters=K2, linkage='ward').fit(P2)
km_labels, ward_labels = kmeans.labels_, ward.labels_
print(f'k-means vs Ward agreement (adjusted Rand): {adjusted_rand_score(km_labels, ward_labels):.3f}')
for label, lab in [('k-means', km_labels), ('Ward', ward_labels)]:
    print(f'{label:8s} vs outcome: adjusted Rand = {adjusted_rand_score(y_train, lab):.3f}, '
          f'normalised mutual information = {normalized_mutual_info_score(y_train, lab):.3f}')

# Stability: refit k-means on random 80 % subsamples and compare with the full-data clustering on all students
rng = np.random.default_rng(SEED)
stability = []
for _ in range(20):
    idx = rng.choice(len(P2), size=int(.8 * len(P2)), replace=False)
    sub = KMeans(n_clusters=K2, n_init=10, random_state=int(rng.integers(1e6))).fit(P2[idx])
    stability.append(adjusted_rand_score(km_labels, sub.predict(P2)))
print(f'Stability over 20 subsamples (adjusted Rand vs full fit): {np.mean(stability):.3f} ± {np.std(stability):.3f}')

# For reference: what does a finer solution look like?
for k_ref in (3, 4):
    ref = KMeans(n_clusters=k_ref, n_init=20, random_state=SEED).fit(P2)
    print(f'k = {k_ref} for reference: adjusted Rand vs outcome = {adjusted_rand_score(y_train, ref.labels_):.3f}, '
          f'NMI = {normalized_mutual_info_score(y_train, ref.labels_):.3f}, silhouette = {silhouette_score(P2, ref.labels_):.3f}')

mix = pd.crosstab(pd.Series(km_labels, name='k-means cluster'), pd.Series(y_train.map(dict(enumerate(CLASSES))).to_numpy(), name='Target'), normalize='index')
mix.insert(0, 'students', pd.Series(km_labels).value_counts().sort_index())
display(mix.round(3))''')

code(r'''profile_cols = ['Curricular units 2nd sem (approved)', 'Curricular units 2nd sem (grade)', 'Curricular units 1st sem (approved)',
                'Tuition fees up to date', 'Scholarship holder', 'Debtor', 'Age at enrollment', 'Gender',
                'Admission grade', 'Unemployment rate']
profile = X_train[profile_cols].assign(cluster=km_labels).groupby('cluster').mean()
profile['2nd approval rate'] = AcademicFeatures().transform(X_train).assign(cluster=km_labels).groupby('cluster')['2nd approval rate'].mean()
profile.columns = [c.replace('Curricular units ', 'CU ') for c in profile.columns]
print('Mean raw feature values per k-means cluster (training students):')
display(profile.round(2))

# Held-out students are assigned to the clusters learned on the training students
test_clusters = kmeans.predict(pca2.transform(Z2_test))
test_mix = pd.crosstab(pd.Series(test_clusters, name='cluster (test students)'), pd.Series(y_test.map(dict(enumerate(CLASSES))).to_numpy(), name='Target'), normalize='index')
test_mix.insert(0, 'students', pd.Series(test_clusters).value_counts().sort_index())
display(test_mix.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
scores2 = PCA(n_components=2, random_state=SEED).fit(Z2).transform(Z2)
for c in range(K2):
    m = km_labels == c
    axes[0].scatter(scores2[m, 0], scores2[m, 1], s=7, alpha=.5, color=cluster_colours[c], label=f'cluster {c} (n={m.sum()})')
axes[0].set(xlabel='PC1', ylabel='PC2', title=f'k-means clusters (k={K2}) on PC1-PC2')
axes[0].legend(markerscale=2, fontsize=8)
sample = np.random.default_rng(SEED).choice(len(P2), size=400, replace=False)
dendrogram(linkage(P2[sample], method='ward'), truncate_mode='lastp', p=16, ax=axes[1], color_threshold=0, above_threshold_color='#5b7fa6')
axes[1].set(title='Ward dendrogram (400 sampled students, last 16 merges)', xlabel='merged groups (size)', ylabel='merge distance')
plt.tight_layout()
plt.show()''')

md("""## 5. Interpretability: SHAP and permutation importance

* **SHAP** (TreeExplainer) attributes each prediction of the tuned **XGBoost** model to the input columns; one-hot columns are summed back to their original feature so that, for example, all `Course` indicators count as one feature. Values are computed on the **test** students, per class (a positive value pushes the model towards that class).
* **Permutation importance** is model-agnostic and is applied to **both** tuned models on the raw columns: shuffle one column of the test set, run the whole pipeline, and record the loss in macro F1 (10 shuffles each). Agreement between XGBoost and the MLP tells us whether they have found the same signal.""")

code(r'''xgb_pipe = final['XGBoost (tuned, Part 3)']
Xt_test = xgb_pipe.named_steps['prep'].transform(X_test)
raw_names = [n.split('__', 1)[1] for n in xgb_pipe.named_steps['prep'].named_steps['preprocess'].get_feature_names_out()]
cat_by_length = sorted(categorical, key=len, reverse=True)

def raw_feature(name):
    for column in cat_by_length:
        if name.startswith(column + '_'):
            return column
    return name

owner = [raw_feature(n) for n in raw_names]
explainer = shap.TreeExplainer(xgb_pipe.named_steps['model'])
sv = explainer.shap_values(Xt_test)
sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
print('SHAP array (students, columns, classes):', sv.shape)

by_raw = {c: pd.DataFrame(sv[:, :, i], columns=owner).T.groupby(level=0).sum().T for i, c in enumerate(CLASSES)}
mean_abs = pd.DataFrame({c: by_raw[c].abs().mean() for c in CLASSES})
mean_abs['all classes'] = mean_abs.sum(axis=1)
order = mean_abs.sort_values('all classes', ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, c, colour in zip(axes, CLASSES, ['#c9622b', '#c9a14a', '#4b8a72']):
    mean_abs[c].sort_values(ascending=False).head(10)[::-1].plot.barh(ax=ax, color=colour)
    ax.set(title=f'Mean |SHAP| for class {c} (top 10 raw features)', xlabel='mean |SHAP value| (log-odds)')
plt.tight_layout()
plt.show()
print('Top 10 raw features by total mean |SHAP|:', ', '.join(order.index[:10]))''')

code(r'''fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
x = X_test['Curricular units 2nd sem (approved)'].to_numpy()
s = by_raw['Dropout']['Curricular units 2nd sem (approved)'].to_numpy()
sc = axes[0].scatter(x + np.random.default_rng(SEED).uniform(-.15, .15, len(x)), s, c=X_test['Tuition fees up to date'].to_numpy(),
                     cmap='coolwarm_r', s=14, alpha=.75)
axes[0].axhline(0, color='grey', lw=1)
axes[0].set(xlabel='second-semester approved units (jittered)', ylabel='SHAP value for class Dropout',
            title='Dropout risk vs second-semester approved units')
fig.colorbar(sc, ax=axes[0], label='tuition fees up to date (1 = yes)')

dropout_sv = pd.DataFrame(sv[:, :, 0], columns=raw_names)
top_cols = dropout_sv.abs().mean().sort_values(ascending=False).head(12).index
plt.sca(axes[1])
shap.summary_plot(dropout_sv[top_cols].to_numpy(), pd.DataFrame(Xt_test, columns=raw_names)[top_cols], max_display=12,
                  show=False, plot_size=None)
axes[1].set_title('SHAP summary for class Dropout (top 12 model columns)')
plt.tight_layout()
plt.show()''')

code(r'''def grouped_permutation_importance(model, X, y, n_repeats=10, seed=SEED):
    """Mean drop in macro F1 when one raw column is shuffled (the whole pipeline is re-run)."""
    rng = np.random.default_rng(seed)
    base = f1_score(y, model.predict(X), average='macro')
    rows = {}
    for column in X.columns:
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            drops.append(base - f1_score(y, model.predict(shuffled), average='macro'))
        rows[column] = (np.mean(drops), np.std(drops))
    return pd.DataFrame(rows, index=['macro F1 drop', 'sd']).T

perm = {name: grouped_permutation_importance(m, X_test, y_test) for name, m in final.items()}
both = pd.DataFrame({'XGBoost': perm['XGBoost (tuned, Part 3)']['macro F1 drop'], 'MLP': perm['MLP (tuned)']['macro F1 drop']})
both['mean'] = both.mean(axis=1)
both = both.sort_values('mean', ascending=False)
rho = stats.spearmanr(both['XGBoost'], both['MLP'])
print(f'Spearman rank correlation of permutation importances (37 raw features): {rho.statistic:.2f} (p = {rho.pvalue:.1e})')
print('Top-10 overlap between models:', len(set(both['XGBoost'].nlargest(10).index) & set(both['MLP'].nlargest(10).index)), 'of 10')

fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
top12 = both.head(12)[::-1]
y_pos = np.arange(len(top12))
axes[0].barh(y_pos + .2, top12['XGBoost'], height=.4, color='#4b8a72', label='XGBoost')
axes[0].barh(y_pos - .2, top12['MLP'], height=.4, color='#c9622b', label='MLP')
axes[0].set_yticks(y_pos, top12.index)
axes[0].set(xlabel='drop in test macro F1 when the feature is shuffled', title='Permutation importance (top 12 by mean)')
axes[0].legend()
axes[1].scatter(both['XGBoost'], both['MLP'], s=18, color='#5b7fa6')
for name in both.head(6).index:
    axes[1].annotate(name, (both.loc[name, 'XGBoost'], both.loc[name, 'MLP']), fontsize=7, xytext=(3, 3), textcoords='offset points')
axes[1].set(xlabel='XGBoost importance', ylabel='MLP importance', title=f'Do the two models rely on the same features? (Spearman {rho.statistic:.2f})')
plt.tight_layout()
plt.show()
display(both.head(10).round(4))''')

md("""## 6. Fairness audit

The dataset contains personal attributes (`Gender`, `Age at enrollment`, `Marital status`, `Nacionality`, `International`) and socioeconomic indicators (`Scholarship holder`, `Debtor`, parents' occupation and qualification, `Displaced`, `Educational special needs`). The deployed use would be an **early-warning flag for dropout**, so the harms that matter are: a student who will drop out but is not flagged (a **missed** student; low recall), and a student who is flagged without cause (a **false alarm**; high false-positive rate) — and whether either falls unevenly across groups.

For each group the tables report the actual and predicted dropout rate, the **dropout recall** (true-positive rate; equal-opportunity view) with a 95 % Wilson interval, the dropout **false-positive rate**, and macro F1. Groups with fewer than 30 test students are marked and should not be interpreted. Finally, the XGBoost model is refit **without** the five personal attributes to test whether "fairness through unawareness" changes accuracy or the gaps.""")

code(r'''def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

groups = {
    'Gender': X_test['Gender'].map({0: 'Female', 1: 'Male'}),
    'Age at enrollment': pd.cut(X_test['Age at enrollment'], [0, 20, 25, 100], labels=['<= 20', '21-25', '> 25']),
    'International': X_test['International'].map({0: 'Domestic', 1: 'International'}),
    'Nationality': X_test['Nacionality'].map(lambda v: 'Portuguese' if v == 1 else 'Other'),
    'Marital status': X_test['Marital status'].map(lambda v: 'Single' if v == 1 else 'Not single'),
    'Scholarship holder': X_test['Scholarship holder'].map({0: 'No scholarship', 1: 'Scholarship'}),
    'Debtor': X_test['Debtor'].map({0: 'Not debtor', 1: 'Debtor'}),
    'Displaced': X_test['Displaced'].map({0: 'Not displaced', 1: 'Displaced'}),
    'Special needs': X_test['Educational special needs'].map({0: 'No', 1: 'Yes'}),
}

def subgroup_table(y_true, y_pred, model_name):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = []
    for variable, labels in groups.items():
        for level in pd.Series(labels).dropna().unique():
            m = (labels == level).to_numpy()
            n = int(m.sum())
            actual, flagged = y_true[m] == 0, y_pred[m] == 0
            tp, positives, negatives = int((actual & flagged).sum()), int(actual.sum()), int((~actual).sum())
            lo, hi = wilson(tp, positives)
            rows.append({'model': model_name, 'variable': variable, 'group': str(level), 'n': n,
                         'actual dropout rate': actual.mean(), 'flagged rate': flagged.mean(),
                         'dropout recall': tp / positives if positives else np.nan, 'recall CI low': lo, 'recall CI high': hi,
                         'dropout FPR': int((~actual & flagged).sum()) / negatives if negatives else np.nan,
                         'macro F1': f1_score(y_true[m], y_pred[m], average='macro'), 'small group (n<30)': n < 30})
    return pd.DataFrame(rows)

audit = pd.concat([subgroup_table(y_test, preds[n], n) for n in final], ignore_index=True)
view = audit[audit['model'] == 'XGBoost (tuned, Part 3)'].drop(columns=['model', 'recall CI low', 'recall CI high'])
print('Subgroup audit, XGBoost (tuned) on the held-out test set')
display(view.round(3).reset_index(drop=True))''')

code(r'''def gap_summary(frame):
    rows = []
    for (model, variable), g in frame[~frame['small group (n<30)']].groupby(['model', 'variable']):
        if len(g) < 2:
            continue
        rows.append({'model': model, 'variable': variable,
                     'recall gap (max-min)': g['dropout recall'].max() - g['dropout recall'].min(),
                     'FPR gap (max-min)': g['dropout FPR'].max() - g['dropout FPR'].min(),
                     'flag-rate ratio (min/max)': g['flagged rate'].min() / g['flagged rate'].max(),
                     'actual-rate ratio (min/max)': g['actual dropout rate'].min() / g['actual dropout rate'].max()})
    return pd.DataFrame(rows)

gaps = gap_summary(audit)
display(gaps.round(3))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
plot_data = audit[~audit['small group (n<30)']].reset_index(drop=True)
labels_y = [f'{v}: {g} (n={n})' for v, g, n in zip(plot_data['variable'], plot_data['group'], plot_data['n'])]
unique_labels = list(dict.fromkeys(labels_y))
for offset, (name, colour) in zip([-.15, .15], [('XGBoost (tuned, Part 3)', '#4b8a72'), ('MLP (tuned)', '#c9622b')]):
    sub = plot_data[plot_data['model'] == name]
    ypos = [unique_labels.index(f'{v}: {g} (n={n})') + offset for v, g, n in zip(sub['variable'], sub['group'], sub['n'])]
    axes[0].errorbar(sub['dropout recall'], ypos, xerr=[sub['dropout recall'] - sub['recall CI low'], sub['recall CI high'] - sub['dropout recall']],
                     fmt='o', color=colour, ms=4, capsize=2, label=name)
    axes[1].scatter(sub['actual dropout rate'], sub['flagged rate'], s=22, color=colour, label=name)
axes[0].set_yticks(range(len(unique_labels)), unique_labels, fontsize=7)
axes[0].invert_yaxis()
axes[0].set(xlabel='dropout recall (95 % Wilson interval)', title='Who is missed? Dropout recall by group')
axes[0].legend(fontsize=8)
axes[1].plot([0, 1], [0, 1], color='grey', ls='--', lw=1)
axes[1].set(xlabel='actual dropout rate in the group', ylabel='share flagged as Dropout by the model',
            title='Flag rate vs actual rate (each dot a group)')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()''')

code(r'''# Fairness through unawareness: refit XGBoost with the personal attributes removed (same hyperparameters, same folds of preprocessing)
SENSITIVE = ['Gender', 'Age at enrollment', 'Marital status', 'Nacionality', 'International']
best_xgb_params = {k.replace('model__', ''): v for k, v in xgb_search.best_params_.items()}
blind = with_model(continuous_preprocessing(drop=SENSITIVE), make_xgb(**best_xgb_params)).fit(X_train, y_train)
blind_pred = blind.predict(X_test)
blind_proba = blind.predict_proba(X_test)
preds_blind = {'XGBoost (tuned, Part 3)': preds['XGBoost (tuned, Part 3)'], 'XGBoost without personal attributes': blind_pred}
audit_blind = pd.concat([subgroup_table(y_test, p, n) for n, p in preds_blind.items()], ignore_index=True)
gaps_blind = gap_summary(audit_blind)
compare = gaps_blind[gaps_blind['variable'].isin(['Gender', 'Age at enrollment', 'International', 'Nationality', 'Marital status'])]
display(compare.pivot(index='variable', columns='model', values='recall gap (max-min)').round(3))

blind_boot = np.array([f1_score(y_arr[idx], blind_pred[idx], average='macro') for idx in boot])
d = blind_boot - f1_boot['XGBoost (tuned, Part 3)']
print(f'Test macro F1: with personal attributes {f1_score(y_test, preds["XGBoost (tuned, Part 3)"], average="macro"):.3f}, '
      f'without {f1_score(y_test, blind_pred, average="macro"):.3f} (paired bootstrap difference {d.mean():+.3f} '
      f'[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]); '
      f'ROC-AUC {roc_auc_score(y_test, probas["XGBoost (tuned, Part 3)"], multi_class="ovr"):.3f} -> {roc_auc_score(y_test, blind_proba, multi_class="ovr"):.3f}')

# Are the removed attributes recoverable from what remains? (proxy check on the training partition)
proxy_X = continuous_preprocessing(drop=SENSITIVE).fit_transform(X_train)
proxy_rows = {}
for attribute, target in [('Gender', X_train['Gender']), ('International', X_train['International']),
                          ('Age > 25', (X_train['Age at enrollment'] > 25).astype(int))]:
    proba = cross_val_predict(LogisticRegression(max_iter=2000, C=0.3), proxy_X, target, cv=inner_cv(5), method='predict_proba')[:, 1]
    proxy_rows[attribute] = {'ROC-AUC of predicting it from the remaining columns': roc_auc_score(target, proba)}
display(pd.DataFrame(proxy_rows).T.round(3))''')

md("""## 7. Comparison and discussion

""" + DISCUSSION)

if "--refresh-text" in sys.argv:
    # Re-render the markdown cells (e.g. after editing discussion.md) into the already executed notebook, keeping outputs.
    old = nbf.read(NOTEBOOK, as_version=4)
    assert len(old.cells) == len(nb.cells), "cell count changed; rebuild and re-execute"
    for a, b in zip(old.cells, nb.cells):
        assert a.cell_type == b.cell_type
        if a.cell_type == "markdown":
            a.source = b.source
        else:
            assert a.source == b.source, "code changed; rebuild and re-execute"
    nbf.write(old, NOTEBOOK)
    print("Refreshed text in", NOTEBOOK)
elif "--no-execute" in sys.argv:
    nbf.write(nb, NOTEBOOK)
    print("Wrote (not executed)", NOTEBOOK)
else:
    started = {}

    def on_start(cell=None, cell_index=None, **_):
        started[cell_index] = time.time()
        print(f"[cell {cell_index}] start: {cell.source.strip().splitlines()[0][:70]}", flush=True)

    def on_done(cell=None, cell_index=None, **_):
        print(f"[cell {cell_index}] done in {time.time() - started[cell_index]:.0f}s", flush=True)

    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(OUT)}},
                            on_cell_start=on_start, on_cell_executed=on_done)
    client.execute()
    nbf.write(nb, NOTEBOOK)
    print("Wrote", NOTEBOOK)
