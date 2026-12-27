"""
CM4310 Mini Project: Heart Disease Risk Classification using a Multilayer Perceptron.

Dataset : UCI Heart Disease (id=45), Cleveland subset, 303 patients, 13 features.
Target  : binary - 0 = no disease, 1 = disease (original classes 1-4 merged).

Run:    python heart_disease_mlp.py
Output: console log, figures and result tables in ./outputs
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DATA_CACHE = ROOT / "heart_disease.csv"

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
NOMINAL = ["cp", "restecg", "slope", "thal"]
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]  # outlier analysis

BASE_HIDDEN = (16,)
EPOCH_BUDGETS = [25, 50, 100, 200, 500]
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def save_table(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    print(df.to_string(index=False))


def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=180)
    plt.close()


# --------------------------------------------------------------------------
# Data loading and inspection
# --------------------------------------------------------------------------
def load_data():
    """Fetch from UCI once, then reuse the local CSV copy."""
    if DATA_CACHE.exists():
        df = pd.read_csv(DATA_CACHE)
    else:
        from ucimlrepo import fetch_ucirepo

        heart = fetch_ucirepo(id=45)
        df = pd.concat([heart.data.features, heart.data.targets], axis=1)
        df.to_csv(DATA_CACHE, index=False)
    return df.drop(columns="num"), df["num"]


def inspect_data(X, y_raw):
    section("TASK 1: DATA QUALITY")
    print(f"Instances: {len(X)}   Features: {X.shape[1]}   "
          f"Duplicate rows: {X.duplicated().sum()}")

    kinds = {c: "continuous" for c in CONTINUOUS}
    kinds.update({"ca": "discrete count (0-3)", "sex": "binary", "fbs": "binary",
                  "exang": "binary", "cp": "nominal", "restecg": "nominal",
                  "slope": "nominal", "thal": "nominal"})
    info = pd.DataFrame({
        "feature": X.columns,
        "type": [kinds[c] for c in X.columns],
        "missing": X.isna().sum().values,
        "unique_values": X.nunique().values,
    })
    save_table(info, "table_data_quality")

    counts = y_raw.value_counts().sort_index()
    dist = pd.DataFrame({"num": counts.index, "count": counts.values,
                         "percent": (100 * counts / len(y_raw)).round(1).values})
    print("\nOriginal class distribution:")
    save_table(dist, "table_class_distribution")
    y = (y_raw > 0).astype(int)
    print(f"\nBinary target: no disease = {(y == 0).sum()}, disease = {(y == 1).sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(counts.index.astype(str), counts.values, color="#4C72B0")
    axes[0].set(title="Original target (num)", xlabel="class", ylabel="patients")
    axes[1].bar(["No disease (0)", "Disease (1)"], y.value_counts().sort_index(),
                color=["#55A868", "#C44E52"])
    axes[1].set(title="Binary target used for modelling", ylabel="patients")
    for ax in axes:
        ax.bar_label(ax.containers[0])
    save_fig("fig_class_distribution")
    return y


def inspect_outliers(X_train):
    """Summary statistics, boxplots and IQR analysis on the TRAINING set only."""
    section("TASK 2: OUTLIERS AND NOISE (training set)")
    stats = X_train[CONTINUOUS].describe().T.round(2)
    stats.insert(0, "feature", stats.index)
    save_table(stats, "table_summary_statistics")

    rows = []
    for col in CONTINUOUS:
        q1, q3 = X_train[col].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outside = X_train[col][(X_train[col] < low) | (X_train[col] > high)]
        rows.append({"feature": col, "lower_fence": round(low, 2),
                     "upper_fence": round(high, 2), "outliers": len(outside),
                     "min": X_train[col].min(), "max": X_train[col].max()})
    print("\nIQR analysis:")
    save_table(pd.DataFrame(rows), "table_iqr_outliers")

    fig, axes = plt.subplots(1, len(CONTINUOUS), figsize=(12, 3.8))
    for ax, col in zip(axes, CONTINUOUS):
        sns.boxplot(y=X_train[col], ax=ax, color="#8DA0CB")
        ax.set_title(col)
        ax.set_ylabel("")
    save_fig("fig_boxplots")


# --------------------------------------------------------------------------
# Preprocessing and model
# --------------------------------------------------------------------------
class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorise to the 1.5*IQR fences learned from the fitting data."""

    def fit(self, X, y=None):
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_preprocessor(scale=True, cap=False):
    """Imputation, encoding and scaling. Everything is fitted on training data only."""
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if cap:
        # 'ca' is a small count, so capping applies to the continuous columns only,
        # which are the first five entries of NUMERIC.
        numeric.append(("cap", ColumnTransformer(
            [("iqr", IQRCapper(), list(range(len(CONTINUOUS))))],
            remainder="passthrough")))
    if scale:
        numeric.append(("scale", StandardScaler()))

    binary = SimpleImputer(strategy="most_frequent")
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(numeric), NUMERIC),
        ("bin", binary, BINARY),
        ("nom", nominal, NOMINAL),
    ])


def make_mlp(hidden=BASE_HIDDEN, max_iter=500):
    """ReLU hidden layers, logistic output, cross-entropy loss, Adam optimiser."""
    return MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                         alpha=1e-3, batch_size=32, learning_rate_init=1e-3,
                         max_iter=max_iter, tol=1e-4, n_iter_no_change=20,
                         random_state=SEED)


def make_model(hidden=BASE_HIDDEN, scale=True, cap=False, max_iter=500):
    return Pipeline([("prep", make_preprocessor(scale, cap)),
                     ("mlp", make_mlp(hidden, max_iter))])


def evaluate(model, X_train, y_train, X_test, y_test):
    """5-fold CV on the training set, then fit on all training data and test."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=SCORING,
                            return_train_score=True)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "cv_train_acc": scores["train_accuracy"].mean(),
        "cv_val_acc": scores["test_accuracy"].mean(),
        "cv_val_acc_std": scores["test_accuracy"].std(),
        "cv_val_recall": scores["test_recall"].mean(),
        "cv_val_f1": scores["test_f1"].mean(),
        "cv_val_auc": scores["test_roc_auc"].mean(),
        "train_acc": accuracy_score(y_train, model.predict(X_train)),
        "test_acc": accuracy_score(y_test, pred),
        "test_precision": precision_score(y_test, pred),
        "test_recall": recall_score(y_test, pred),
        "test_f1": f1_score(y_test, pred),
        "test_auc": roc_auc_score(y_test, proba),
        "epochs": model.named_steps["mlp"].n_iter_,
    }


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def select_epoch_budget(X_train, y_train):
    """Cross-validate the training budget on the training set (test set unused)."""
    section("TRAINING BUDGET: 5-fold CV on the training set")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for epochs in EPOCH_BUDGETS:
        for label, scale in [("Standardised", True), ("Raw (unscaled)", False)]:
            scores = cross_validate(make_model(scale=scale, max_iter=epochs),
                                    X_train, y_train, cv=cv, scoring=SCORING,
                                    return_train_score=True)
            rows.append({"max_epochs": epochs, "setting": label,
                         "cv_train_acc": scores["train_accuracy"].mean(),
                         "cv_val_acc": scores["test_accuracy"].mean(),
                         "cv_val_f1": scores["test_f1"].mean(),
                         "cv_val_auc": scores["test_roc_auc"].mean()})
    table = pd.DataFrame(rows)
    save_table(table.round(3), "table_epoch_budget")

    plt.figure(figsize=(7.5, 4))
    for label, group in table.groupby("setting", sort=False):
        line, = plt.plot(group["max_epochs"], group["cv_val_acc"], "o-",
                         label=f"{label}: validation")
        plt.plot(group["max_epochs"], group["cv_train_acc"], "o--",
                 color=line.get_color(), alpha=0.5, label=f"{label}: training")
    plt.xscale("log")
    plt.xticks(EPOCH_BUDGETS, EPOCH_BUDGETS)
    plt.minorticks_off()
    plt.xlabel("Maximum training epochs")
    plt.ylabel("5-fold CV accuracy")
    plt.legend()
    save_fig("fig_epoch_budget")

    # Best validation accuracy for the standardised model; ties -> fewer epochs.
    scaled = table[table["setting"] == "Standardised"]
    best = int(scaled.loc[scaled["cv_val_acc"].round(3).idxmax(), "max_epochs"])
    print(f"\nSelected training budget: {best} epochs")
    return best


def experiment_scaling(data, epochs):
    section("TASK 6a: EFFECT OF INPUT STANDARDISATION")
    rows, models = [], {}
    for label, scale in [("Standardised", True), ("Raw (unscaled)", False)]:
        models[label] = make_model(scale=scale, max_iter=epochs)
        rows.append({"setting": label, **evaluate(models[label], *data)})
    table = pd.DataFrame(rows).round(3)
    save_table(table, "table_exp_scaling")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    metrics = ["cv_val_acc", "cv_val_f1", "test_acc", "test_recall", "test_f1", "test_auc"]
    x = np.arange(len(metrics))
    for i, row in table.iterrows():
        axes[0].bar(x + (i - 0.5) * 0.4, row[metrics].astype(float), 0.4,
                    label=row["setting"])
    axes[0].set_xticks(x, metrics, rotation=30, ha="right")
    axes[0].set(ylim=(0, 1.15), title="Performance")
    axes[0].legend(loc="upper center", ncol=2)
    for label, model in models.items():
        axes[1].plot(model.named_steps["mlp"].loss_curve_, label=label)
    axes[1].set(title="Training loss", xlabel="epoch", ylabel="cross-entropy")
    axes[1].legend()
    save_fig("fig_exp_scaling")


def experiment_architecture(data, epochs):
    section("TASK 6b: EFFECT OF HIDDEN NEURONS AND DEPTH")
    configs = [(8,), (16,), (32,), (64,), (128,), (16, 8), (32, 16), (64, 32)]
    rows = []
    for hidden in configs:
        rows.append({"hidden_layers": "-".join(map(str, hidden)),
                     **evaluate(make_model(hidden, max_iter=epochs), *data)})
    full = pd.DataFrame(rows)
    save_table(full.round(3), "table_exp_architecture")

    x = np.arange(len(configs))
    plt.figure(figsize=(9, 4.5))
    plt.plot(x, full["cv_train_acc"], "o-", label="CV training accuracy")
    plt.errorbar(x, full["cv_val_acc"], yerr=full["cv_val_acc_std"], fmt="s-",
                 capsize=3, label="CV validation accuracy (mean ± std)")
    plt.plot(x, full["test_acc"], "^--", label="Test accuracy")
    plt.xticks(x, full["hidden_layers"])
    plt.axvline(4.5, color="grey", linestyle=":")
    plt.xlabel("Hidden layer sizes (right of dotted line: two layers)")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    save_fig("fig_exp_architecture")

    # Choose by cross-validation only (never by test score); ties -> first listed.
    best = full["cv_val_acc"].round(3).idxmax()
    return configs[best]


def plot_learning_curves(X_train, y_train):
    """Loss per epoch on a fit/validation split of the training data."""
    section("LEARNING CURVES (underfitting vs. overfitting)")
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=SEED)
    prep = make_preprocessor()
    A, B = prep.fit_transform(X_fit), prep.transform(X_val)

    configs = [(2,), (16,), (128,), (64, 32)]
    fig, axes = plt.subplots(1, len(configs), figsize=(14, 3.6), sharey=True)
    rows = []
    for ax, hidden in zip(axes, configs):
        mlp = make_mlp(hidden)
        train_loss, val_loss = [], []
        for _ in range(500):
            mlp.partial_fit(A, y_fit, classes=[0, 1])
            train_loss.append(log_loss(y_fit, mlp.predict_proba(A)))
            val_loss.append(log_loss(y_val, mlp.predict_proba(B)))
        name = "-".join(map(str, hidden))
        ax.plot(train_loss, label="train")
        ax.plot(val_loss, label="validation")
        ax.set(title=f"hidden = {name}", xlabel="epoch")
        ax.grid(alpha=0.3)
        rows.append({"hidden_layers": name, "best_epoch": int(np.argmin(val_loss)) + 1,
                     "min_val_loss": min(val_loss), "final_val_loss": val_loss[-1],
                     "final_train_loss": train_loss[-1]})
    axes[0].set_ylabel("cross-entropy loss")
    axes[0].legend()
    save_fig("fig_learning_curves")
    save_table(pd.DataFrame(rows).round(3), "table_learning_curves")


def experiment_outliers(data, epochs):
    section("SUPPORTING CHECK: OUTLIERS RETAINED vs. CAPPED")
    rows = [{"setting": label, **evaluate(make_model(cap=cap, max_iter=epochs), *data)}
            for label, cap in [("Retained", False), ("Capped at 1.5*IQR", True)]]
    save_table(pd.DataFrame(rows).round(3), "table_exp_outliers")


# --------------------------------------------------------------------------
# Final model
# --------------------------------------------------------------------------
def final_evaluation(hidden, epochs, X_train, y_train, X_test, y_test):
    section(f"TASK 4 & 5: FINAL MODEL, hidden layers = {hidden}")
    model = make_model(hidden, max_iter=epochs).fit(X_train, y_train)
    names = model.named_steps["prep"].get_feature_names_out()
    print(f"Input neurons after encoding: {len(names)}")
    print(model.named_steps["mlp"])

    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)
    print("\n" + classification_report(y_test, pred, digits=3,
                                       target_names=["No disease", "Disease"]))
    report = pd.DataFrame(classification_report(
        y_test, pred, output_dict=True,
        target_names=["No disease", "Disease"])).T.round(3)
    report.insert(0, "class", report.index)
    report.to_csv(OUT / "table_final_report.csv", index=False)

    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=["No disease", "Disease"]).plot(
        cmap="Blues", colorbar=False)
    plt.grid(False)
    plt.title("Test set confusion matrix (threshold 0.5)")
    save_fig("fig_confusion_matrix")

    # Screening threshold: highest threshold whose out-of-fold recall is >= 0.90.
    # Chosen on training data only, then applied once to the test set.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_model(hidden, max_iter=epochs), X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.51, 0.01), 2)
    ok = [t for t in grid if recall_score(y_train, oof >= t) >= 0.90]
    screening = float(max(ok)) if ok else float(grid[0])

    rows = []
    for t in [0.5, screening]:
        p = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
        rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "accuracy": accuracy_score(y_test, p),
                     "precision": precision_score(y_test, p),
                     "recall": recall_score(y_test, p), "f1": f1_score(y_test, p)})
    print(f"Test ROC AUC: {roc_auc_score(y_test, proba):.3f}\n")
    save_table(pd.DataFrame(rows).round(3), "table_threshold")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    # max_iter is a deliberate training budget, so this warning is expected for some runs.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    sns.set_theme(style="whitegrid")
    print(f"Python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}")

    X, y_raw = load_data()
    y = inspect_data(X, y_raw)

    section("TASK 3: TRAIN / TEST SPLIT (before any fitting)")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    print(f"Train: {len(X_train)} (disease {y_train.sum()})   "
          f"Test: {len(X_test)} (disease {y_test.sum()})")
    data = (X_train, y_train, X_test, y_test)

    inspect_outliers(X_train)
    plot_learning_curves(X_train, y_train)
    epochs = select_epoch_budget(X_train, y_train)
    experiment_outliers(data, epochs)
    experiment_scaling(data, epochs)
    best_hidden = experiment_architecture(data, epochs)
    final_evaluation(best_hidden, epochs, *data)
    print(f"\nDone. Figures and tables are in: {OUT}")


if __name__ == "__main__":
    main()
