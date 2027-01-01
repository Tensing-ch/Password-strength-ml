"""Training, evaluation, calibration, and reporting pipeline for Project #74.

Usage:
    python -m src.train
    python -m src.train --input-csv path/to/kaggle_passwords.csv  # optional custom CSV
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure project root is importable when executed as a script or module.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_LABELS, FEATURE_NAMES, PasswordFeatureExtractor, extract_feature_matrix
from src.generate_dataset import generate_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRENGTH_LABELS = ["Weak", "Medium", "Strong"]
RANDOM_STATE = 42


def _ensure_dataset(csv_path: Path, size: int, seed: int) -> pd.DataFrame:
    if not csv_path.exists():
        print(f"Dataset not found at {csv_path}; generating {size:,} samples...")
        generate_dataset(csv_path, seed=seed, size=size)
    df = pd.read_csv(csv_path, keep_default_na=False)
    df["password"] = df["password"].astype(str)
    df = df[df["password"].str.len() > 0].copy()

    if "strength" not in df.columns:
        raise ValueError("Input CSV must contain 'password' and 'strength' columns.")
    df["strength"] = pd.to_numeric(df["strength"], errors="coerce")
    df = df.dropna(subset=["strength"]).copy()
    df["strength"] = df["strength"].astype(int)
    if not set(df["strength"].unique()).issubset({0, 1, 2}):
        raise ValueError("Column 'strength' must contain integer labels in {0, 1, 2}.")

    if "family_group" not in df.columns:
        df["family_group"] = [f"row_{i}" for i in range(len(df))]
    if "category" not in df.columns:
        df["category"] = "external"
    if "breach_risk" in df.columns:
        df["breach_risk"] = pd.to_numeric(df["breach_risk"], errors="coerce").astype("Int64")
    return df.reset_index(drop=True)


def _split_group_aware(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Hold out 20% of root-word family groups so evaluation tests unseen word families."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, df["strength"], groups=df["family_group"]))
    return train_idx, test_idx


def _make_hybrid_pipeline(clf) -> Pipeline:
    union = FeatureUnion([
        (
            "handcrafted",
            Pipeline([
                ("extract", PasswordFeatureExtractor()),
                ("scale", StandardScaler()),
            ]),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4),
                max_features=2500,
                sublinear_tf=True,
                lowercase=True,
            ),
        ),
    ])
    return Pipeline([("features", union), ("clf", clf)])


def _make_handcrafted_pipeline(clf, scale: bool = False) -> Pipeline:
    steps = [("extract", PasswordFeatureExtractor())]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def _evaluate_strength_models(
    df: pd.DataFrame,
    X_hc: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[str, Pipeline, dict]:
    pw_train = df["password"].iloc[train_idx].tolist()
    pw_test = df["password"].iloc[test_idx].tolist()
    y_train = df["strength"].iloc[train_idx].to_numpy()
    y_test = df["strength"].iloc[test_idx].to_numpy()
    groups_train = df["family_group"].iloc[train_idx].to_numpy()

    X_hc_train, X_hc_test = X_hc[train_idx], X_hc[test_idx]

    # Precompute TF-IDF inside CV/test safely via fit inside each fold / train split.
    cv = StratifiedGroupKFold(n_splits=5)
    candidates = {
        "Logistic Regression (Hybrid)": "logreg_hybrid",
        "Random Forest": "rf",
        "HistGradientBoosting": "hgb",
        "MLP Neural Net": "mlp",
    }

    results: dict[str, dict] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for display_name, key in candidates.items():
        print(f"[Strength] Evaluating {display_name}...")
        cv_f1s: list[float] = []
        cv_accs: list[float] = []

        for tr_sub, val_sub in cv.split(X_hc_train, y_train, groups=groups_train):
            if key == "logreg_hybrid":
                sc = StandardScaler()
                vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=2500, sublinear_tf=True, lowercase=True)
                X_tr_m = sparse.hstack([
                    sparse.csr_matrix(sc.fit_transform(X_hc_train[tr_sub])),
                    vec.fit_transform([pw_train[i] for i in tr_sub]),
                ])
                X_va_m = sparse.hstack([
                    sparse.csr_matrix(sc.transform(X_hc_train[val_sub])),
                    vec.transform([pw_train[i] for i in val_sub]),
                ])
                clf = LogisticRegression(max_iter=1500, C=2.0, random_state=RANDOM_STATE)
                clf.fit(X_tr_m, y_train[tr_sub])
                preds = clf.predict(X_va_m)
            elif key == "rf":
                clf = RandomForestClassifier(
                    n_estimators=220, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
                )
                clf.fit(X_hc_train[tr_sub], y_train[tr_sub])
                preds = clf.predict(X_hc_train[val_sub])
            elif key == "hgb":
                clf = HistGradientBoostingClassifier(
                    max_iter=220, learning_rate=0.08, max_depth=8, random_state=RANDOM_STATE
                )
                clf.fit(X_hc_train[tr_sub], y_train[tr_sub])
                preds = clf.predict(X_hc_train[val_sub])
            else:
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_hc_train[tr_sub])
                X_va_s = sc.transform(X_hc_train[val_sub])
                clf = MLPClassifier(
                    hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True, random_state=RANDOM_STATE
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    clf.fit(X_tr_s, y_train[tr_sub])
                preds = clf.predict(X_va_s)

            cv_f1s.append(float(f1_score(y_train[val_sub], preds, average="macro")))
            cv_accs.append(float(accuracy_score(y_train[val_sub], preds)))

        # Fit final full-train pipeline for raw string inference and evaluate on held-out group split.
        if key == "logreg_hybrid":
            pipe = _make_hybrid_pipeline(LogisticRegression(max_iter=1500, C=2.0, random_state=RANDOM_STATE))
        elif key == "rf":
            pipe = _make_handcrafted_pipeline(
                RandomForestClassifier(n_estimators=220, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)
            )
        elif key == "hgb":
            pipe = _make_handcrafted_pipeline(
                HistGradientBoostingClassifier(max_iter=220, learning_rate=0.08, max_depth=8, random_state=RANDOM_STATE)
            )
        else:
            pipe = _make_handcrafted_pipeline(
                MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True, random_state=RANDOM_STATE),
                scale=True,
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(pw_train, y_train)

        y_pred = pipe.predict(pw_test)
        y_proba = pipe.predict_proba(pw_test)
        report = classification_report(y_test, y_pred, target_names=STRENGTH_LABELS, output_dict=True)
        cm = confusion_matrix(y_test, y_pred).tolist()

        results[display_name] = {
            "cv_macro_f1_mean": round(float(np.mean(cv_f1s)), 4),
            "cv_macro_f1_std": round(float(np.std(cv_f1s)), 4),
            "cv_accuracy_mean": round(float(np.mean(cv_accs)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "test_weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
            "test_roc_auc_ovr": round(float(roc_auc_score(y_test, y_proba, multi_class="ovr")), 4),
            "test_log_loss": round(float(log_loss(y_test, y_proba)), 4),
            "confusion_matrix": cm,
            "per_class": {
                lbl: {
                    "precision": round(float(report[lbl]["precision"]), 4),
                    "recall": round(float(report[lbl]["recall"]), 4),
                    "f1": round(float(report[lbl]["f1-score"]), 4),
                    "support": int(report[lbl]["support"]),
                }
                for lbl in STRENGTH_LABELS
            },
        }
        fitted_pipelines[display_name] = pipe

    best_name = max(
        results.keys(),
        key=lambda n: (results[n]["cv_macro_f1_mean"], results[n]["test_macro_f1"], -results[n]["test_log_loss"]),
    )
    print(f"[Strength] Selected best model: {best_name} (CV Macro F1={results[best_name]['cv_macro_f1_mean']:.4f}, Test Macro F1={results[best_name]['test_macro_f1']:.4f})")

    # Permutation importance on held-out handcrafted test set using best handcrafted model (HistGradientBoosting/RF/MLP).
    hc_importance_pipe = fitted_pipelines["HistGradientBoosting"]
    perm = permutation_importance(
        hc_importance_pipe.named_steps["clf"],
        X_hc_test,
        y_test,
        n_repeats=6,
        random_state=RANDOM_STATE,
        scoring="f1_macro",
        n_jobs=-1,
    )
    importances = sorted(
        [
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "importance": round(float(max(0.0, mean)), 5),
                "std": round(float(std), 5),
            }
            for name, mean, std in zip(FEATURE_NAMES, perm.importances_mean, perm.importances_std)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    return best_name, fitted_pipelines[best_name], {
        "best_model": best_name,
        "labels": STRENGTH_LABELS,
        "models": results,
        "feature_importances": importances[:18],
    }


def _evaluate_breach_models(
    df: pd.DataFrame,
    X_hc: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[str | None, Pipeline | None, dict | None]:
    if "breach_risk" not in df.columns or df["breach_risk"].isna().any():
        print("[Breach] No complete 'breach_risk' column in CSV; skipping breach ML model.")
        return None, None, None

    pw_train = df["password"].iloc[train_idx].tolist()
    pw_test = df["password"].iloc[test_idx].tolist()
    y_train = df["breach_risk"].iloc[train_idx].to_numpy(dtype=int)
    y_test = df["breach_risk"].iloc[test_idx].to_numpy(dtype=int)
    groups_train = df["family_group"].iloc[train_idx].to_numpy()
    X_hc_train, X_hc_test = X_hc[train_idx], X_hc[test_idx]

    cv = StratifiedGroupKFold(n_splits=5)
    candidates = {
        "Logistic Regression (Hybrid)": "logreg_hybrid",
        "Random Forest": "rf",
        "HistGradientBoosting": "hgb",
    }

    results: dict[str, dict] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    curves: dict[str, dict] = {}

    for display_name, key in candidates.items():
        print(f"[Breach] Evaluating {display_name}...")
        cv_aucs: list[float] = []
        cv_briers: list[float] = []
        cv_f1s: list[float] = []

        for tr_sub, val_sub in cv.split(X_hc_train, y_train, groups=groups_train):
            if key == "logreg_hybrid":
                sc = StandardScaler()
                vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=2500, sublinear_tf=True, lowercase=True)
                X_tr_m = sparse.hstack([
                    sparse.csr_matrix(sc.fit_transform(X_hc_train[tr_sub])),
                    vec.fit_transform([pw_train[i] for i in tr_sub]),
                ])
                X_va_m = sparse.hstack([
                    sparse.csr_matrix(sc.transform(X_hc_train[val_sub])),
                    vec.transform([pw_train[i] for i in val_sub]),
                ])
                clf = LogisticRegression(max_iter=1500, C=1.5, random_state=RANDOM_STATE)
                clf.fit(X_tr_m, y_train[tr_sub])
                proba = clf.predict_proba(X_va_m)[:, 1]
            elif key == "rf":
                clf = RandomForestClassifier(
                    n_estimators=220, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
                )
                clf.fit(X_hc_train[tr_sub], y_train[tr_sub])
                proba = clf.predict_proba(X_hc_train[val_sub])[:, 1]
            else:
                clf = HistGradientBoostingClassifier(
                    max_iter=220, learning_rate=0.08, max_depth=8, random_state=RANDOM_STATE
                )
                clf.fit(X_hc_train[tr_sub], y_train[tr_sub])
                proba = clf.predict_proba(X_hc_train[val_sub])[:, 1]

            preds = (proba >= 0.5).astype(int)
            cv_aucs.append(float(roc_auc_score(y_train[val_sub], proba)))
            cv_briers.append(float(brier_score_loss(y_train[val_sub], proba)))
            cv_f1s.append(float(f1_score(y_train[val_sub], preds)))

        if key == "logreg_hybrid":
            pipe = _make_hybrid_pipeline(LogisticRegression(max_iter=1500, C=1.5, random_state=RANDOM_STATE))
        elif key == "rf":
            pipe = _make_handcrafted_pipeline(
                RandomForestClassifier(n_estimators=220, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)
            )
        else:
            pipe = _make_handcrafted_pipeline(
                HistGradientBoostingClassifier(max_iter=220, learning_rate=0.08, max_depth=8, random_state=RANDOM_STATE)
            )

        pipe.fit(pw_train, y_train)
        y_proba = pipe.predict_proba(pw_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=8, strategy="uniform")

        # Downsample curve points for compact metrics JSON.
        roc_idx = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
        pr_idx = np.linspace(0, len(rec) - 1, min(60, len(rec)), dtype=int)

        results[display_name] = {
            "cv_roc_auc_mean": round(float(np.mean(cv_aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(cv_aucs)), 4),
            "cv_brier_mean": round(float(np.mean(cv_briers)), 4),
            "cv_f1_mean": round(float(np.mean(cv_f1s)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            "test_brier": round(float(brier_score_loss(y_test, y_proba)), 4),
            "test_log_loss": round(float(log_loss(y_test, y_proba)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        curves[display_name] = {
            "roc_fpr": [round(float(v), 4) for v in fpr[roc_idx]],
            "roc_tpr": [round(float(v), 4) for v in tpr[roc_idx]],
            "pr_recall": [round(float(v), 4) for v in rec[pr_idx]],
            "pr_precision": [round(float(v), 4) for v in prec[pr_idx]],
            "cal_pred": [round(float(v), 4) for v in prob_pred],
            "cal_true": [round(float(v), 4) for v in prob_true],
        }
        fitted_pipelines[display_name] = pipe

    best_name = max(
        results.keys(),
        key=lambda n: (results[n]["cv_roc_auc_mean"], -results[n]["cv_brier_mean"]),
    )

    # Check if sigmoid calibration on the winning model improves held-out Brier score.
    best_pipe = fitted_pipelines[best_name]
    raw_brier = results[best_name]["test_brier"]
    calibrated = False
    try:
        cal_cv = StratifiedGroupKFold(n_splits=3)
        splits = list(cal_cv.split(pw_train, y_train, groups=groups_train))
        cal_pipe = CalibratedClassifierCV(estimator=best_pipe, method="sigmoid", cv=splits)
        cal_pipe.fit(pw_train, y_train)
        cal_proba = cal_pipe.predict_proba(pw_test)[:, 1]
        cal_brier = float(brier_score_loss(y_test, cal_proba))
        if cal_brier + 1e-4 < raw_brier:
            best_pipe = cal_pipe
            calibrated = True
            results[best_name]["calibrated_test_brier"] = round(cal_brier, 4)
            results[best_name]["calibrated_test_log_loss"] = round(float(log_loss(y_test, cal_proba)), 4)
            prob_true_c, prob_pred_c = calibration_curve(y_test, cal_proba, n_bins=8, strategy="uniform")
            curves[best_name]["cal_pred"] = [round(float(v), 4) for v in prob_pred_c]
            curves[best_name]["cal_true"] = [round(float(v), 4) for v in prob_true_c]
            print(f"[Breach] Applied sigmoid calibration (Brier {raw_brier:.4f} -> {cal_brier:.4f})")
        else:
            print(f"[Breach] Raw probabilities kept (Brier={raw_brier:.4f}, cal={cal_brier:.4f})")
    except Exception as exc:
        print(f"[Breach] Calibration skipped: {exc}")

    print(
        f"[Breach] Selected best model: {best_name} "
        f"(CV ROC-AUC={results[best_name]['cv_roc_auc_mean']:.4f}, "
        f"Test ROC-AUC={results[best_name]['test_roc_auc']:.4f}, calibrated={calibrated})"
    )

    hc_imp = fitted_pipelines["HistGradientBoosting"]
    perm = permutation_importance(
        hc_imp.named_steps["clf"],
        X_hc_test,
        y_test,
        n_repeats=6,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )
    importances = sorted(
        [
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "importance": round(float(max(0.0, mean)), 5),
                "std": round(float(std), 5),
            }
            for name, mean, std in zip(FEATURE_NAMES, perm.importances_mean, perm.importances_std)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    return best_name, best_pipe, {
        "best_model": best_name,
        "calibrated": calibrated,
        "labels": ["Low Risk", "High Risk"],
        "models": results,
        "curves": curves,
        "feature_importances": importances[:18],
    }


def _save_report_figures(metrics: dict, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Strength model comparison bar chart.
    s_models = metrics["strength"]["models"]
    names = list(s_models.keys())
    cv_f1 = [s_models[n]["cv_macro_f1_mean"] for n in names]
    test_f1 = [s_models[n]["test_macro_f1"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, cv_f1, width=w, label="5-Fold Group CV Macro F1", color="#4f46e5")
    ax.bar(x + w / 2, test_f1, width=w, label="Held-Out Group Test Macro F1", color="#0ea5e9")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0.85, 1.025)
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Password Strength Classifier Comparison (Group-Aware Split)", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    for i, (v1, v2) in enumerate(zip(cv_f1, test_f1)):
        ax.text(i - w / 2, v1 + 0.0025, f"{v1:.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + w / 2, v2 + 0.0025, f"{v2:.3f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(reports_dir / "strength_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix (Best Strength Model).
    best_s = metrics["strength"]["best_model"]
    cm = np.array(s_models[best_s]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(STRENGTH_LABELS)
    ax.set_yticklabels(STRENGTH_LABELS)
    ax.set_xlabel("Predicted Strength")
    ax.set_ylabel("True Strength")
    ax.set_title(f"Confusion Matrix — {best_s}")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cm[i, j] > thresh else "#0f172a", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(reports_dir / "strength_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Breach-Risk ROC Curves + Calibration Curve.
    if metrics.get("breach") is not None:
        curves = metrics["breach"]["curves"]
        b_models = metrics["breach"]["models"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

        for name, c in curves.items():
            auc = b_models[name]["test_roc_auc"]
            axes[0].plot(c["roc_fpr"], c["roc_tpr"], lw=2, label=f"{name} (AUC={auc:.3f})")
        axes[0].plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
        axes[0].set_title("Breach-Risk ROC Curve (Unseen Word Families)")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate")
        axes[0].legend(loc="lower right", fontsize=8)

        for name, c in curves.items():
            axes[1].plot(c["cal_pred"], c["cal_true"], marker="o", lw=1.8, label=name)
        axes[1].plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1, label="Perfectly calibrated")
        axes[1].set_title("Breach-Risk Probability Calibration")
        axes[1].set_xlabel("Mean Predicted Probability")
        axes[1].set_ylabel("Observed Positive Fraction")
        axes[1].legend(loc="upper left", fontsize=8)

        fig.tight_layout()
        fig.savefig(reports_dir / "breach_roc_and_calibration.png", dpi=150)
        plt.close(fig)

    # 4. Top Permutation Feature Importances (Strength).
    top_feats = metrics["strength"]["feature_importances"][:12][::-1]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.barh([f["label"] for f in top_feats], [f["importance"] for f in top_feats], color="#10b981")
    ax.set_xlabel("Mean Macro-F1 Decrease (Permutation Importance)")
    ax.set_title("Top Password Security Features (Strength Model)")
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_importances.png", dpi=150)
    plt.close(fig)


def train_all(
    dataset_path: Path,
    models_dir: Path,
    reports_dir: Path,
    size: int = 18_000,
    seed: int = RANDOM_STATE,
) -> dict:
    df = _ensure_dataset(dataset_path, size=size, seed=seed)
    print(f"Loaded {len(df):,} passwords from {dataset_path}")

    print("Extracting 38 handcrafted cybersecurity features...")
    X_hc = extract_feature_matrix(df["password"].tolist())

    train_idx, test_idx = _split_group_aware(df)
    print(f"Group-aware split: {len(train_idx):,} train / {len(test_idx):,} test "
          f"({df['family_group'].iloc[train_idx].nunique():,} train groups / "
          f"{df['family_group'].iloc[test_idx].nunique():,} unseen test groups)")

    best_s_name, best_s_pipe, strength_metrics = _evaluate_strength_models(df, X_hc, train_idx, test_idx)
    best_b_name, best_b_pipe, breach_metrics = _evaluate_breach_models(df, X_hc, train_idx, test_idx)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_s_pipe, models_dir / "strength_model.joblib")
    if best_b_pipe is not None:
        joblib.dump(best_b_pipe, models_dir / "breach_model.joblib")

    strength_counts = {
        STRENGTH_LABELS[k]: int((df["strength"] == k).sum()) for k in (0, 1, 2)
    }
    breach_counts = None
    if "breach_risk" in df.columns and not df["breach_risk"].isna().any():
        breach_counts = {
            "Low Risk (0)": int((df["breach_risk"] == 0).sum()),
            "High Risk (1)": int((df["breach_risk"] == 1).sum()),
        }
    category_counts = {k: int(v) for k, v in df["category"].value_counts().items()}

    metrics = {
        "project": "Project #74 — Password Strength Classification and Breach-Risk Estimation",
        "dataset": {
            "path": str(dataset_path.name),
            "total_samples": int(len(df)),
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "unique_groups": int(df["family_group"].nunique()),
            "train_groups": int(df["family_group"].iloc[train_idx].nunique()),
            "test_groups": int(df["family_group"].iloc[test_idx].nunique()),
            "strength_distribution": strength_counts,
            "breach_distribution": breach_counts,
            "category_distribution": category_counts,
            "n_handcrafted_features": len(FEATURE_NAMES),
            "random_state": seed,
        },
        "strength": strength_metrics,
        "breach": breach_metrics,
    }

    metrics_path = models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _save_report_figures(metrics, reports_dir)

    print(f"Saved models to {models_dir}/, metrics to {metrics_path}, figures to {reports_dir}/")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Project #74 password security models.")
    parser.add_argument("--input-csv", type=Path, default=Path("data/passwords_dataset.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--size", type=int, default=18_000)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    train_all(args.input_csv, args.models_dir, args.reports_dir, size=args.size, seed=args.seed)


if __name__ == "__main__":
    main()
