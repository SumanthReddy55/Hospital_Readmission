"""
evaluate.py
Evaluate the trained XGBoost model and generate SHAP explainability plots.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    RocCurveDisplay,
    average_precision_score,
)


PLOTS_DIR = "models"


def plot_confusion_matrix(y_true, y_pred, save_path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Readmit", "Readmit <30d"],
        yticklabels=["No Readmit", "Readmit <30d"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[evaluate] Confusion matrix saved → {save_path}")


def plot_roc_curve(y_true, y_proba, save_path: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax,
                                      name="XGBoost")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_title("ROC Curve — 30-day Readmission")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[evaluate] ROC curve saved → {save_path}")


def plot_shap_summary(model, X_sample, save_path: str):
    """Global SHAP summary (beeswarm) using a random sample of 500 rows."""
    print("[evaluate] Computing SHAP values (this may take ~30 seconds)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[evaluate] SHAP summary saved → {save_path}")
    return explainer, shap_values


def plot_shap_bar(model, X_sample, save_path: str):
    """Mean absolute SHAP bar chart — easier to read than beeswarm."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title("Mean |SHAP| — Top Features")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[evaluate] SHAP bar chart saved → {save_path}")


def evaluate(model, X_test, y_test, sample_size: int = 500):
    """
    Run full evaluation: print metrics, save all plots.

    Parameters
    ----------
    model       : fitted XGBClassifier
    X_test      : pd.DataFrame  test features
    y_test      : pd.Series     test labels
    sample_size : int           rows to use for SHAP (speed vs coverage)
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)

    print("\n" + "=" * 60)
    print("  Evaluation Results")
    print("=" * 60)
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=["No Readmit", "Readmit <30d"]
    ))
    print("=" * 60)

    # Plots
    plot_confusion_matrix(y_test, y_pred,
                          os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plot_roc_curve(y_test, y_proba,
                   os.path.join(PLOTS_DIR, "roc_curve.png"))

    # SHAP on a random sample for speed
    idx = np.random.choice(len(X_test), min(sample_size, len(X_test)), replace=False)
    X_sample = X_test.iloc[idx]

    plot_shap_summary(model, X_sample,
                      os.path.join(PLOTS_DIR, "shap_summary.png"))
    plot_shap_bar(model, X_sample,
                  os.path.join(PLOTS_DIR, "shap_bar.png"))

    print(f"\n[evaluate] All plots written to {PLOTS_DIR}/")
    return {"roc_auc": roc_auc, "pr_auc": pr_auc}


if __name__ == "__main__":
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from preprocess import load_and_clean
    from features import engineer_features

    df = load_and_clean("data/diabetic_data.csv")
    df = engineer_features(df, fit=False)
    X = df.drop(columns=["target"])
    y = df["target"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = joblib.load("models/xgb_model.pkl")
    evaluate(model, X_test, y_test)
