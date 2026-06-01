"""
train.py
Train an XGBoost classifier for 30-day hospital readmission prediction.
Saves the model and feature list to models/.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from preprocess import load_and_clean
from features import engineer_features


MODEL_PATH   = "models/xgb_model.pkl"
FEATURE_PATH = "models/feature_names.pkl"

XGBOOST_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
)


def train(data_path: str = "data/diabetic_data.csv",
          run_cv: bool = False) -> tuple:
    """
    Full training pipeline.

    Parameters
    ----------
    data_path : str
        Path to diabetic_data.csv
    run_cv : bool
        Whether to run 5-fold CV before final training (adds ~2 min).

    Returns
    -------
    tuple  (model, X_test, y_test, feature_names)
    """
    print("=" * 60)
    print("  Hospital Readmission Prediction — Training Pipeline")
    print("=" * 60)

    # Load & engineer features
    df = load_and_clean(data_path)
    df = engineer_features(df, fit=True)

    target_col = "target"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    feature_names = list(X.columns)

    # Train / test split — stratified to preserve class ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[train] Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"[train] Positive class in train: {y_train.mean():.2%}")

    # Optional: cross-validation score for confidence
    if run_cv:
        print("\n[train] Running 5-fold CV (this takes a few minutes)...")
        cv_model = XGBClassifier(**XGBOOST_PARAMS)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            cv_model, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1
        )
        print(f"[train] CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Compute sample weights to handle class imbalance
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)

    # Final model training
    print("\n[train] Fitting XGBoost...")
    model = XGBClassifier(**XGBOOST_PARAMS)
    model.fit(
        X_train, y_train,
        sample_weight=sample_weights,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # Persist model and feature list
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_names, FEATURE_PATH)

    print(f"\n[train] Model saved  → {MODEL_PATH}")
    print(f"[train] Features saved → {FEATURE_PATH}")
    print("=" * 60)

    return model, X_test, y_test, feature_names


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/diabetic_data.csv")
    parser.add_argument("--cv",   action="store_true",
                        help="Run 5-fold cross-validation before final fit")
    args = parser.parse_args()
    train(data_path=args.data, run_cv=args.cv)
