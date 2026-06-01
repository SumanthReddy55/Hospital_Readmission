"""
run_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Master script — runs the full ML pipeline end-to-end:
  1. Load & clean data
  2. Engineer features
  3. Train XGBoost
  4. Evaluate (metrics + SHAP plots)

Usage
-----
    python run_pipeline.py                        # default data path
    python run_pipeline.py --data path/to/file.csv
    python run_pipeline.py --cv                   # add 5-fold cross-validation
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import load_and_clean
from features   import engineer_features
from train      import train
from evaluate   import evaluate
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(
        description="Hospital Readmission Prediction — Full Pipeline"
    )
    parser.add_argument(
        "--data", default="data/diabetic_data.csv",
        help="Path to diabetic_data.csv (default: data/diabetic_data.csv)"
    )
    parser.add_argument(
        "--cv", action="store_true",
        help="Run 5-fold cross-validation before final training"
    )
    args = parser.parse_args()

    print("\n" + "█" * 60)
    print("  Hospital Readmission Prediction — Full Pipeline")
    print("█" * 60 + "\n")

    # Step 1 + 2: preprocess and feature-engineer (also done inside train())
    # We run them here too so we can pass X_test / y_test to evaluate()
    model, X_test, y_test, feature_names = train(
        data_path=args.data,
        run_cv=args.cv,
    )

    # Rebuild X_test / y_test from scratch for evaluate() (same random_state)
    df = load_and_clean(args.data)
    df = engineer_features(df, fit=False)
    X = df.drop(columns=["target"])
    y = df["target"]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Step 3: evaluation + SHAP
    metrics = evaluate(model, X_test, y_test)

    print("\n" + "█" * 60)
    print("  Pipeline complete!")
    print(f"  ROC-AUC : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC  : {metrics['pr_auc']:.4f}")
    print("  Plots saved in models/")
    print("  Start the API: python api/app.py")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()
