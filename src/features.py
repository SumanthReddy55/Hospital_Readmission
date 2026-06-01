"""
features.py
Domain-aware feature engineering for hospital readmission prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os


AGE_MAP = {
    "[0-10)": 0, "[10-20)": 1, "[20-30)": 2, "[30-40)": 3,
    "[40-50)": 4, "[50-60)": 5, "[60-70)": 6, "[70-80)": 7,
    "[80-90)": 8, "[90-100)": 9,
}

MEDICATION_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide",
    "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose",
    "miglitol", "troglitazone", "tolazamide", "examide",
    "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
]

LABEL_ENCODE_COLS = [
    "race", "gender",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
]

ONE_HOT_COLS = ["change", "diabetesMed", "max_glu_serum", "A1Cresult"]


def _encode_medications(df: pd.DataFrame) -> pd.DataFrame:
    """Convert medication columns: No=0, Steady=1, Up/Down=2 (changed)."""
    med_map = {"No": 0, "Steady": 1, "Up": 2, "Down": 2}
    present = [c for c in MEDICATION_COLS if c in df.columns]
    for col in present:
        df[col] = df[col].map(med_map).fillna(0).astype(int)
    # Total number of medications changed this admission
    df["n_meds_changed"] = df[present].apply(lambda r: (r == 2).sum(), axis=1)
    return df


def engineer_features(df: pd.DataFrame,
                       encoders_path: str = "models/encoders.pkl",
                       fit: bool = True) -> pd.DataFrame:
    """
    Apply all feature engineering transformations.

    Parameters
    ----------
    df : pd.DataFrame
        Output of preprocess.load_and_clean()
    encoders_path : str
        Where to save / load fitted LabelEncoders.
    fit : bool
        True during training (fit+transform), False during inference (transform only).

    Returns
    -------
    pd.DataFrame
        Feature matrix ready for modelling.
    """
    df = df.copy()

    # 1. Age: ordinal encoding
    df["age"] = df["age"].map(AGE_MAP).fillna(4)

    # 2. Diagnosis features from ICD-9 codes
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    if "diag_1" in df.columns:
        df["has_diabetes_primary"] = df["diag_1"].str.startswith("250").astype(int)
        df["has_circulatory"]      = df["diag_1"].str.startswith(("390", "391", "392", "393", "394",
                                                                    "395", "396", "397", "398", "399",
                                                                    "4")).astype(int)
        df["has_respiratory"]      = df["diag_1"].str.startswith(("46", "47", "48", "49", "5")).astype(int)

    diag_cols_present = [c for c in ["diag_1", "diag_2", "diag_3"] if c in df.columns]
    df["unique_diagnoses"] = df[diag_cols_present].nunique(axis=1)
    df.drop(columns=diag_cols_present, inplace=True, errors="ignore")

    # 3. Medication encoding
    df = _encode_medications(df)

    # 4. Derived clinical features
    if "num_lab_procedures" in df.columns and "time_in_hospital" in df.columns:
        df["lab_per_day"] = (
            df["num_lab_procedures"] / df["time_in_hospital"].replace(0, 1)
        ).round(2)

    if "number_inpatient" in df.columns and "number_outpatient" in df.columns:
        df["total_prior_visits"] = df["number_inpatient"] + df["number_outpatient"]

    # 5. Label-encode low-cardinality categoricals
    encoders = {}
    if not fit and os.path.exists(encoders_path):
        encoders = joblib.load(encoders_path)

    for col in LABEL_ENCODE_COLS:
        if col not in df.columns:
            continue
        df[col] = df[col].astype(str)
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
        else:
            le = encoders.get(col)
            if le:
                df[col] = df[col].map(
                    dict(zip(le.classes_, le.transform(le.classes_)))
                ).fillna(-1).astype(int)

    if fit:
        os.makedirs(os.path.dirname(encoders_path), exist_ok=True)
        joblib.dump(encoders, encoders_path)

    # 6. One-hot encode remaining categoricals
    present_ohe = [c for c in ONE_HOT_COLS if c in df.columns]
    if present_ohe:
        df = pd.get_dummies(df, columns=present_ohe, drop_first=True)

    # 7. Fill any remaining NaN with column median
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Convert bool columns to int
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)

    print(f"[features] Final shape: {df.shape}")
    return df


if __name__ == "__main__":
    from preprocess import load_and_clean
    df = load_and_clean("data/diabetic_data.csv")
    df_feat = engineer_features(df)
    print(df_feat.dtypes.value_counts())
    print(df_feat.head(2))