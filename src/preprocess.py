"""
preprocess.py
Load and clean the UCI Diabetes 130-US dataset.
"""

import pandas as pd
import numpy as np
import os


DROP_COLS = [
    "encounter_id",
    "patient_nbr",
    "weight",
    "payer_code",
    "medical_specialty",
    "examide",
    "citoglipton",
]


def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load the raw CSV, replace sentinel missing values,
    drop uninformative columns, and binarise the target.

    Parameters
    ----------
    path : str
        Absolute or relative path to diabetic_data.csv

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with binary 'target' column.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Download from: https://archive.ics.uci.edu/ml/datasets/"
            "Diabetes+130-US+hospitals+for+years+1999-2008"
        )

    df = pd.read_csv(path, na_values=["?"], low_memory=False)

    # Drop columns with very high missingness or near-zero variance
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Remove rows with missing demographic info
    df.dropna(subset=["race", "gender"], inplace=True)

    # Remove records where patient died or was transferred to hospice
    # (discharge_disposition_id 11, 13, 14, 19, 20, 21)
    exclude_discharge = [11, 13, 14, 19, 20, 21]
    df = df[~df["discharge_disposition_id"].isin(exclude_discharge)]

    # Binarise target: 1 = readmitted within 30 days, 0 = otherwise
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df.drop(columns=["readmitted"], inplace=True)

    df.reset_index(drop=True, inplace=True)

    print(f"[preprocess] Loaded {len(df):,} rows | "
          f"Target ratio: {df['target'].mean():.2%} readmitted")
    return df


if __name__ == "__main__":
    df = load_and_clean("data/diabetic_data.csv")
    print(df.shape)
    print(df["target"].value_counts())