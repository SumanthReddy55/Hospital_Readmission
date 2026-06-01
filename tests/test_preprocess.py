"""
tests/test_preprocess.py
Basic unit tests — run with: pytest tests/
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from features import engineer_features


# ── Fixture: minimal synthetic dataframe that mirrors the UCI schema ──────────

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age":                        ["[50-60)", "[70-80)", "[30-40)"],
        "race":                       ["Caucasian", "AfricanAmerican", "Hispanic"],
        "gender":                     ["Male", "Female", "Male"],
        "admission_type_id":          [1, 2, 3],
        "discharge_disposition_id":   [1, 6, 3],
        "admission_source_id":        [7, 1, 4],
        "time_in_hospital":           [5, 3, 8],
        "num_lab_procedures":         [40, 20, 60],
        "num_procedures":             [1, 0, 3],
        "num_medications":            [12, 8, 20],
        "number_outpatient":          [0, 1, 2],
        "number_emergency":           [0, 0, 1],
        "number_inpatient":           [1, 0, 2],
        "diag_1":                     ["250.00", "401.9", "486"],
        "diag_2":                     ["250.01", "250.00", "250.80"],
        "diag_3":                     ["401.9",  "272.4",  "250.01"],
        "number_diagnoses":           [7, 5, 9],
        "insulin":                    ["Steady", "No", "Up"],
        "change":                     ["Ch", "No", "Ch"],
        "diabetesMed":                ["Yes", "No", "Yes"],
        "metformin":                  ["No", "Steady", "No"],
        "glipizide":                  ["No", "No", "Steady"],
        "glyburide":                  ["No", "No", "No"],
        "target":                     [1, 0, 1],
    })


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_engineer_features_returns_dataframe(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert isinstance(result, pd.DataFrame)


def test_no_null_values_after_engineering(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert result.isnull().sum().sum() == 0, "Unexpected NaN values after feature engineering"


def test_age_is_numeric(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert pd.api.types.is_numeric_dtype(result["age"]), "age should be numeric"


def test_target_preserved(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert "target" in result.columns
    assert list(result["target"]) == [1, 0, 1]


def test_diabetes_primary_flag(sample_df, tmp_path):
    """Row 0 has diag_1=250.00 → has_diabetes_primary should be 1."""
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert result["has_diabetes_primary"].iloc[0] == 1
    assert result["has_diabetes_primary"].iloc[2] == 0


def test_no_raw_diag_columns_remain(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    for col in ["diag_1", "diag_2", "diag_3"]:
        assert col not in result.columns, f"{col} should have been dropped"


def test_lab_per_day_created(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert "lab_per_day" in result.columns
    expected = round(40 / 5, 2)
    assert result["lab_per_day"].iloc[0] == expected


def test_row_count_preserved(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    assert len(result) == len(sample_df)


def test_all_columns_numeric(sample_df, tmp_path):
    enc_path = str(tmp_path / "encoders.pkl")
    result = engineer_features(sample_df, encoders_path=enc_path, fit=True)
    non_numeric = result.select_dtypes(exclude=["number"]).columns.tolist()
    assert non_numeric == [], f"Non-numeric columns found: {non_numeric}"
