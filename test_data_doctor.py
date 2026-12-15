"""
test_data_doctor.py
-------------------
Automated test suite covering data_analysis.py, data_cleaning.py, report.py,
and an end-to-end Streamlit AppTest smoke check for app.py.
"""

from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Ensure local module imports resolve cleanly regardless of cwd
sys.path.insert(0, os.path.dirname(__file__))

from data_analysis import (
    calculate_quality_score,
    detect_duplicates,
    detect_invalid_formats,
    detect_missing_values,
    detect_outliers,
    generate_sample_dataset,
    get_dataset_overview,
    get_excel_sheet_names,
    load_dataset,
    run_full_analysis,
)
from data_cleaning import (
    apply_cleaning_pipeline,
    clean_missing_values,
    export_to_csv_bytes,
    export_to_excel_bytes,
    remove_duplicates,
    standardize_missing_placeholders,
    trim_whitespace,
)
from report import (
    build_recommendations,
    generate_html_report,
    generate_markdown_report,
)


# ---------------------------------------------------------------------------
# Data Loading & Overview Tests
# ---------------------------------------------------------------------------
def test_load_csv_and_latin1_fallback():
    csv_text = "name,city,age\nJosé,São Paulo,29\nAlice,London,34\n"
    buf = io.BytesIO(csv_text.encode("latin-1"))
    df = load_dataset(buf, "people.csv")
    assert df.shape == (2, 3)
    assert list(df.columns) == ["name", "city", "age"]


def test_load_excel_multisheet():
    excel_buf = io.BytesIO()
    with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="First", index=False)
        pd.DataFrame({"b": [3, 4, 5]}).to_excel(writer, sheet_name="Second", index=False)

    excel_buf.seek(0)
    sheets = get_excel_sheet_names(excel_buf)
    assert sheets == ["First", "Second"]

    df_second = load_dataset(excel_buf, "book.xlsx", sheet_name="Second")
    assert df_second.shape == (3, 1)
    assert list(df_second.columns) == ["b"]


def test_load_dataset_rejects_empty_and_unsupported():
    with pytest.raises(ValueError):
        load_dataset(io.BytesIO(b""), "empty.csv")

    with pytest.raises(ValueError):
        load_dataset(io.BytesIO(b"hello"), "notes.txt")


def test_overview_on_sample_dataset():
    df = generate_sample_dataset()
    overview = get_dataset_overview(df)
    assert overview["rows"] == len(df)
    assert overview["columns"] == df.shape[1]
    assert "salary" in overview["numeric_columns"]
    assert "email" in overview["categorical_columns"]
    assert not overview["column_summary_df"].empty


# ---------------------------------------------------------------------------
# Diagnostic Checks Tests
# ---------------------------------------------------------------------------
def test_detect_missing_values_and_placeholders():
    df = pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0],
            "b": ["ok", "N/A", None],
            "c": ["x", "-", "z"],
        }
    )
    res = detect_missing_values(df)
    assert res["total_missing"] == 2
    assert res["rows_with_missing"] == 2
    assert res["total_placeholders"] == 2  # "N/A" and "-"


def test_detect_duplicates_full_and_subset():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "val": ["a", "a", "b", "c"],
            "note": ["x", "y", "z", "w"],
        }
    )
    full_dup = detect_duplicates(df)
    assert full_dup["duplicate_count"] == 0

    subset_dup = detect_duplicates(df, subset=["id", "val"])
    assert subset_dup["duplicate_count"] == 1
    assert subset_dup["total_duplicate_occurrences"] == 2


def test_detect_invalid_formats():
    df = pd.DataFrame(
        {
            "email": ["a@b.com", "bad-email", "c@d.org", "no_at.com"],
            "join_date": ["2024-01-01", "2024-05-12", "not-date", "2023-11-30"],
            "age": [25, -3, "thirty", 190],
            "name": [" Alice ", "Bob", "Carol", "Dave"],
        }
    )
    res = detect_invalid_formats(df)
    assert res["total_invalid_cells"] >= 6
    assert res["columns_affected"] == 3
    assert not res["whitespace_df"].empty
    assert res["whitespace_df"].iloc[0]["Column"] == "name"


def test_detect_outliers_iqr_and_zscore():
    df = pd.DataFrame(
        {
            "normal": [10, 11, 12, 11, 10, 12, 11, 10, 11, 100],
            "constant": [5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
        }
    )
    iqr_res = detect_outliers(df, method="iqr")
    assert iqr_res["total_outlier_cells"] == 1
    assert iqr_res["rows_with_outliers"] == 1

    z_res = detect_outliers(df, method="zscore", z_threshold=2.5)
    assert z_res["total_outlier_cells"] == 1


def test_quality_score_clean_vs_messy():
    clean_df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "email": ["a@x.com", "b@x.com", "c@x.com", "d@x.com", "e@x.com"],
            "score": [80, 82, 84, 81, 83],
        }
    )
    clean_score = calculate_quality_score(clean_df)
    assert clean_score["overall_score"] == 100.0
    assert clean_score["grade"] == "A+"

    messy_df = generate_sample_dataset()
    messy_analysis = run_full_analysis(messy_df)
    assert 0 <= messy_analysis["quality_score"]["overall_score"] < 100.0


# ---------------------------------------------------------------------------
# Data Cleaning & Export Tests
# ---------------------------------------------------------------------------
def test_cleaning_operations_and_exports():
    df = pd.DataFrame(
        {
            "name": [" Alice ", "Bob", " Alice ", "N/A"],
            "age": [30.0, np.nan, 30.0, 40.0],
            "dept": ["Eng", None, "Eng", "Sales"],
        }
    )

    ws_df, ws_log = trim_whitespace(df)
    assert ws_log["cells_affected"] == 2
    assert ws_df["name"].iloc[0] == "Alice"

    ph_df, ph_log = standardize_missing_placeholders(ws_df)
    assert ph_log["cells_affected"] == 1
    assert pd.isna(ph_df["name"].iloc[3])

    dedup_df, dup_log = remove_duplicates(ph_df, keep="first")
    assert dup_log["rows_removed"] == 1
    assert len(dedup_df) == 3

    auto_df, _ = clean_missing_values(dedup_df, strategy="auto")
    assert int(auto_df.isna().sum().sum()) == 0

    csv_bytes = export_to_csv_bytes(auto_df)
    assert b"Alice" in csv_bytes

    excel_bytes = export_to_excel_bytes(auto_df)
    reloaded = pd.read_excel(io.BytesIO(excel_bytes), sheet_name="Cleaned_Data")
    assert reloaded.shape == auto_df.shape


def test_missing_value_strategies():
    df = pd.DataFrame({"num": [10.0, np.nan, 30.0, 10.0], "cat": ["A", None, "B", "A"]})

    mean_df, _ = clean_missing_values(df, strategy="mean")
    assert mean_df["num"].isna().sum() == 0

    zero_df, _ = clean_missing_values(df, strategy="zero")
    assert zero_df["num"].iloc[1] == 0.0

    custom_df, _ = clean_missing_values(df, strategy="custom", custom_value="99")
    assert custom_df["num"].iloc[1] == 99.0
    assert custom_df["cat"].iloc[1] == "99"

    drop_df, _ = clean_missing_values(df, strategy="drop_rows")
    assert len(drop_df) == 3

    drop_col_df, _ = clean_missing_values(
        pd.DataFrame({"good": [1, 2, 3], "mostly_empty": [None, None, 1]}),
        strategy="drop_columns",
        drop_col_threshold=0.5,
    )
    assert list(drop_col_df.columns) == ["good"]


def test_cleaning_pipeline_improves_sample_score():
    raw_df = generate_sample_dataset()
    before = run_full_analysis(raw_df)

    cleaned_df, logs = apply_cleaning_pipeline(
        raw_df,
        trim_ws=True,
        convert_placeholders=True,
        remove_dups=True,
        missing_strategy="auto",
    )
    after = run_full_analysis(cleaned_df)

    assert len(logs) == 4
    assert after["missing"]["total_missing"] == 0
    assert after["duplicates"]["duplicate_count"] == 0
    assert after["quality_score"]["overall_score"] > before["quality_score"]["overall_score"]


# ---------------------------------------------------------------------------
# Report Generation Tests
# ---------------------------------------------------------------------------
def test_report_generation_markdown_and_html():
    raw_df = generate_sample_dataset()
    before = run_full_analysis(raw_df)
    cleaned_df, logs = apply_cleaning_pipeline(raw_df, trim_ws=True, remove_dups=True, missing_strategy="auto")
    after = run_full_analysis(cleaned_df)

    recs = build_recommendations(before)
    assert len(recs) >= 3

    md = generate_markdown_report("sample_employee_records.csv", before, after, logs)
    assert "# 🩺 Data Doctor – Dataset Quality Report" in md
    assert "Post-Cleaning Summary" in md

    html_doc = generate_html_report("sample_<test>.csv", before, after, logs)
    assert "<!DOCTYPE html>" in html_doc
    assert "sample_&lt;test&gt;.csv" in html_doc
    assert "Post-Cleaning Summary" in html_doc


# ---------------------------------------------------------------------------
# Streamlit App Smoke Test
# ---------------------------------------------------------------------------
def test_streamlit_app_smoke():
    from streamlit.testing.v1 import AppTest

    app_path = os.path.join(os.path.dirname(__file__), "app.py")
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    # Click the built-in sample dataset button in the sidebar
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert len(at.metric) >= 5

    # Click "Apply Cleaning" button in the cleaning studio
    apply_btn = next(b for b in at.button if "Apply Cleaning" in b.label)
    apply_btn.click().run()
    assert not at.exception
