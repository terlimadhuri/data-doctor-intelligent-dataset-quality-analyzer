"""
data_analysis.py
----------------
Core analytical engine for Data Doctor – Intelligent Dataset Quality Analyzer.

Provides modular functions to:
1. Load CSV and Excel datasets safely (with encoding & multi-sheet support).
2. Generate a realistic sample messy dataset for beginners and demos.
3. Inspect dataset structure, column data types, and memory footprint.
4. Detect missing values (including disguised missing placeholders).
5. Detect exact and subset-based duplicate rows.
6. Identify invalid data formats (emails, dates, mixed numeric-text, negative ranges, whitespace).
7. Detect numerical outliers using IQR or Z-score methods.
8. Compute an overall Data Quality Score out of 100 across 4 quality dimensions.
"""

from __future__ import annotations

import io
import re
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

# Common string tokens often used as disguised missing values in messy files
MISSING_PLACEHOLDERS = {
    "",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "nil",
    "-",
    "--",
    "?",
    "unknown",
    "missing",
}

# Standard RFC-style simplified email validation regex
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")

# Column-name keywords used to infer semantic validation rules
EMAIL_NAME_KEYWORDS = ("email", "e-mail", "e_mail", "mail")
DATE_NAME_KEYWORDS = ("date", "dob", "birth", "created", "updated", "joined", "timestamp", "time")
NUMERIC_NAME_KEYWORDS = (
    "age",
    "price",
    "salary",
    "amount",
    "score",
    "marks",
    "quantity",
    "qty",
    "count",
    "revenue",
    "cost",
    "income",
    "weight",
    "height",
    "total",
    "balance",
    "fee",
    "rating",
)
NON_NEGATIVE_KEYWORDS = (
    "age",
    "price",
    "salary",
    "amount",
    "quantity",
    "qty",
    "count",
    "revenue",
    "cost",
    "income",
    "weight",
    "height",
    "marks",
    "score",
    "fee",
)


def get_excel_sheet_names(file_obj: BinaryIO | str) -> list[str]:
    """Return all sheet names from an Excel file."""
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    excel_file = pd.ExcelFile(file_obj)
    return list(excel_file.sheet_names)


def load_dataset(
    file_obj: BinaryIO | str,
    file_name: str,
    sheet_name: str | int | None = 0,
) -> pd.DataFrame:
    """
    Load a CSV or Excel dataset into a pandas DataFrame.

    Parameters
    ----------
    file_obj : BinaryIO or str
        Uploaded file-like object or path on disk.
    file_name : str
        Original filename used to detect the file extension.
    sheet_name : str | int | None
        Excel sheet name or index (default first sheet).

    Returns
    -------
    pd.DataFrame
        Loaded dataset.

    Raises
    ------
    ValueError
        If the format is unsupported, unreadable, or the dataset is empty.
    """
    lower_name = file_name.lower().strip()

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    if lower_name.endswith(".csv"):
        # Read raw bytes once so we can fall back across common encodings cleanly
        if isinstance(file_obj, str):
            with open(file_obj, "rb") as f:
                raw_bytes = f.read()
        else:
            raw_bytes = file_obj.read()

        if not raw_bytes or not raw_bytes.strip():
            raise ValueError("The uploaded CSV file is empty.")

        last_error: Exception | None = None
        df: pd.DataFrame | None = None
        for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
                break
            except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
                last_error = exc

        if df is None:
            raise ValueError(f"Unable to parse CSV file: {last_error}")

    elif lower_name.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(file_obj, sheet_name=sheet_name if sheet_name is not None else 0)
        except Exception as exc:
            raise ValueError(f"Unable to read Excel file: {exc}") from exc
    else:
        raise ValueError("Unsupported file format. Please upload a .csv, .xlsx, or .xls file.")

    if df.empty or len(df.columns) == 0:
        raise ValueError("The uploaded dataset contains no rows or columns.")

    # Normalize column names to strings so downstream string operations never fail
    df.columns = [str(col) for col in df.columns]
    return df


def generate_sample_dataset() -> pd.DataFrame:
    """
    Build a realistic sample messy dataset (~45 rows) containing missing values,
    duplicate rows, invalid emails/dates/numbers, negative values, and outliers.
    """
    rows = [
        {"employee_id": 101, "full_name": "Alice Johnson", "email": "alice.johnson@company.com", "age": 29, "join_date": "2022-03-15", "salary": 68000, "department": "Engineering", "performance_score": 88.5},
        {"employee_id": 102, "full_name": "Bob Smith ", "email": "bob.smith@company.com", "age": 34, "join_date": "2021-07-01", "salary": 74000, "department": "Engineering", "performance_score": 91.0},
        {"employee_id": 103, "full_name": "Charlie Lee", "email": "charlie.lee@invalid", "age": 27, "join_date": "2023-01-20", "salary": 59000, "department": "Marketing", "performance_score": 79.0},
        {"employee_id": 104, "full_name": "Diana Patel", "email": "diana.patel@company.com", "age": "thirty", "join_date": "2020-11-10", "salary": 82000, "department": "Finance", "performance_score": 94.0},
        {"employee_id": 105, "full_name": "Ethan Brown", "email": "ethan.brown@company.com", "age": 41, "join_date": "not-a-date", "salary": 91000, "department": "Engineering", "performance_score": 85.0},
        {"employee_id": 106, "full_name": "Fiona Garcia", "email": None, "age": 31, "join_date": "2022-09-05", "salary": 64000, "department": "Sales", "performance_score": 82.0},
        {"employee_id": 107, "full_name": "George Kim", "email": "george.kim@company.com", "age": -5, "join_date": "2021-04-12", "salary": 61000, "department": "Sales", "performance_score": 76.5},
        {"employee_id": 108, "full_name": "Hannah Davis", "email": "hannah.davis@company.com", "age": 26, "join_date": "2023-06-18", "salary": 57000, "department": None, "performance_score": 80.0},
        {"employee_id": 109, "full_name": "Ivan Petrov", "email": "ivan.petrov@company.com", "age": 38, "join_date": "2019-08-22", "salary": 420000, "department": "Executive", "performance_score": 95.5},
        {"employee_id": 110, "full_name": "Julia Chen", "email": "julia.chen@company.com", "age": 30, "join_date": "2022-02-14", "salary": 71000, "department": "Marketing", "performance_score": None},
        # Exact duplicates of 101 and 106
        {"employee_id": 101, "full_name": "Alice Johnson", "email": "alice.johnson@company.com", "age": 29, "join_date": "2022-03-15", "salary": 68000, "department": "Engineering", "performance_score": 88.5},
        {"employee_id": 106, "full_name": "Fiona Garcia", "email": None, "age": 31, "join_date": "2022-09-05", "salary": 64000, "department": "Sales", "performance_score": 82.0},
        {"employee_id": 111, "full_name": "Kevin Wright", "email": "kevin@@company.com", "age": 35, "join_date": "2021-10-03", "salary": 77000, "department": "Finance", "performance_score": 87.0},
        {"employee_id": 112, "full_name": "Laura Martinez", "email": "laura.m@company.com", "age": None, "join_date": "2022-05-19", "salary": 69500, "department": "Engineering", "performance_score": 90.0},
        {"employee_id": 113, "full_name": "Mike Wilson", "email": "mike.wilson@company.com", "age": 44, "join_date": "2018-12-01", "salary": -3500, "department": "Operations", "performance_score": 73.0},
        {"employee_id": 114, "full_name": "Nina Taylor", "email": "nina.taylor@company.com", "age": 28, "join_date": "2023-03-09", "salary": 62000, "department": "Marketing", "performance_score": 84.0},
        {"employee_id": 115, "full_name": "Oscar Hughes", "email": "oscar.hughes@company.com", "age": 185, "join_date": "2020-06-27", "salary": 85000, "department": "Finance", "performance_score": 89.0},
        {"employee_id": 116, "full_name": "Paula Clark", "email": "paula.clark@company.com", "age": 33, "join_date": "2021-11-15", "salary": None, "department": "Operations", "performance_score": 81.5},
        {"employee_id": 117, "full_name": "Quinn Adams", "email": "quinn_adams_company.com", "age": 29, "join_date": "2022-08-11", "salary": 66000, "department": "Sales", "performance_score": 78.0},
        {"employee_id": 118, "full_name": "Rachel Green", "email": "rachel.green@company.com", "age": 32, "join_date": "2021-01-25", "salary": 72500, "department": "Marketing", "performance_score": 92.0},
        {"employee_id": 119, "full_name": "Sam Turner", "email": "sam.turner@company.com", "age": 36, "join_date": "2020-02-29", "salary": 79000, "department": "Engineering", "performance_score": 86.0},
        {"employee_id": 120, "full_name": "Tina Scott", "email": "tina.scott@company.com", "age": 25, "join_date": "2024-01-08", "salary": 56000, "department": "Sales", "performance_score": 15.0},
        {"employee_id": 121, "full_name": "Umar Khan", "email": "umar.khan@company.com", "age": 37, "join_date": "2019-09-14", "salary": 83000, "department": "Engineering", "performance_score": 88.0},
        {"employee_id": 122, "full_name": "Vera Lopez", "email": "vera.lopez@company.com", "age": 31, "join_date": "2022-12-07", "salary": 67500, "department": "Finance", "performance_score": 84.5},
        {"employee_id": 123, "full_name": "Will Foster", "email": "will.foster@company.com", "age": 40, "join_date": "2020-05-03", "salary": 88000, "department": "Operations", "performance_score": 87.5},
        {"employee_id": 124, "full_name": "Xena Brooks", "email": "xena.brooks@company.com", "age": 29, "join_date": "2023-04-21", "salary": 63500, "department": "Marketing", "performance_score": None},
        {"employee_id": 125, "full_name": "Yusuf Ali", "email": "yusuf.ali@company.com", "age": 34, "join_date": "2021-06-30", "salary": 75500, "department": "Engineering", "performance_score": 90.5},
        {"employee_id": 126, "full_name": "Zoe Cooper", "email": "zoe.cooper@company.com", "age": 27, "join_date": "2023-09-12", "salary": 60500, "department": "Sales", "performance_score": 81.0},
        # One more duplicate row for clearer duplicate testing
        {"employee_id": 114, "full_name": "Nina Taylor", "email": "nina.taylor@company.com", "age": 28, "join_date": "2023-03-09", "salary": 62000, "department": "Marketing", "performance_score": 84.0},
        {"employee_id": 127, "full_name": "Liam Parker", "email": "liam.parker@company.com", "age": 33, "join_date": "2022-04-17", "salary": 73000, "department": "Finance", "performance_score": 86.5},
    ]
    return pd.DataFrame(rows)


def _is_object_or_string_series(series: pd.Series) -> bool:
    """Return True if a Series holds object/string values."""
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def get_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute structural metadata and a per-column summary table for the dataset.
    """
    total_rows, total_cols = df.shape
    total_cells = total_rows * total_cols
    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2)

    numeric_cols: list[str] = []
    datetime_cols: list[str] = []
    boolean_cols: list[str] = []
    categorical_cols: list[str] = []

    column_rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            boolean_cols.append(col)
            col_category = "Boolean"
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
            col_category = "Numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(col)
            col_category = "Datetime"
        else:
            categorical_cols.append(col)
            col_category = "Text / Categorical"

        missing_cnt = int(series.isna().sum())
        non_null_cnt = int(total_rows - missing_cnt)
        missing_pct = round((missing_cnt / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        unique_cnt = int(series.nunique(dropna=True))

        non_null_vals = series.dropna()
        sample_val = str(non_null_vals.iloc[0]) if len(non_null_vals) > 0 else "—"
        if len(sample_val) > 40:
            sample_val = sample_val[:37] + "..."

        column_rows.append(
            {
                "Column": col,
                "Category": col_category,
                "Pandas Dtype": str(series.dtype),
                "Non-Null Count": non_null_cnt,
                "Missing Count": missing_cnt,
                "Missing (%)": missing_pct,
                "Unique Values": unique_cnt,
                "Sample Value": sample_val,
            }
        )

    return {
        "rows": int(total_rows),
        "columns": int(total_cols),
        "total_cells": int(total_cells),
        "memory_kb": memory_kb,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "boolean_columns": boolean_cols,
        "column_summary_df": pd.DataFrame(column_rows),
    }


def detect_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """
    Analyze missing (NaN/None) values and disguised missing string placeholders.
    """
    total_rows, total_cols = df.shape
    total_cells = max(total_rows * total_cols, 1)

    total_missing = int(df.isna().sum().sum())
    missing_pct = round((total_missing / total_cells) * 100.0, 2)
    rows_with_missing_mask = df.isna().any(axis=1)
    rows_with_missing = int(rows_with_missing_mask.sum())

    summary_rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        col_missing_pct = round((null_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0

        # Detect disguised placeholder strings like "N/A", "null", "-", "?"
        placeholder_count = 0
        if _is_object_or_string_series(series):
            non_null = series.dropna().astype(str).str.strip().str.lower()
            placeholder_count = int(non_null.isin(MISSING_PLACEHOLDERS).sum())

        if null_count == 0 and placeholder_count == 0:
            status = "Healthy"
        elif col_missing_pct <= 10.0 and placeholder_count == 0:
            status = "Minor"
        elif col_missing_pct <= 30.0:
            status = "Warning"
        else:
            status = "Critical"

        summary_rows.append(
            {
                "Column": col,
                "Missing Count": null_count,
                "Missing (%)": col_missing_pct,
                "Non-Null Count": int(total_rows - null_count),
                "Disguised Placeholders": placeholder_count,
                "Status": status,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["Missing Count", "Disguised Placeholders"], ascending=False
    ).reset_index(drop=True)

    cols_with_missing = int((summary_df["Missing Count"] > 0).sum())
    total_placeholders = int(summary_df["Disguised Placeholders"].sum())
    missing_rows_preview = df[rows_with_missing_mask].copy()

    return {
        "total_missing": total_missing,
        "missing_percentage": missing_pct,
        "rows_with_missing": rows_with_missing,
        "columns_with_missing_count": cols_with_missing,
        "total_placeholders": total_placeholders,
        "summary_df": summary_df,
        "missing_rows_preview": missing_rows_preview,
    }


def detect_duplicates(df: pd.DataFrame, subset: list[str] | None = None) -> dict[str, Any]:
    """
    Detect duplicate rows across the full dataset or a chosen column subset.
    """
    total_rows = len(df)
    valid_subset = [col for col in subset if col in df.columns] if subset else None

    dup_mask_first = df.duplicated(subset=valid_subset, keep="first")
    dup_mask_all = df.duplicated(subset=valid_subset, keep=False)

    duplicate_count = int(dup_mask_first.sum())
    total_duplicate_occurrences = int(dup_mask_all.sum())
    duplicate_pct = round((duplicate_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0

    # Group identical duplicate rows together for easy side-by-side inspection
    duplicate_rows_preview = df[dup_mask_all].copy()
    if not duplicate_rows_preview.empty:
        sort_cols = valid_subset if valid_subset else list(df.columns)
        try:
            duplicate_rows_preview = duplicate_rows_preview.sort_values(by=sort_cols, na_position="last")
        except TypeError:
            # Mixed object types inside a column can prevent direct sorting
            pass

    return {
        "duplicate_count": duplicate_count,
        "duplicate_percentage": duplicate_pct,
        "total_duplicate_occurrences": total_duplicate_occurrences,
        "unique_rows_count": int(total_rows - duplicate_count),
        "subset_columns": valid_subset or list(df.columns),
        "duplicate_rows_preview": duplicate_rows_preview,
    }


def _strip_numeric_decorations(val: str) -> str:
    """Remove currency symbols, thousands separators, and percent signs for numeric parsing."""
    cleaned = val.strip()
    for ch in ("$", "€", "£", "¥", ",", "%"):
        cleaned = cleaned.replace(ch, "")
    return cleaned.strip()


def detect_invalid_formats(df: pd.DataFrame) -> dict[str, Any]:
    """
    Identify format inconsistencies across columns:
    - Invalid email addresses
    - Unparseable date strings in date-like columns
    - Non-numeric entries inside numeric-like text columns
    - Negative values in strictly non-negative columns (e.g., age, price, salary) or age > 130
    - Leading/trailing whitespace in text columns
    """
    total_rows, total_cols = df.shape
    total_cells = max(total_rows * total_cols, 1)

    column_summaries: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []
    whitespace_rows: list[dict[str, Any]] = []
    invalid_cell_coords: set[tuple[Any, str]] = set()

    for col in df.columns:
        series = df[col]
        col_lower = col.lower()
        non_null_mask = series.notna()
        non_null_series = series[non_null_mask]

        if non_null_series.empty:
            continue

        # 1. Check leading/trailing whitespace on string/object columns
        if _is_object_or_string_series(series):
            str_vals = non_null_series.astype(str)
            ws_mask = str_vals != str_vals.str.strip()
            ws_count = int(ws_mask.sum())
            if ws_count > 0:
                whitespace_rows.append(
                    {
                        "Column": col,
                        "Whitespace Issues": ws_count,
                        "Affected (%)": round((ws_count / total_rows) * 100.0, 2),
                    }
                )

        # 2. Email format validation
        is_email_col = any(k in col_lower for k in EMAIL_NAME_KEYWORDS)
        if _is_object_or_string_series(series):
            str_vals = non_null_series.astype(str).str.strip()
            at_ratio = float(str_vals.str.contains("@", regex=False).mean())
            if is_email_col or at_ratio >= 0.30:
                valid_email = str_vals.str.match(EMAIL_REGEX)
                bad_mask = ~valid_email
                bad_vals = str_vals[bad_mask]
                if not bad_vals.empty:
                    for idx, val in bad_vals.items():
                        invalid_cell_coords.add((idx, col))
                        invalid_records.append(
                            {
                                "Row Index": str(idx),
                                "Column": col,
                                "Value": str(val),
                                "Issue": "Invalid email format",
                            }
                        )
                    column_summaries.append(
                        {
                            "Column": col,
                            "Expected Format": "Email Address",
                            "Invalid Count": int(len(bad_vals)),
                            "Invalid (%)": round((len(bad_vals) / total_rows) * 100.0, 2),
                            "Sample Invalid Values": ", ".join(map(str, bad_vals.head(3).tolist())),
                        }
                    )
                continue

        # 3. Date / Datetime validation for text columns
        is_date_col = any(k in col_lower for k in DATE_NAME_KEYWORDS)
        if _is_object_or_string_series(series) and not pd.api.types.is_datetime64_any_dtype(series):
            str_vals = non_null_series.astype(str).str.strip()
            # Avoid misclassifying plain integer IDs as dates unless the column name says date/time
            looks_like_date_str = str_vals.str.contains(r"[-/:]", regex=True)
            if is_date_col or float(looks_like_date_str.mean()) >= 0.50:
                parsed = pd.to_datetime(str_vals, errors="coerce", format="mixed")
                parse_success_ratio = float(parsed.notna().mean())
                if is_date_col or parse_success_ratio >= 0.50:
                    bad_mask = parsed.isna()
                    bad_vals = str_vals[bad_mask]
                    if not bad_vals.empty:
                        for idx, val in bad_vals.items():
                            invalid_cell_coords.add((idx, col))
                            invalid_records.append(
                                {
                                    "Row Index": str(idx),
                                    "Column": col,
                                    "Value": str(val),
                                    "Issue": "Invalid date/datetime format",
                                }
                            )
                        column_summaries.append(
                            {
                                "Column": col,
                                "Expected Format": "Date / Datetime",
                                "Invalid Count": int(len(bad_vals)),
                                "Invalid (%)": round((len(bad_vals) / total_rows) * 100.0, 2),
                                "Sample Invalid Values": ", ".join(map(str, bad_vals.head(3).tolist())),
                            }
                        )
                    continue

        # 4. Mixed numeric-in-text validation (e.g., "thirty" inside an age column)
        is_numeric_named = any(k in col_lower for k in NUMERIC_NAME_KEYWORDS)
        numeric_series_for_range: pd.Series | None = None

        if _is_object_or_string_series(series):
            str_vals = non_null_series.astype(str).map(_strip_numeric_decorations)
            coerced = pd.to_numeric(str_vals, errors="coerce")
            numeric_ratio = float(coerced.notna().mean())

            if is_numeric_named or numeric_ratio >= 0.55:
                bad_mask = coerced.isna()
                bad_vals = non_null_series[bad_mask]
                if not bad_vals.empty:
                    for idx, val in bad_vals.items():
                        invalid_cell_coords.add((idx, col))
                        invalid_records.append(
                            {
                                "Row Index": str(idx),
                                "Column": col,
                                "Value": str(val),
                                "Issue": "Non-numeric value in numeric column",
                            }
                        )
                    column_summaries.append(
                        {
                            "Column": col,
                            "Expected Format": "Numeric",
                            "Invalid Count": int(len(bad_vals)),
                            "Invalid (%)": round((len(bad_vals) / total_rows) * 100.0, 2),
                            "Sample Invalid Values": ", ".join(map(str, bad_vals.head(3).tolist())),
                        }
                    )
                numeric_series_for_range = coerced.dropna()
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_series_for_range = non_null_series.astype(float)

        # 5. Domain range checks (negative values in non-negative columns, unrealistic age > 130)
        if numeric_series_for_range is not None and not numeric_series_for_range.empty:
            is_non_neg_col = any(k in col_lower for k in NON_NEGATIVE_KEYWORDS)
            if is_non_neg_col:
                neg_mask = numeric_series_for_range < 0
                if "age" in col_lower:
                    range_mask = neg_mask | (numeric_series_for_range > 130)
                    rule_name = "Valid Age (0–130)"
                    issue_text = "Unrealistic or negative age value"
                else:
                    range_mask = neg_mask
                    rule_name = "Non-Negative Number (>= 0)"
                    issue_text = "Negative value in non-negative field"

                bad_range = numeric_series_for_range[range_mask]
                if not bad_range.empty:
                    for idx, val in bad_range.items():
                        invalid_cell_coords.add((idx, col))
                        invalid_records.append(
                            {
                                "Row Index": str(idx),
                                "Column": col,
                                "Value": str(val),
                                "Issue": issue_text,
                            }
                        )
                    column_summaries.append(
                        {
                            "Column": col,
                            "Expected Format": rule_name,
                            "Invalid Count": int(len(bad_range)),
                            "Invalid (%)": round((len(bad_range) / total_rows) * 100.0, 2),
                            "Sample Invalid Values": ", ".join(map(str, bad_range.head(3).tolist())),
                        }
                    )

    total_invalid_cells = len(invalid_cell_coords)
    invalid_pct = round((total_invalid_cells / total_cells) * 100.0, 2)

    summary_df = (
        pd.DataFrame(column_summaries)
        .sort_values(by="Invalid Count", ascending=False)
        .reset_index(drop=True)
        if column_summaries
        else pd.DataFrame(
            columns=["Column", "Expected Format", "Invalid Count", "Invalid (%)", "Sample Invalid Values"]
        )
    )
    records_df = (
        pd.DataFrame(invalid_records)
        if invalid_records
        else pd.DataFrame(columns=["Row Index", "Column", "Value", "Issue"])
    )
    whitespace_df = (
        pd.DataFrame(whitespace_rows)
        if whitespace_rows
        else pd.DataFrame(columns=["Column", "Whitespace Issues", "Affected (%)"])
    )

    columns_affected = int(summary_df["Column"].nunique()) if not summary_df.empty else 0

    return {
        "total_invalid_cells": total_invalid_cells,
        "invalid_percentage": invalid_pct,
        "columns_affected": columns_affected,
        "summary_df": summary_df,
        "invalid_records_df": records_df,
        "whitespace_df": whitespace_df,
    }


def detect_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """
    Detect numerical outliers across numeric columns using either IQR or Z-score.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.
    method : str
        'iqr' (1.5 * IQR fences) or 'zscore' (|z| > z_threshold).
    z_threshold : float
        Threshold used when method == 'zscore'.
    """
    method_clean = method.lower().strip()
    numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
    ]

    summary_rows: list[dict[str, Any]] = []
    outlier_row_indices: set[Any] = set()
    total_outlier_cells = 0
    total_numeric_cells = 0

    for col in numeric_cols:
        series = df[col].dropna().astype(float)
        if series.empty:
            continue

        total_numeric_cells += len(series)
        q1 = float(series.quantile(0.25))
        median = float(series.median())
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1

        if method_clean == "zscore":
            mean = float(series.mean())
            std = float(series.std(ddof=0))
            if std == 0 or np.isnan(std):
                outlier_mask = pd.Series(False, index=series.index)
                lower_bound, upper_bound = mean, mean
            else:
                z_scores = (series - mean) / std
                outlier_mask = z_scores.abs() > z_threshold
                lower_bound = mean - z_threshold * std
                upper_bound = mean + z_threshold * std
        else:
            # Default: Interquartile Range (IQR) method
            if iqr == 0:
                outlier_mask = pd.Series(False, index=series.index)
                lower_bound, upper_bound = q1, q3
            else:
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outlier_mask = (series < lower_bound) | (series > upper_bound)

        outliers = series[outlier_mask]
        outlier_count = int(len(outliers))
        outlier_pct = round((outlier_count / len(series)) * 100.0, 2) if len(series) > 0 else 0.0

        total_outlier_cells += outlier_count
        outlier_row_indices.update(outliers.index.tolist())

        sample_vals = ", ".join(f"{v:g}" for v in outliers.head(4).tolist()) if outlier_count > 0 else "None"

        summary_rows.append(
            {
                "Column": col,
                "Q1": round(q1, 2),
                "Median": round(median, 2),
                "Q3": round(q3, 2),
                "Lower Bound": round(lower_bound, 2),
                "Upper Bound": round(upper_bound, 2),
                "Min": round(float(series.min()), 2),
                "Max": round(float(series.max()), 2),
                "Outlier Count": outlier_count,
                "Outlier (%)": outlier_pct,
                "Sample Outliers": sample_vals,
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(by="Outlier Count", ascending=False)
        .reset_index(drop=True)
        if summary_rows
        else pd.DataFrame(
            columns=[
                "Column",
                "Q1",
                "Median",
                "Q3",
                "Lower Bound",
                "Upper Bound",
                "Min",
                "Max",
                "Outlier Count",
                "Outlier (%)",
                "Sample Outliers",
            ]
        )
    )

    outlier_pct_total = (
        round((total_outlier_cells / total_numeric_cells) * 100.0, 2)
        if total_numeric_cells > 0
        else 0.0
    )

    sorted_indices = [idx for idx in df.index if idx in outlier_row_indices]
    outlier_rows_preview = df.loc[sorted_indices].copy() if sorted_indices else df.iloc[0:0].copy()

    return {
        "method": "Z-Score" if method_clean == "zscore" else "IQR",
        "numeric_columns": numeric_cols,
        "total_numeric_cells": total_numeric_cells,
        "total_outlier_cells": total_outlier_cells,
        "outlier_percentage": outlier_pct_total,
        "rows_with_outliers": len(outlier_row_indices),
        "summary_df": summary_df,
        "outlier_rows_preview": outlier_rows_preview,
    }


def calculate_quality_score(
    df: pd.DataFrame,
    missing_info: dict[str, Any] | None = None,
    duplicate_info: dict[str, Any] | None = None,
    format_info: dict[str, Any] | None = None,
    outlier_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Calculate an overall Data Quality Score out of 100 using four weighted dimensions:
    - Completeness (30%): Absence of missing values.
    - Uniqueness   (25%): Absence of duplicate rows.
    - Validity     (25%): Adherence to expected formats and value ranges.
    - Consistency  (20%): Stability of numerical values (low outlier rate).
    """
    missing_info = missing_info or detect_missing_values(df)
    duplicate_info = duplicate_info or detect_duplicates(df)
    format_info = format_info or detect_invalid_formats(df)
    outlier_info = outlier_info or detect_outliers(df)

    total_rows = max(len(df), 1)
    total_cells = max(df.shape[0] * df.shape[1], 1)
    total_numeric_cells = outlier_info["total_numeric_cells"]

    completeness = max(0.0, min(100.0, 100.0 * (1.0 - missing_info["total_missing"] / total_cells)))
    uniqueness = max(0.0, min(100.0, 100.0 * (1.0 - duplicate_info["duplicate_count"] / total_rows)))
    validity = max(0.0, min(100.0, 100.0 * (1.0 - format_info["total_invalid_cells"] / total_cells)))

    if total_numeric_cells > 0:
        consistency = max(
            0.0,
            min(100.0, 100.0 * (1.0 - outlier_info["total_outlier_cells"] / total_numeric_cells)),
        )
    else:
        consistency = 100.0

    overall_score = round(
        0.30 * completeness + 0.25 * uniqueness + 0.25 * validity + 0.20 * consistency,
        1,
    )
    overall_score = max(0.0, min(100.0, overall_score))

    if overall_score >= 95:
        grade, status, color = "A+", "Excellent", "#10B981"
    elif overall_score >= 90:
        grade, status, color = "A", "Very Good", "#22C55E"
    elif overall_score >= 80:
        grade, status, color = "B", "Good", "#3B82F6"
    elif overall_score >= 70:
        grade, status, color = "C", "Fair", "#F59E0B"
    elif overall_score >= 60:
        grade, status, color = "D", "Needs Attention", "#F97316"
    else:
        grade, status, color = "F", "Critical", "#EF4444"

    return {
        "overall_score": overall_score,
        "grade": grade,
        "status": status,
        "color": color,
        "dimensions": {
            "Completeness": round(completeness, 1),
            "Uniqueness": round(uniqueness, 1),
            "Validity": round(validity, 1),
            "Consistency": round(consistency, 1),
        },
        "weights": {
            "Completeness": 0.30,
            "Uniqueness": 0.25,
            "Validity": 0.25,
            "Consistency": 0.20,
        },
    }


def run_full_analysis(
    df: pd.DataFrame,
    outlier_method: str = "iqr",
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """
    Execute the complete diagnostic pipeline on a DataFrame and return all results.
    """
    overview = get_dataset_overview(df)
    missing = detect_missing_values(df)
    duplicates = detect_duplicates(df)
    formats = detect_invalid_formats(df)
    outliers = detect_outliers(df, method=outlier_method, z_threshold=z_threshold)
    quality_score = calculate_quality_score(
        df,
        missing_info=missing,
        duplicate_info=duplicates,
        format_info=formats,
        outlier_info=outliers,
    )

    return {
        "overview": overview,
        "missing": missing,
        "duplicates": duplicates,
        "formats": formats,
        "outliers": outliers,
        "quality_score": quality_score,
    }
