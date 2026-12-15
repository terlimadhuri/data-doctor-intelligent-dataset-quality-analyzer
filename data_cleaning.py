"""
data_cleaning.py
----------------
Data cleaning and export utilities for Data Doctor – Intelligent Dataset Quality Analyzer.

Provides modular, non-destructive cleaning functions (always returning a fresh
copy of the DataFrame along with structured action logs) plus CSV and Excel
in-memory export helpers.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

from data_analysis import MISSING_PLACEHOLDERS


def trim_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Strip leading and trailing whitespace from all text/object columns.
    """
    cleaned = df.copy()
    cells_trimmed = 0
    affected_cols: list[str] = []

    for col in cleaned.columns:
        series = cleaned[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null_mask = series.notna()
            original_vals = series[non_null_mask].astype(str)
            stripped_vals = original_vals.str.strip()
            diff_count = int((original_vals != stripped_vals).sum())
            if diff_count > 0:
                cleaned.loc[non_null_mask, col] = stripped_vals
                cells_trimmed += diff_count
                affected_cols.append(col)

    return cleaned, {
        "action": "Trim Whitespace",
        "cells_affected": cells_trimmed,
        "rows_removed": 0,
        "columns_removed": 0,
        "details": (
            f"Trimmed extra spaces in {cells_trimmed} cell(s) across {len(affected_cols)} column(s)."
            if cells_trimmed > 0
            else "No leading/trailing whitespace found."
        ),
    }


def standardize_missing_placeholders(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Convert common disguised missing tokens (e.g., 'N/A', 'null', '-', '?') into proper NaN.
    """
    cleaned = df.copy()
    converted_count = 0
    affected_cols: list[str] = []

    for col in cleaned.columns:
        series = cleaned[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null_mask = series.notna()
            normalized = series[non_null_mask].astype(str).str.strip().str.lower()
            placeholder_mask = normalized.isin(MISSING_PLACEHOLDERS)
            count = int(placeholder_mask.sum())
            if count > 0:
                target_indices = normalized[placeholder_mask].index
                cleaned.loc[target_indices, col] = np.nan
                converted_count += count
                affected_cols.append(col)

    return cleaned, {
        "action": "Standardize Missing Placeholders",
        "cells_affected": converted_count,
        "rows_removed": 0,
        "columns_removed": 0,
        "details": (
            f"Converted {converted_count} disguised placeholder(s) to NaN in {len(affected_cols)} column(s)."
            if converted_count > 0
            else "No disguised missing placeholders found."
        ),
    }


def remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str | bool = "first",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Remove duplicate rows from the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    subset : list[str] | None
        Optional column subset to evaluate duplicates on. None checks all columns.
    keep : 'first', 'last', or False
        Which duplicate row to retain (False drops all duplicate occurrences).
    """
    rows_before = len(df)
    valid_subset = [c for c in subset if c in df.columns] if subset else None
    cleaned = df.drop_duplicates(subset=valid_subset, keep=keep).reset_index(drop=True)
    rows_after = len(cleaned)
    rows_removed = rows_before - rows_after

    scope_label = f"columns ({', '.join(valid_subset)})" if valid_subset else "all columns"
    keep_label = "none (dropped all copies)" if keep is False else f"'{keep}' occurrence"

    return cleaned, {
        "action": "Remove Duplicates",
        "cells_affected": rows_removed * df.shape[1],
        "rows_removed": rows_removed,
        "columns_removed": 0,
        "details": (
            f"Removed {rows_removed} duplicate row(s) based on {scope_label} (kept {keep_label})."
            if rows_removed > 0
            else f"No duplicate rows found across {scope_label}."
        ),
    }


def _coerce_custom_value(series: pd.Series, custom_value: Any) -> Any:
    """Attempt to convert a custom fill string to match a numeric/boolean column dtype."""
    if pd.api.types.is_bool_dtype(series) and isinstance(custom_value, str):
        lowered = custom_value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
    if pd.api.types.is_numeric_dtype(series) and isinstance(custom_value, str):
        try:
            num = float(custom_value)
            return int(num) if num.is_integer() and pd.api.types.is_integer_dtype(series) else num
        except ValueError:
            return custom_value
    return custom_value


def clean_missing_values(
    df: pd.DataFrame,
    strategy: str = "auto",
    columns: list[str] | None = None,
    custom_value: Any = None,
    drop_col_threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Handle missing values using the chosen strategy.

    Supported strategies:
    - 'auto'         : Median for numeric columns, Mode (or 'Unknown') for text/categorical.
    - 'drop_rows'    : Drop rows with missing values in target columns.
    - 'drop_columns' : Drop columns whose missing fraction >= drop_col_threshold.
    - 'mean'         : Fill numeric target columns with column mean.
    - 'median'       : Fill numeric target columns with column median.
    - 'mode'         : Fill target columns with most frequent value.
    - 'zero'         : Fill numeric target columns with 0.
    - 'ffill'        : Forward-fill missing values.
    - 'bfill'        : Backward-fill missing values.
    - 'custom'       : Fill target columns with custom_value.
    """
    cleaned = df.copy()
    strategy_clean = strategy.lower().strip()
    target_cols = [c for c in columns if c in cleaned.columns] if columns else list(cleaned.columns)

    rows_before, cols_before = cleaned.shape
    missing_before = int(cleaned.isna().sum().sum())

    if strategy_clean == "drop_rows":
        cleaned = cleaned.dropna(subset=target_cols).reset_index(drop=True)
        rows_removed = rows_before - len(cleaned)
        return cleaned, {
            "action": "Drop Rows with Missing Values",
            "cells_affected": missing_before - int(cleaned.isna().sum().sum()),
            "rows_removed": rows_removed,
            "columns_removed": 0,
            "details": f"Dropped {rows_removed} row(s) containing missing values.",
        }

    if strategy_clean == "drop_columns":
        cols_to_drop = [
            col
            for col in target_cols
            if len(cleaned) > 0 and (cleaned[col].isna().sum() / len(cleaned)) >= drop_col_threshold
        ]
        cleaned = cleaned.drop(columns=cols_to_drop)
        cols_removed = cols_before - cleaned.shape[1]
        return cleaned, {
            "action": "Drop High-Missing Columns",
            "cells_affected": missing_before - int(cleaned.isna().sum().sum()),
            "rows_removed": 0,
            "columns_removed": cols_removed,
            "details": (
                f"Dropped {cols_removed} column(s) with >= {int(drop_col_threshold * 100)}% missing: {', '.join(cols_to_drop)}."
                if cols_removed > 0
                else f"No columns exceeded the {int(drop_col_threshold * 100)}% missing threshold."
            ),
        }

    filled_cols: list[str] = []

    for col in target_cols:
        series = cleaned[col]
        if int(series.isna().sum()) == 0:
            continue

        is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

        if strategy_clean == "auto":
            if is_num:
                fill_val = series.median()
                if pd.notna(fill_val):
                    if pd.api.types.is_integer_dtype(series) and float(fill_val).is_integer():
                        fill_val = int(fill_val)
                    elif pd.api.types.is_integer_dtype(series):
                        cleaned[col] = series.astype(float)
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    filled_cols.append(col)
            else:
                mode_vals = series.mode(dropna=True)
                fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
                cleaned[col] = series.fillna(fill_val)
                filled_cols.append(col)

        elif strategy_clean == "mean":
            if is_num:
                fill_val = series.mean()
                if pd.notna(fill_val):
                    if pd.api.types.is_integer_dtype(series):
                        cleaned[col] = series.astype(float)
                    cleaned[col] = cleaned[col].fillna(round(float(fill_val), 2))
                    filled_cols.append(col)

        elif strategy_clean == "median":
            if is_num:
                fill_val = series.median()
                if pd.notna(fill_val):
                    if pd.api.types.is_integer_dtype(series) and not float(fill_val).is_integer():
                        cleaned[col] = series.astype(float)
                    elif pd.api.types.is_integer_dtype(series):
                        fill_val = int(fill_val)
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    filled_cols.append(col)

        elif strategy_clean == "mode":
            mode_vals = series.mode(dropna=True)
            if not mode_vals.empty:
                cleaned[col] = series.fillna(mode_vals.iloc[0])
                filled_cols.append(col)

        elif strategy_clean == "zero":
            if is_num:
                cleaned[col] = series.fillna(0)
                filled_cols.append(col)

        elif strategy_clean == "ffill":
            cleaned[col] = series.ffill()
            filled_cols.append(col)

        elif strategy_clean == "bfill":
            cleaned[col] = series.bfill()
            filled_cols.append(col)

        elif strategy_clean == "custom":
            if custom_value is not None and custom_value != "":
                coerced = _coerce_custom_value(series, custom_value)
                try:
                    cleaned[col] = series.fillna(coerced)
                    filled_cols.append(col)
                except (TypeError, ValueError):
                    # Fall back to object dtype if user fills a numeric column with a text label
                    cleaned[col] = series.astype(object).fillna(custom_value)
                    filled_cols.append(col)

    missing_after = int(cleaned.isna().sum().sum())
    cells_filled = max(0, missing_before - missing_after)

    return cleaned, {
        "action": f"Handle Missing Values ({strategy_clean})",
        "cells_affected": cells_filled,
        "rows_removed": 0,
        "columns_removed": 0,
        "details": (
            f"Filled {cells_filled} missing cell(s) across {len(filled_cols)} column(s) using '{strategy_clean}'."
            if cells_filled > 0
            else f"No missing values were modified using '{strategy_clean}'."
        ),
    }


def apply_cleaning_pipeline(
    df: pd.DataFrame,
    trim_ws: bool = False,
    convert_placeholders: bool = False,
    remove_dups: bool = True,
    dup_keep: str | bool = "first",
    dup_subset: list[str] | None = None,
    missing_strategy: str | None = "auto",
    missing_columns: list[str] | None = None,
    custom_fill_value: Any = None,
    drop_col_threshold: float = 0.5,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Execute a configurable multi-step cleaning workflow and collect action logs.
    """
    cleaned = df.copy()
    logs: list[dict[str, Any]] = []

    if trim_ws:
        cleaned, log = trim_whitespace(cleaned)
        logs.append(log)

    if convert_placeholders:
        cleaned, log = standardize_missing_placeholders(cleaned)
        logs.append(log)

    if remove_dups:
        cleaned, log = remove_duplicates(cleaned, subset=dup_subset, keep=dup_keep)
        logs.append(log)

    if missing_strategy and missing_strategy != "none":
        cleaned, log = clean_missing_values(
            cleaned,
            strategy=missing_strategy,
            columns=missing_columns,
            custom_value=custom_fill_value,
            drop_col_threshold=drop_col_threshold,
        )
        logs.append(log)

    return cleaned, logs


def export_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Serialize a DataFrame to UTF-8 (with BOM) CSV bytes for clean Excel compatibility.
    """
    return df.to_csv(index=False).encode("utf-8-sig")


def export_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Cleaned_Data") -> bytes:
    """
    Serialize a DataFrame to an in-memory .xlsx workbook with auto-fitted column widths.
    """
    output = io.BytesIO()
    safe_sheet = (sheet_name or "Cleaned_Data")[:31]

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=safe_sheet)
        worksheet = writer.sheets[safe_sheet]

        # Auto-adjust column widths for readability (safe across pandas StringDtype/NaN)
        for idx, col in enumerate(df.columns, start=1):
            col_letter = worksheet.cell(row=1, column=idx).column_letter
            max_data_len = (
                max((len(str(v)) for v in df[col].dropna()), default=0)
                if not df.empty
                else 0
            )
            best_width = min(max(len(str(col)), int(max_data_len)) + 4, 48)
            worksheet.column_dimensions[col_letter].width = best_width

    output.seek(0)
    return output.getvalue()
