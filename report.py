"""
report.py
---------
Diagnostic report generator for Data Doctor – Intelligent Dataset Quality Analyzer.

Builds actionable recommendations and exports comprehensive quality reports in:
1. Markdown (.md) format for documentation, GitHub, and developer workflows.
2. Styled self-contained HTML (.html) format for sharing or printing to PDF.
"""

from __future__ import annotations

from datetime import datetime
import html
from typing import Any

import pandas as pd


def build_recommendations(analysis: dict[str, Any]) -> list[str]:
    """
    Generate plain-English, actionable recommendations based on diagnostic findings.
    """
    recommendations: list[str] = []

    missing = analysis["missing"]
    duplicates = analysis["duplicates"]
    formats = analysis["formats"]
    outliers = analysis["outliers"]
    score = analysis["quality_score"]["overall_score"]

    if missing["total_missing"] > 0:
        recommendations.append(
            f"Fill or drop {missing['total_missing']} missing cell(s) across "
            f"{missing['columns_with_missing_count']} column(s) (e.g., use median for skewed numeric fields "
            "and mode for categorical fields)."
        )

    if missing.get("total_placeholders", 0) > 0:
        recommendations.append(
            f"Convert {missing['total_placeholders']} disguised missing placeholder string(s) "
            "(such as 'N/A', 'null', or '-') into true missing values before imputation."
        )

    if duplicates["duplicate_count"] > 0:
        recommendations.append(
            f"Remove {duplicates['duplicate_count']} duplicate row(s) "
            f"({duplicates['duplicate_percentage']}% of rows) to prevent inflated counts and biased analytics."
        )

    if formats["total_invalid_cells"] > 0:
        affected_cols = formats["summary_df"]["Column"].unique().tolist()
        recommendations.append(
            f"Standardize or correct {formats['total_invalid_cells']} invalid format value(s) "
            f"in column(s): {', '.join(map(str, affected_cols))}."
        )

    if not formats["whitespace_df"].empty:
        ws_cols = formats["whitespace_df"]["Column"].tolist()
        recommendations.append(
            f"Trim leading/trailing whitespace in column(s): {', '.join(map(str, ws_cols))} "
            "to avoid duplicate categories and failed joins."
        )

    if outliers["total_outlier_cells"] > 0:
        outlier_cols = outliers["summary_df"].loc[
            outliers["summary_df"]["Outlier Count"] > 0, "Column"
        ].tolist()
        recommendations.append(
            f"Review {outliers['total_outlier_cells']} numerical outlier(s) detected via {outliers['method']} "
            f"in column(s): {', '.join(map(str, outlier_cols))} to verify whether they are data-entry errors or valid extremes."
        )

    if not recommendations:
        recommendations.append(
            f"Great work! Your dataset scored {score}/100 with no major missing values, duplicates, "
            "format errors, or numerical outliers detected."
        )

    return recommendations


def _df_to_markdown_table(df: pd.DataFrame, max_rows: int = 25) -> str:
    """Convert a DataFrame into a clean GitHub-flavored Markdown table."""
    if df is None or df.empty:
        return "_No issues detected._"

    subset = df.head(max_rows)
    headers = [str(c) for c in subset.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in subset.iterrows():
        cells = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in subset.columns]
        lines.append("| " + " | ".join(cells) + " |")

    if len(df) > max_rows:
        lines.append(f"\n_Showing top {max_rows} of {len(df)} rows._")

    return "\n".join(lines)


def generate_markdown_report(
    dataset_name: str,
    analysis: dict[str, Any],
    cleaned_analysis: dict[str, Any] | None = None,
    cleaning_logs: list[dict[str, Any]] | None = None,
) -> str:
    """
    Generate a complete Data Quality Report in Markdown (.md) format.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    overview = analysis["overview"]
    missing = analysis["missing"]
    duplicates = analysis["duplicates"]
    formats = analysis["formats"]
    outliers = analysis["outliers"]
    qscore = analysis["quality_score"]
    recommendations = build_recommendations(analysis)

    lines: list[str] = [
        "# 🩺 Data Doctor – Dataset Quality Report",
        "",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Generated At:** {timestamp}",
        f"- **Overall Data Quality Score:** **{qscore['overall_score']} / 100** (Grade: **{qscore['grade']}** — {qscore['status']})",
        "",
        "---",
        "",
        "## 1. Dataset Overview",
        "",
        f"- **Total Rows:** {overview['rows']:,}",
        f"- **Total Columns:** {overview['columns']:,}",
        f"- **Total Cells:** {overview['total_cells']:,}",
        f"- **Memory Usage:** {overview['memory_kb']} KB",
        f"- **Numeric Columns ({len(overview['numeric_columns'])}):** {', '.join(overview['numeric_columns']) or 'None'}",
        f"- **Text / Categorical Columns ({len(overview['categorical_columns'])}):** {', '.join(overview['categorical_columns']) or 'None'}",
        "",
        "## 2. Quality Score Breakdown",
        "",
        "| Dimension | Score (out of 100) | Weight |",
        "| --- | --- | --- |",
    ]

    for dim, val in qscore["dimensions"].items():
        weight_pct = int(qscore["weights"][dim] * 100)
        lines.append(f"| {dim} | {val} | {weight_pct}% |")

    lines.extend(
        [
            "",
            "## 3. Recommended Actions",
            "",
            *[f"- {rec}" for rec in recommendations],
            "",
            "## 4. Missing Values Analysis",
            "",
            f"- **Total Missing Cells:** {missing['total_missing']:,} ({missing['missing_percentage']}%)",
            f"- **Rows Containing Missing Values:** {missing['rows_with_missing']:,}",
            f"- **Disguised Missing Placeholders:** {missing.get('total_placeholders', 0):,}",
            "",
            _df_to_markdown_table(missing["summary_df"]),
            "",
            "## 5. Duplicate Rows Analysis",
            "",
            f"- **Duplicate Rows Found:** {duplicates['duplicate_count']:,} ({duplicates['duplicate_percentage']}%)",
            f"- **Unique Rows:** {duplicates['unique_rows_count']:,}",
            "",
            "## 6. Invalid Data Formats",
            "",
            f"- **Invalid Format Cells:** {formats['total_invalid_cells']:,} ({formats['invalid_percentage']}%)",
            f"- **Columns Affected:** {formats['columns_affected']}",
            "",
            _df_to_markdown_table(formats["summary_df"]),
            "",
            "## 7. Numerical Outliers Analysis",
            "",
            f"- **Detection Method:** {outliers['method']}",
            f"- **Total Outlier Values:** {outliers['total_outlier_cells']:,} ({outliers['outlier_percentage']}%)",
            f"- **Rows Containing Outliers:** {outliers['rows_with_outliers']:,}",
            "",
            _df_to_markdown_table(outliers["summary_df"]),
        ]
    )

    if cleaned_analysis is not None:
        after_score = cleaned_analysis["quality_score"]
        after_overview = cleaned_analysis["overview"]
        delta = round(after_score["overall_score"] - qscore["overall_score"], 1)
        sign = "+" if delta >= 0 else ""

        lines.extend(
            [
                "",
                "---",
                "",
                "## 8. Post-Cleaning Summary",
                "",
                f"- **Score Before Cleaning:** {qscore['overall_score']} / 100 ({qscore['grade']})",
                f"- **Score After Cleaning:** **{after_score['overall_score']} / 100 ({after_score['grade']})** ({sign}{delta} pts)",
                f"- **Final Dimensions:** {after_overview['rows']:,} rows × {after_overview['columns']:,} columns",
                "",
            ]
        )

        if cleaning_logs:
            lines.append("### Applied Cleaning Steps")
            lines.append("")
            for item in cleaning_logs:
                lines.append(f"- **{item['action']}:** {item['details']}")

    lines.append("")
    return "\n".join(lines)


def _df_to_html_table(df: pd.DataFrame, max_rows: int = 25) -> str:
    """Render a DataFrame as a clean, escaped HTML table."""
    if df is None or df.empty:
        return '<p class="empty-msg">No issues detected in this category.</p>'

    subset = df.head(max_rows)
    ths = "".join(f"<th>{html.escape(str(col))}</th>" for col in subset.columns)
    body_rows: list[str] = []
    for _, row in subset.iterrows():
        tds = "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in subset.columns)
        body_rows.append(f"<tr>{tds}</tr>")

    note = (
        f'<p class="table-note">Showing top {max_rows} of {len(df)} rows.</p>'
        if len(df) > max_rows
        else ""
    )
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>{note}"


def generate_html_report(
    dataset_name: str,
    analysis: dict[str, Any],
    cleaned_analysis: dict[str, Any] | None = None,
    cleaning_logs: list[dict[str, Any]] | None = None,
) -> str:
    """
    Generate a styled, standalone HTML Data Quality Report suitable for viewing or printing to PDF.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    overview = analysis["overview"]
    missing = analysis["missing"]
    duplicates = analysis["duplicates"]
    formats = analysis["formats"]
    outliers = analysis["outliers"]
    qscore = analysis["quality_score"]
    recommendations = build_recommendations(analysis)

    safe_name = html.escape(dataset_name)
    score_color = qscore["color"]

    dim_cards = ""
    for dim, val in qscore["dimensions"].items():
        weight_pct = int(qscore["weights"][dim] * 100)
        dim_cards += f"""
        <div class="dim-card">
            <div class="dim-header">
                <span>{html.escape(dim)} <small>({weight_pct}%)</small></span>
                <strong>{val}/100</strong>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width: {val}%; background: {score_color};"></div>
            </div>
        </div>
        """

    rec_items = "".join(f"<li>{html.escape(rec)}</li>" for rec in recommendations)

    cleaning_html = ""
    if cleaned_analysis is not None:
        after_score = cleaned_analysis["quality_score"]
        after_overview = cleaned_analysis["overview"]
        delta = round(after_score["overall_score"] - qscore["overall_score"], 1)
        sign = "+" if delta >= 0 else ""
        logs_html = ""
        if cleaning_logs:
            logs_html = "<ul>" + "".join(
                f"<li><strong>{html.escape(item['action'])}:</strong> {html.escape(item['details'])}</li>"
                for item in cleaning_logs
            ) + "</ul>"
        cleaning_html = f"""
        <section class="card">
            <h2>7. Post-Cleaning Summary</h2>
            <div class="kpi-grid">
                <div class="kpi"><span class="label">Score Before</span><span class="val">{qscore['overall_score']}/100</span></div>
                <div class="kpi"><span class="label">Score After</span><span class="val" style="color: {after_score['color']};">{after_score['overall_score']}/100 ({sign}{delta})</span></div>
                <div class="kpi"><span class="label">Final Rows</span><span class="val">{after_overview['rows']:,}</span></div>
                <div class="kpi"><span class="label">Final Columns</span><span class="val">{after_overview['columns']:,}</span></div>
            </div>
            {logs_html}
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Data Doctor Report – {safe_name}</title>
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background: #f8fafc;
        color: #1e293b;
        margin: 0;
        padding: 32px 16px;
        line-height: 1.55;
    }}
    .container {{ max-width: 980px; margin: 0 auto; }}
    .hero {{
        background: linear-gradient(135deg, #0f172a, #1e3a8a);
        color: #ffffff;
        padding: 28px 32px;
        border-radius: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 20px;
        margin-bottom: 24px;
    }}
    .hero h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
    .hero p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
    .score-badge {{
        background: rgba(255, 255, 255, 0.12);
        border: 2px solid {score_color};
        padding: 14px 22px;
        border-radius: 14px;
        text-align: center;
        min-width: 150px;
    }}
    .score-num {{ font-size: 32px; font-weight: 800; color: #ffffff; }}
    .score-grade {{ font-size: 13px; color: #e2e8f0; margin-top: 2px; }}
    .card {{
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px 24px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }}
    h2 {{ margin-top: 0; font-size: 18px; color: #0f172a; border-bottom: 1px solid #f1f5f9; padding-bottom: 8px; }}
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 12px;
        margin-bottom: 14px;
    }}
    .kpi {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 14px;
    }}
    .kpi .label {{ display: block; font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .kpi .val {{ display: block; font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 2px; }}
    .dim-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 14px;
    }}
    .dim-card {{ background: #f8fafc; border-radius: 10px; padding: 12px 14px; border: 1px solid #e2e8f0; }}
    .dim-header {{ display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 8px; }}
    .progress-track {{ background: #e2e8f0; height: 8px; border-radius: 999px; overflow: hidden; }}
    .progress-fill {{ height: 100%; border-radius: 999px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
    th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
    .empty-msg {{ color: #16a34a; font-weight: 500; }}
    .table-note {{ font-size: 12px; color: #64748b; margin-top: 6px; }}
    ul {{ padding-left: 20px; margin: 8px 0; }}
    li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="container">
    <div class="hero">
        <div>
            <h1>Data Doctor – Diagnostic Quality Report</h1>
            <p>Dataset: <strong>{safe_name}</strong> &bull; Generated: {html.escape(timestamp)}</p>
        </div>
        <div class="score-badge">
            <div class="score-num">{qscore['overall_score']}/100</div>
            <div class="score-grade">Grade {html.escape(qscore['grade'])} &bull; {html.escape(qscore['status'])}</div>
        </div>
    </div>

    <section class="card">
        <h2>1. Dataset Overview &amp; Quality Dimensions</h2>
        <div class="kpi-grid">
            <div class="kpi"><span class="label">Rows</span><span class="val">{overview['rows']:,}</span></div>
            <div class="kpi"><span class="label">Columns</span><span class="val">{overview['columns']:,}</span></div>
            <div class="kpi"><span class="label">Missing Cells</span><span class="val">{missing['total_missing']:,} ({missing['missing_percentage']}%)</span></div>
            <div class="kpi"><span class="label">Duplicate Rows</span><span class="val">{duplicates['duplicate_count']:,} ({duplicates['duplicate_percentage']}%)</span></div>
            <div class="kpi"><span class="label">Invalid Formats</span><span class="val">{formats['total_invalid_cells']:,}</span></div>
            <div class="kpi"><span class="label">Outliers ({html.escape(outliers['method'])})</span><span class="val">{outliers['total_outlier_cells']:,}</span></div>
        </div>
        <div class="dim-grid">{dim_cards}</div>
    </section>

    <section class="card">
        <h2>2. Recommended Actions</h2>
        <ul>{rec_items}</ul>
    </section>

    <section class="card">
        <h2>3. Missing Values Breakdown</h2>
        {_df_to_html_table(missing['summary_df'])}
    </section>

    <section class="card">
        <h2>4. Duplicate Rows Summary</h2>
        <p>Detected <strong>{duplicates['duplicate_count']:,}</strong> duplicate row(s) ({duplicates['duplicate_percentage']}% of rows), leaving <strong>{duplicates['unique_rows_count']:,}</strong> unique row(s).</p>
        {_df_to_html_table(duplicates['duplicate_rows_preview'])}
    </section>

    <section class="card">
        <h2>5. Invalid Data Formats</h2>
        {_df_to_html_table(formats['summary_df'])}
    </section>

    <section class="card">
        <h2>6. Numerical Outliers ({html.escape(outliers['method'])})</h2>
        {_df_to_html_table(outliers['summary_df'])}
    </section>

    {cleaning_html}
</div>
</body>
</html>"""
