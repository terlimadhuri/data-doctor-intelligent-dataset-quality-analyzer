"""
app.py
------
Streamlit dashboard UI for Data Doctor – Intelligent Dataset Quality Analyzer.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_analysis import (
    detect_duplicates,
    generate_sample_dataset,
    get_excel_sheet_names,
    load_dataset,
    run_full_analysis,
)
from data_cleaning import (
    apply_cleaning_pipeline,
    export_to_csv_bytes,
    export_to_excel_bytes,
)
from report import (
    build_recommendations,
    generate_html_report,
    generate_markdown_report,
)

# ---------------------------------------------------------------------------
# Page Configuration & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Doctor – Intelligent Dataset Quality Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        color: #dbeafe;
        font-size: 0.98rem;
    }
    .step-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.25rem;
        height: 100%;
    }
    .step-card h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
    }
    .step-card p {
        margin: 0;
        color: #475569;
        font-size: 0.92rem;
    }
    .score-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        color: #ffffff;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Helpers
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    defaults = {
        "source_key": None,
        "dataset_name": None,
        "original_df": None,
        "working_df": None,
        "cleaning_logs": [],
        "is_cleaned": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _set_active_dataset(df: pd.DataFrame, name: str, source_key: str) -> None:
    """Store a newly loaded dataset and reset any previous cleaning state."""
    st.session_state["source_key"] = source_key
    st.session_state["dataset_name"] = name
    st.session_state["original_df"] = df.copy()
    st.session_state["working_df"] = df.copy()
    st.session_state["cleaning_logs"] = []
    st.session_state["is_cleaned"] = False


def _arrow_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert mixed-type object columns to strings so PyArrow/Streamlit renders cleanly."""
    safe = df.copy()
    for col in safe.columns:
        if pd.api.types.is_object_dtype(safe[col]):
            safe[col] = safe[col].where(safe[col].isna(), safe[col].astype(str))
    return safe


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_quality_gauge(score: float, status: str, color: str) -> go.Figure:
    """Create a 0-100 speedometer gauge chart for the overall data quality score."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 34, "weight": "bold"}},
            title={"text": f"Health Status: {status}", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 60], "color": "#fee2e2"},
                    {"range": [60, 80], "color": "#fef3c7"},
                    {"range": [80, 90], "color": "#dbeafe"},
                    {"range": [90, 100], "color": "#dcfce7"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=55, b=15))
    return fig


def build_dimension_bar_chart(dimensions: dict[str, float]) -> go.Figure:
    """Create a horizontal bar chart comparing the four quality score dimensions."""
    dim_df = pd.DataFrame(
        {
            "Dimension": list(dimensions.keys()),
            "Score": list(dimensions.values()),
        }
    )
    fig = px.bar(
        dim_df,
        x="Score",
        y="Dimension",
        orientation="h",
        text="Score",
        range_x=[0, 105],
        color="Score",
        color_continuous_scale=["#ef4444", "#f59e0b", "#3b82f6", "#10b981"],
        range_color=[0, 100],
        title="Quality Dimensions Breakdown",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        height=280,
        coloraxis_showscale=False,
        margin=dict(l=10, r=30, t=45, b=15),
        yaxis_title="",
        xaxis_title="Score (out of 100)",
    )
    return fig


def build_column_types_chart(overview: dict) -> go.Figure:
    """Create a donut chart displaying the distribution of column data types."""
    counts = {
        "Numeric": len(overview["numeric_columns"]),
        "Text / Categorical": len(overview["categorical_columns"]),
        "Datetime": len(overview["datetime_columns"]),
        "Boolean": len(overview["boolean_columns"]),
    }
    filtered = {k: v for k, v in counts.items() if v > 0}
    fig = px.pie(
        names=list(filtered.keys()),
        values=list(filtered.values()),
        hole=0.52,
        title="Column Types Distribution",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=45, b=10))
    return fig


def build_missing_bar_chart(missing_summary_df: pd.DataFrame) -> go.Figure:
    """Plot missing value counts across columns."""
    plot_df = missing_summary_df[missing_summary_df["Missing Count"] > 0]
    if plot_df.empty:
        plot_df = missing_summary_df.head(10)

    fig = px.bar(
        plot_df,
        x="Column",
        y="Missing Count",
        color="Missing (%)",
        text="Missing Count",
        color_continuous_scale="OrRd",
        title="Missing Values by Column",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=45, b=20))
    return fig


def build_missing_heatmap(df: pd.DataFrame) -> go.Figure:
    """Plot a binary missingness matrix for up to the first 100 rows."""
    sample = df.head(100)
    matrix = sample.isna().astype(int)
    fig = px.imshow(
        matrix.T,
        aspect="auto",
        color_continuous_scale=[[0.0, "#e2e8f0"], [1.0, "#ef4444"]],
        zmin=0,
        zmax=1,
        labels={"x": "Row Index (first 100 rows)", "y": "Column", "color": "Missing"},
        title="Missingness Pattern Map (Red = Missing)",
    )
    fig.update_coloraxes(showscale=False)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=45, b=20))
    return fig


def build_outlier_charts(df: pd.DataFrame, column: str, lower: float, upper: float) -> tuple[go.Figure, go.Figure]:
    """Build a Box Plot and Distribution Histogram with threshold lines for a numeric column."""
    series = pd.to_numeric(df[column], errors="coerce").dropna()

    box_fig = px.box(
        series,
        y=series.values,
        points="outliers",
        title=f"Box Plot: {column}",
        labels={"y": column},
        color_discrete_sequence=["#2563eb"],
    )
    box_fig.update_layout(height=320, margin=dict(l=10, r=10, t=45, b=15))

    hist_fig = px.histogram(
        series,
        x=series.values,
        nbins=25,
        title=f"Distribution & Thresholds: {column}",
        labels={"x": column},
        color_discrete_sequence=["#0ea5e9"],
    )
    hist_fig.add_vline(x=lower, line_dash="dash", line_color="#ef4444", annotation_text="Lower")
    hist_fig.add_vline(x=upper, line_dash="dash", line_color="#ef4444", annotation_text="Upper")
    hist_fig.update_layout(height=320, margin=dict(l=10, r=10, t=45, b=15), showlegend=False)

    return box_fig, hist_fig


# ---------------------------------------------------------------------------
# Main Application Flow
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the complete Data Doctor Streamlit application."""
    _init_session_state()

    # Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🩺 Data Doctor – Intelligent Dataset Quality Analyzer</h1>
            <p>Upload any CSV or Excel dataset to diagnose missing values, duplicates, invalid formats,
            and outliers — then clean your data and export an executive quality report in seconds.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: Upload, Sample Loader & Diagnostic Settings
    with st.sidebar:
        st.header("📂 1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx", "xls"],
            help="Supports .csv, .xlsx, and .xls files up to Streamlit's upload limit.",
        )

        selected_sheet: str | int | None = 0
        if uploaded_file is not None:
            file_lower = uploaded_file.name.lower()
            if file_lower.endswith((".xlsx", ".xls")):
                try:
                    sheets = get_excel_sheet_names(uploaded_file)
                    if len(sheets) > 1:
                        selected_sheet = st.selectbox("Select Excel Sheet", sheets)
                    elif sheets:
                        selected_sheet = sheets[0]
                except Exception as exc:
                    st.error(f"Could not inspect Excel sheets: {exc}")

            file_sig = f"upload:{uploaded_file.name}:{uploaded_file.size}:{selected_sheet}"
            if st.session_state["source_key"] != file_sig:
                try:
                    df_loaded = load_dataset(uploaded_file, uploaded_file.name, sheet_name=selected_sheet)
                    _set_active_dataset(df_loaded, uploaded_file.name, file_sig)
                    st.success(f"Loaded '{uploaded_file.name}' successfully!")
                except ValueError as err:
                    st.error(str(err))

        st.markdown("**Or try immediately without a file:**")
        if st.button("🧪 Load Sample Messy Dataset", width="stretch"):
            sample_df = generate_sample_dataset()
            _set_active_dataset(sample_df, "sample_employee_records.csv", "sample:builtin")
            st.rerun()

        st.divider()
        st.header("⚙️ 2. Diagnostic Settings")
        outlier_choice = st.radio(
            "Outlier Detection Method",
            options=["IQR (1.5 × IQR)", "Z-Score"],
            help="IQR is recommended for skewed real-world data; Z-Score assumes roughly bell-shaped data.",
        )
        outlier_method = "zscore" if outlier_choice == "Z-Score" else "iqr"
        z_threshold = 3.0
        if outlier_method == "zscore":
            z_threshold = st.slider("Z-Score Threshold", min_value=2.0, max_value=4.5, value=3.0, step=0.5)

        if st.session_state["working_df"] is not None:
            st.divider()
            st.header("📋 Active Dataset")
            active_df = st.session_state["working_df"]
            st.write(f"**File:** `{st.session_state['dataset_name']}`")
            st.write(f"**Shape:** {active_df.shape[0]:,} rows × {active_df.shape[1]:,} cols")
            if st.session_state["is_cleaned"]:
                st.success("Status: Cleaned Version Active")
                if st.button("↩️ Revert to Original Dataset", width="stretch"):
                    st.session_state["working_df"] = st.session_state["original_df"].copy()
                    st.session_state["cleaning_logs"] = []
                    st.session_state["is_cleaned"] = False
                    st.rerun()
            else:
                st.info("Status: Original Raw Dataset")

    # Welcome screen when no dataset is loaded yet
    if st.session_state["working_df"] is None:
        st.subheader("👋 Welcome to Data Doctor")
        st.write(
            "Get started by uploading a `.csv` or `.xlsx` file from the left sidebar, "
            "or click below to explore a built-in messy dataset."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                <div class="step-card">
                    <h4>1️⃣ Diagnose Issues</h4>
                    <p>Automatically spot missing cells, disguised placeholders, duplicate rows,
                    invalid emails/dates/numbers, and statistical outliers.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="step-card">
                    <h4>2️⃣ Score & Visualize</h4>
                    <p>Get a transparent 0–100 Data Quality Score across Completeness, Uniqueness,
                    Validity, and Consistency with interactive charts.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="step-card">
                    <h4>3️⃣ Clean & Export</h4>
                    <p>Fix missing values and duplicates with one click, compare Before vs. After scores,
                    and download cleaned CSV/Excel files plus a diagnostic report.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.write("")
        if st.button("🚀 Launch Demo with Sample Dataset", type="primary"):
            sample_df = generate_sample_dataset()
            _set_active_dataset(sample_df, "sample_employee_records.csv", "sample:builtin")
            st.rerun()
        return

    # Run diagnostics on active (working) DataFrame and original DataFrame for comparison
    original_df: pd.DataFrame = st.session_state["original_df"]
    working_df: pd.DataFrame = st.session_state["working_df"]
    dataset_name: str = st.session_state["dataset_name"]

    original_analysis = run_full_analysis(original_df, outlier_method=outlier_method, z_threshold=z_threshold)
    if st.session_state["is_cleaned"]:
        active_analysis = run_full_analysis(working_df, outlier_method=outlier_method, z_threshold=z_threshold)
    else:
        active_analysis = original_analysis

    qscore = active_analysis["quality_score"]
    overview = active_analysis["overview"]
    missing = active_analysis["missing"]
    duplicates = active_analysis["duplicates"]
    formats = active_analysis["formats"]
    outliers = active_analysis["outliers"]

    # Top KPI Strip
    score_delta = (
        round(qscore["overall_score"] - original_analysis["quality_score"]["overall_score"], 1)
        if st.session_state["is_cleaned"]
        else None
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "🩺 Quality Score",
        f"{qscore['overall_score']} / 100",
        delta=f"{score_delta:+.1f} pts" if score_delta is not None else f"Grade {qscore['grade']} ({qscore['status']})",
    )
    k2.metric("📏 Dataset Size", f"{overview['rows']:,} × {overview['columns']:,}", f"{overview['memory_kb']} KB")
    k3.metric("🕳️ Missing Cells", f"{missing['total_missing']:,}", f"{missing['missing_percentage']}% of cells", delta_color="inverse")
    k4.metric("📑 Duplicate Rows", f"{duplicates['duplicate_count']:,}", f"{duplicates['duplicate_percentage']}% of rows", delta_color="inverse")
    k5.metric(
        "⚠️ Format & Outliers",
        f"{formats['total_invalid_cells'] + outliers['total_outlier_cells']:,}",
        f"{formats['total_invalid_cells']} format · {outliers['total_outlier_cells']} outlier",
        delta_color="inverse",
    )

    # Main Dashboard Tabs
    tab_overview, tab_diagnostics, tab_cleaning, tab_export = st.tabs(
        [
            "📊 Overview & Preview",
            "🔍 Quality Diagnostics",
            "🧹 Clean & Transform",
            "📥 Export & Report",
        ]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Overview & Dataset Preview
    # -----------------------------------------------------------------------
    with tab_overview:
        st.subheader("Dataset Preview")
        p_col1, p_col2, p_col3 = st.columns([2, 2, 3])
        with p_col1:
            preview_mode = st.selectbox("Preview Mode", ["Top Rows (Head)", "Bottom Rows (Tail)", "Random Sample"])
        with p_col2:
            max_preview = min(100, max(1, len(working_df)))
            n_rows = st.slider("Rows to Display", min_value=1, max_value=max_preview, value=min(15, max_preview))

        if preview_mode == "Top Rows (Head)":
            preview_df = working_df.head(n_rows)
        elif preview_mode == "Bottom Rows (Tail)":
            preview_df = working_df.tail(n_rows)
        else:
            preview_df = working_df.sample(n=min(n_rows, len(working_df)), random_state=42)

        st.dataframe(_arrow_safe_df(preview_df), width="stretch")

        st.divider()
        c_left, c_right = st.columns([3, 2])
        with c_left:
            st.subheader("Column Schema & Health Summary")
            st.dataframe(overview["column_summary_df"], width="stretch", hide_index=True)
        with c_right:
            st.subheader("Column Composition")
            st.plotly_chart(build_column_types_chart(overview), width="stretch")

    # -----------------------------------------------------------------------
    # TAB 2: Quality Diagnostics & Interactive Charts
    # -----------------------------------------------------------------------
    with tab_diagnostics:
        st.subheader("Overall Quality Health Dashboard")
        g_col, d_col = st.columns([1, 1.3])
        with g_col:
            st.plotly_chart(
                build_quality_gauge(qscore["overall_score"], qscore["status"], qscore["color"]),
                width="stretch",
            )
        with d_col:
            st.plotly_chart(
                build_dimension_bar_chart(qscore["dimensions"]),
                width="stretch",
            )

        diag_missing, diag_dups, diag_formats, diag_outliers = st.tabs(
            [
                f"🕳️ Missing Values ({missing['total_missing']})",
                f"📑 Duplicates ({duplicates['duplicate_count']})",
                f"🚫 Invalid Formats ({formats['total_invalid_cells']})",
                f"📈 Numerical Outliers ({outliers['total_outlier_cells']})",
            ]
        )

        # Sub-tab 2A: Missing Values
        with diag_missing:
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Missing Cells", f"{missing['total_missing']:,}")
            m2.metric("Rows with Missing Data", f"{missing['rows_with_missing']:,}")
            m3.metric("Disguised Placeholders (e.g. 'N/A', '-')", f"{missing['total_placeholders']:,}")

            if missing["total_missing"] == 0 and missing["total_placeholders"] == 0:
                st.success("No missing values or disguised missing placeholders detected!")
            else:
                mc1, mc2 = st.columns(2)
                with mc1:
                    st.plotly_chart(build_missing_bar_chart(missing["summary_df"]), width="stretch")
                with mc2:
                    st.plotly_chart(build_missing_heatmap(working_df), width="stretch")

            st.markdown("**Column-by-Column Missingness Summary**")
            st.dataframe(missing["summary_df"], width="stretch", hide_index=True)

            if not missing["missing_rows_preview"].empty:
                with st.expander(f"Inspect Rows Containing Missing Values ({len(missing['missing_rows_preview'])} rows)"):
                    st.dataframe(_arrow_safe_df(missing["missing_rows_preview"].head(100)), width="stretch")

        # Sub-tab 2B: Duplicates
        with diag_dups:
            st.markdown("Check exact full-row duplicates or select specific key columns (e.g., `employee_id`, `email`).")
            dup_subset = st.multiselect(
                "Columns to Check for Duplicates (leave empty for all columns)",
                options=list(working_df.columns),
                key="diag_dup_subset",
            )
            custom_dup_info = (
                detect_duplicates(working_df, subset=dup_subset) if dup_subset else duplicates
            )

            dc1, dc2, dc3 = st.columns(3)
            dc1.metric("Duplicate Rows", f"{custom_dup_info['duplicate_count']:,}")
            dc2.metric("Duplicate Rate", f"{custom_dup_info['duplicate_percentage']}%")
            dc3.metric("Unique Rows Remaining", f"{custom_dup_info['unique_rows_count']:,}")

            if custom_dup_info["duplicate_count"] == 0:
                st.success("No duplicate rows found for the selected columns!")
            else:
                st.markdown("**Duplicate Rows Preview (All Matching Occurrences)**")
                st.dataframe(_arrow_safe_df(custom_dup_info["duplicate_rows_preview"]), width="stretch")

        # Sub-tab 2C: Invalid Formats
        with diag_formats:
            fc1, fc2, fc3 = st.columns(3)
            fc1.metric("Invalid Format Cells", f"{formats['total_invalid_cells']:,}")
            fc2.metric("Columns Affected", f"{formats['columns_affected']}")
            fc3.metric("Whitespace Issue Columns", f"{len(formats['whitespace_df'])}")

            if formats["summary_df"].empty:
                st.success("No invalid emails, malformed dates, mixed numeric-text values, or range errors detected!")
            else:
                fig_fmt = px.bar(
                    formats["summary_df"],
                    x="Column",
                    y="Invalid Count",
                    color="Expected Format",
                    text="Invalid Count",
                    title="Invalid Format Violations by Column",
                )
                fig_fmt.update_traces(textposition="outside")
                fig_fmt.update_layout(height=300, margin=dict(l=10, r=10, t=45, b=15))
                st.plotly_chart(fig_fmt, width="stretch")

                st.markdown("**Format Issues Summary**")
                st.dataframe(formats["summary_df"], width="stretch", hide_index=True)

                with st.expander(f"Inspect Flagged Invalid Cells ({len(formats['invalid_records_df'])} entries)"):
                    st.dataframe(formats["invalid_records_df"], width="stretch", hide_index=True)

            if not formats["whitespace_df"].empty:
                st.markdown("**Leading / Trailing Whitespace Warnings**")
                st.dataframe(formats["whitespace_df"], width="stretch", hide_index=True)

        # Sub-tab 2D: Numerical Outliers
        with diag_outliers:
            oc1, oc2, oc3 = st.columns(3)
            oc1.metric("Detection Method", outliers["method"])
            oc2.metric("Total Outlier Values", f"{outliers['total_outlier_cells']:,}")
            oc3.metric("Rows with Outliers", f"{outliers['rows_with_outliers']:,}")

            if not outliers["numeric_columns"]:
                st.info("No numeric columns found in this dataset.")
            else:
                st.markdown("**Outlier Summary Across Numeric Columns**")
                st.dataframe(outliers["summary_df"], width="stretch", hide_index=True)

                selected_num_col = st.selectbox(
                    "Select a Numeric Column to Visualize Distribution & Outliers",
                    options=outliers["numeric_columns"],
                )
                col_row = outliers["summary_df"][outliers["summary_df"]["Column"] == selected_num_col]
                if not col_row.empty:
                    lower_b = float(col_row["Lower Bound"].iloc[0])
                    upper_b = float(col_row["Upper Bound"].iloc[0])
                    box_fig, hist_fig = build_outlier_charts(working_df, selected_num_col, lower_b, upper_b)
                    ch1, ch2 = st.columns(2)
                    with ch1:
                        st.plotly_chart(box_fig, width="stretch")
                    with ch2:
                        st.plotly_chart(hist_fig, width="stretch")

                if not outliers["outlier_rows_preview"].empty:
                    with st.expander(f"Inspect Rows Containing Outliers ({len(outliers['outlier_rows_preview'])} rows)"):
                        st.dataframe(_arrow_safe_df(outliers["outlier_rows_preview"]), width="stretch")

    # -----------------------------------------------------------------------
    # TAB 3: Interactive Data Cleaning Studio
    # -----------------------------------------------------------------------
    with tab_cleaning:
        st.subheader("🧹 Data Cleaning Studio")
        st.write(
            "Configure cleaning rules below to fix missing values, duplicate rows, and text formatting issues. "
            "Your original dataset is always preserved so you can revert anytime."
        )

        # Before vs After Comparison Banner
        b1, b2, b3, b4 = st.columns(4)
        b1.metric(
            "Quality Score",
            f"{qscore['overall_score']} / 100",
            delta=f"{score_delta:+.1f}" if score_delta is not None else "Baseline",
        )
        b2.metric(
            "Rows",
            f"{len(working_df):,}",
            delta=f"{len(working_df) - len(original_df):+,}" if st.session_state["is_cleaned"] else None,
        )
        b3.metric(
            "Missing Cells",
            f"{missing['total_missing']:,}",
            delta=f"{missing['total_missing'] - original_analysis['missing']['total_missing']:+,}"
            if st.session_state["is_cleaned"]
            else None,
            delta_color="inverse",
        )
        b4.metric(
            "Duplicate Rows",
            f"{duplicates['duplicate_count']:,}",
            delta=f"{duplicates['duplicate_count'] - original_analysis['duplicates']['duplicate_count']:+,}"
            if st.session_state["is_cleaned"]
            else None,
            delta_color="inverse",
        )

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### 1. Duplicate & Text Cleanup")
            trim_ws = st.checkbox("Trim leading & trailing whitespace in text columns", value=True)
            convert_placeholders = st.checkbox(
                "Convert disguised placeholders ('N/A', 'null', '-', '?') to true missing values",
                value=True,
            )
            remove_dups = st.checkbox("Remove duplicate rows", value=True)
            dup_keep_choice = "first"
            clean_dup_subset: list[str] = []
            if remove_dups:
                keep_label = st.selectbox(
                    "Which duplicate row to keep?",
                    ["Keep First Occurrence", "Keep Last Occurrence", "Drop All Duplicate Copies"],
                )
                dup_keep_choice = (
                    "first"
                    if keep_label == "Keep First Occurrence"
                    else ("last" if keep_label == "Keep Last Occurrence" else False)
                )
                clean_dup_subset = st.multiselect(
                    "Duplicate Check Columns (leave empty for exact full-row match)",
                    options=list(working_df.columns),
                    key="clean_dup_subset",
                )

        with col_right:
            st.markdown("#### 2. Missing Value Strategy")
            strategy_options = {
                "Smart Auto (Median for numbers, Mode for text)": "auto",
                "Fill Numeric with Mean": "mean",
                "Fill Numeric with Median": "median",
                "Fill with Mode (Most Frequent)": "mode",
                "Fill Numeric with Zero (0)": "zero",
                "Forward Fill (Previous Row)": "ffill",
                "Backward Fill (Next Row)": "bfill",
                "Fill with Custom Value": "custom",
                "Drop Rows with Missing Values": "drop_rows",
                "Drop Columns Above Missing Threshold": "drop_columns",
                "Do Not Modify Missing Values": "none",
            }
            selected_strategy_label = st.selectbox("Choose Missing Value Handling", list(strategy_options.keys()))
            missing_strategy = strategy_options[selected_strategy_label]

            target_missing_cols = st.multiselect(
                "Target Columns (leave empty to apply to all columns)",
                options=list(working_df.columns),
                key="clean_missing_cols",
            )

            custom_fill_val = None
            drop_col_threshold = 0.5
            if missing_strategy == "custom":
                custom_fill_val = st.text_input("Custom Replacement Value", value="Unknown")
            elif missing_strategy == "drop_columns":
                drop_col_threshold = st.slider(
                    "Drop Columns with Missing % >= ",
                    min_value=10,
                    max_value=95,
                    value=50,
                    step=5,
                ) / 100.0

        clean_source_choice = st.radio(
            "Apply Cleaning To:",
            ["Original Raw Dataset (Recommended for clean experiments)", "Current Working Dataset (Cumulative)"],
            horizontal=True,
        )

        btn1, btn2, _ = st.columns([1.4, 1.2, 3])
        with btn1:
            apply_clicked = st.button("✨ Apply Cleaning", type="primary", width="stretch")
        with btn2:
            reset_clicked = st.button("↩️ Reset to Original", width="stretch")

        if reset_clicked:
            st.session_state["working_df"] = original_df.copy()
            st.session_state["cleaning_logs"] = []
            st.session_state["is_cleaned"] = False
            st.rerun()

        if apply_clicked:
            base_df = (
                original_df
                if clean_source_choice.startswith("Original")
                else working_df
            )
            cleaned_df, new_logs = apply_cleaning_pipeline(
                base_df,
                trim_ws=trim_ws,
                convert_placeholders=convert_placeholders,
                remove_dups=remove_dups,
                dup_keep=dup_keep_choice,
                dup_subset=clean_dup_subset or None,
                missing_strategy=missing_strategy,
                missing_columns=target_missing_cols or None,
                custom_fill_value=custom_fill_val,
                drop_col_threshold=drop_col_threshold,
            )
            st.session_state["working_df"] = cleaned_df
            if clean_source_choice.startswith("Original"):
                st.session_state["cleaning_logs"] = new_logs
            else:
                st.session_state["cleaning_logs"].extend(new_logs)
            st.session_state["is_cleaned"] = True
            st.rerun()

        if st.session_state["cleaning_logs"]:
            st.subheader("📝 Applied Cleaning Log")
            for log_item in st.session_state["cleaning_logs"]:
                st.success(f"**{log_item['action']}:** {log_item['details']}")

        st.subheader("Cleaned Dataset Preview")
        st.dataframe(_arrow_safe_df(working_df.head(25)), width="stretch")

    # -----------------------------------------------------------------------
    # TAB 4: Export Cleaned Data & Diagnostic Quality Report
    # -----------------------------------------------------------------------
    with tab_export:
        st.subheader("📥 Download Cleaned Dataset")
        base_stem = dataset_name.rsplit(".", 1)[0]
        dl1, dl2 = st.columns(2)

        with dl1:
            csv_bytes = export_to_csv_bytes(working_df)
            st.download_button(
                label="⬇️ Download Cleaned CSV (.csv)",
                data=csv_bytes,
                file_name=f"{base_stem}_cleaned.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        with dl2:
            excel_bytes = export_to_excel_bytes(working_df, sheet_name="Cleaned_Data")
            st.download_button(
                label="⬇️ Download Cleaned Excel (.xlsx)",
                data=excel_bytes,
                file_name=f"{base_stem}_cleaned.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )

        st.divider()
        st.subheader("📄 Data Quality Diagnostic Report")

        recommendations = build_recommendations(active_analysis)
        with st.container(border=True):
            st.markdown("**💡 Key Recommendations (Current Active Dataset)**")
            for rec in recommendations:
                st.markdown(f"- {rec}")

        cleaned_analysis_for_report = active_analysis if st.session_state["is_cleaned"] else None
        md_report = generate_markdown_report(
            dataset_name=dataset_name,
            analysis=original_analysis,
            cleaned_analysis=cleaned_analysis_for_report,
            cleaning_logs=st.session_state["cleaning_logs"],
        )
        html_report = generate_html_report(
            dataset_name=dataset_name,
            analysis=original_analysis,
            cleaned_analysis=cleaned_analysis_for_report,
            cleaning_logs=st.session_state["cleaning_logs"],
        )

        rp1, rp2 = st.columns(2)
        with rp1:
            st.download_button(
                label="⬇️ Download HTML Report (.html — Printable to PDF)",
                data=html_report.encode("utf-8"),
                file_name=f"{base_stem}_quality_report.html",
                mime="text/html",
                width="stretch",
            )
        with rp2:
            st.download_button(
                label="⬇️ Download Markdown Report (.md)",
                data=md_report.encode("utf-8"),
                file_name=f"{base_stem}_quality_report.md",
                mime="text/markdown",
                width="stretch",
            )

        with st.expander("👁️ Preview Full Quality Report", expanded=True):
            st.markdown(md_report)


if __name__ == "__main__":
    main()
