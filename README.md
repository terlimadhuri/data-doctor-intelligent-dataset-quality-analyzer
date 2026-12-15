# 🩺 Data Doctor – Intelligent Dataset Quality Analyzer

**Data Doctor** is a modular, beginner-friendly **Python + Streamlit** web application that diagnoses dataset health, scores overall data quality out of **100**, visualizes anomalies with interactive **Plotly** charts, cleans missing values and duplicates, and exports both cleaned datasets and diagnostic quality reports.

---

## Key Features

1. **CSV & Excel Upload (+ Built-in Sample Dataset):** Upload `.csv`, `.xlsx`, or `.xls` files (including multi-sheet Excel workbooks and automatic CSV encoding fallback) or test immediately with a built-in messy sample dataset.
2. **Interactive Dataset Preview:** Inspect top rows, bottom rows, or a random sample along with column data types, non-null counts, unique counts, and memory usage.
3. **Missing Value Detection:** Identify `NaN`/`None` cells, row/column missingness percentages, disguised missing placeholders (`"N/A"`, `"null"`, `"-"`, `"?"`), and visualize patterns with bar charts and heatmaps.
4. **Duplicate Row Detection:** Detect exact full-row duplicates or duplicates across a chosen subset of key columns, with side-by-side duplicate previews.
5. **Invalid Format Identification:** Automatically flag malformed email addresses, unparseable dates, non-numeric entries in numeric columns (e.g., `"thirty"` in `age`), negative/out-of-range values (e.g., `age < 0` or `> 130`), and leading/trailing whitespace.
6. **Numerical Outlier Detection:** Detect outliers across numeric columns using either **IQR (`1.5 × IQR`)** or **Z-Score** methods, with interactive box plots and distribution histograms.
7. **Data Quality Score (0–100):** Transparent weighted scoring across four dimensions:
   - **Completeness (30%)**
   - **Uniqueness (25%)**
   - **Validity (25%)**
   - **Consistency / Outlier Health (20%)**
8. **Interactive Cleaning Studio:** Clean duplicate rows, trim whitespace, standardize missing placeholders, and handle missing values (`Smart Auto`, `Mean`, `Median`, `Mode`, `Zero`, `Forward Fill`, `Backward Fill`, `Custom Value`, `Drop Rows`, or `Drop High-Missing Columns`) with live Before vs. After score comparison and reset support.
9. **Cleaned Data Export:** Download the cleaned dataset as **CSV (`.csv`)** or formatted **Excel (`.xlsx`)**.
10. **Quality Report Generation:** Preview and download comprehensive diagnostic reports in **HTML (`.html`, printable to PDF)** and **Markdown (`.md`)** formats with tailored recommendations.

---

## Project Structure

```text
data_doctor/
├── app.py                # Streamlit dashboard UI & interactive Plotly visualizations
├── data_analysis.py      # Dataset loading, profiling, issue detection & scoring engine
├── data_cleaning.py      # Modular cleaning pipelines & CSV/Excel export helpers
├── report.py             # Actionable recommendations, Markdown & HTML report generators
├── test_data_doctor.py   # Automated pytest test suite for analysis, cleaning, reports & UI
├── requirements.txt      # Python package dependencies
└── README.md             # Project documentation & setup guide
```

---

## Setup & Installation

### 1. Prerequisites
- Python **3.10+**

### 2. Install Dependencies
Navigate to the `data_doctor` directory and install the required packages:

```bash
cd data_doctor
pip install -r requirements.txt
```

### 3. Run the Application
```bash
streamlit run app.py
```

The dashboard will open automatically in your default web browser (typically at `http://localhost:8501`).

### 4. Run Automated Tests
```bash
pytest -v
```
