# Water Supply Interruption Analytics Dashboard

A Streamlit dashboard prototype for the capstone project:

**Analysis and Prediction of Water Supply Interruption Patterns in Barangay Water Systems in Barangay San Andres, Bunawan, Agusan del Sur**

## Required dashboard modules (aligned with the evaluation checklist)
1. **Data Exploration** — dataset overview, summary statistics, trends, distributions, and missing-value analysis.
2. **Data Mining Analysis** — Decision Tree and Random Forest classification, next-day interruption prediction, evaluation metrics, confusion matrix, and K-Means clustering when supported by the data.
3. **Interactive Visualization** — dynamic Plotly charts, date/status/cause filters, comparisons by cause/area/month/equipment status, and drill-down to the underlying records.
4. **Interpretation and Insights** — explanations of observed interruption patterns, prediction outputs, and analytical findings.
5. **Decision Support** — priority indicators and recommended maintenance, monitoring, and communication actions based on the filtered records.
6. **Reporting** — downloadable analytical summary and filtered CSV for decision-makers.

An **Overview** page is also included as the dashboard landing page.

## Run locally
1. Install Python 3.10 or newer.
2. Download or clone this repository.
3. Open a terminal in the project folder.
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually http://localhost:8501).

## CSV data format
At minimum, provide these columns:

| Column | Required | Example |
|---|---|---|
| `date` | Yes | `2025-01-01` |
| `interruption_occurred` | Yes | `Yes` or `No` |

Optional columns supported:
- `water_availability_status`
- `interruption_duration_hours`
- `reported_cause`
- `equipment_status`
- `maintenance_activity`
- `affected_area`

Column names are normalized to lowercase with underscores. A few common aliases are also accepted. One row per date is expected; duplicate dates are reduced to the last row.

## Important research and data notes
- `data/sample_water_system_data.csv` contains **synthetic demonstration data only**. It is included so the app can be previewed immediately. It is not actual Barangay San Andres data and must not be presented as research findings.
- Replace the sample with authorized historical water-system records before drawing conclusions.
- The classification target is the following day's recorded interruption status. Features are restricted to the current and previous records; the model uses a chronological train/test split.
- The dashboard requires at least 20 usable records and both target classes for classification. Results may be unstable with a small dataset or imbalanced classes.
- K-Means uses interruption occurrence and duration as numerical demonstration features. It is shown only when the data has enough records and variation.
- Obtain permission from the barangay/operator and exclude unnecessary personal information before uploading records.
- Model outputs are estimates, not guarantees. Operational decisions should be validated by authorized water-system personnel.

## Deploy on Streamlit Community Cloud
1. Create a GitHub account at https://github.com/ if you do not already have one.
2. Create a **new public repository** (or private repository if your deployment plan supports it).
3. Upload all files and folders from this project.
4. In Streamlit Community Cloud, connect your GitHub account and choose this repository.
5. Set the main file path to `app.py`, then deploy.

Do not publish private barangay records in a public GitHub repository. Keep real datasets out of the repository unless you have explicit authorization. The included sample dataset is synthetic.

## Suggested repository name
`water-supply-interruption-dashboard`
