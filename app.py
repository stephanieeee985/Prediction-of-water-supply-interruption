import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, silhouette_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Water Interruption Analytics", page_icon="💧", layout="wide")

REQUIRED = ["date", "interruption_occurred"]
OPTIONAL = [
    "water_availability_status", "interruption_duration_hours", "reported_cause",
    "equipment_status", "maintenance_activity", "affected_area"
]

def normalize_columns(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    aliases = {
        "record_date": "date", "date_of_record": "date",
        "interruption": "interruption_occurred", "interruption_status": "interruption_occurred",
        "duration": "interruption_duration_hours", "duration_hours": "interruption_duration_hours",
        "cause": "reported_cause", "affected_zone": "affected_area"
    }
    return df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})

def clean_data(raw):
    df = normalize_columns(raw)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df["interruption_occurred"] = (
        df["interruption_occurred"].astype(str).str.strip().str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0})
    )
    df = df.dropna(subset=["interruption_occurred"])
    df["interruption_occurred"] = df["interruption_occurred"].astype(int)
    for c in OPTIONAL:
        if c not in df.columns:
            df[c] = np.nan
    df["interruption_duration_hours"] = pd.to_numeric(df["interruption_duration_hours"], errors="coerce")
    df.loc[df["interruption_occurred"] == 0, "interruption_duration_hours"] = (
        df.loc[df["interruption_occurred"] == 0, "interruption_duration_hours"].fillna(0)
    )
    for c in ["water_availability_status", "reported_cause", "equipment_status",
              "maintenance_activity", "affected_area"]:
        df[c] = df[c].fillna("Not recorded").astype(str)
    return df.reset_index(drop=True)

def add_prediction_features(df):
    x = df.copy().sort_values("date").reset_index(drop=True)
    x["day_of_week"] = x["date"].dt.dayofweek
    x["month"] = x["date"].dt.month
    x["previous_day_interruption"] = x["interruption_occurred"].shift(1)
    x["interruptions_previous_7_days"] = x["interruption_occurred"].shift(1).rolling(7, min_periods=3).sum()
    x["next_day_interruption"] = x["interruption_occurred"].shift(-1)
    return x

def build_model_data(df):
    x = add_prediction_features(df).dropna(subset=["next_day_interruption"]).copy()
    features = [
        "day_of_week", "month", "previous_day_interruption",
        "interruptions_previous_7_days", "interruption_occurred",
        "interruption_duration_hours", "reported_cause", "equipment_status",
        "maintenance_activity", "water_availability_status"
    ]
    features = [c for c in features if c in x.columns and x[c].notna().any()]
    X = x[features]
    y = x["next_day_interruption"].astype(int)
    return x, X, y, features

def train_models(df):
    x, X, y, features = build_model_data(df)
    if len(x) < 20 or y.nunique() < 2:
        return None, "At least 20 usable daily records and both target classes (Yes/No) are needed."
    split = max(1, int(len(x) * 0.8))
    if split >= len(x):
        split = len(x) - 1
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    if y_train.nunique() < 2 or y_test.nunique() < 1:
        return None, "The chronological training split needs both classes in the training data."
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in features if c not in numeric]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    results = {}
    for name, estimator in [
        ("Decision Tree", DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=200, max_depth=6,
                                                  class_weight="balanced", random_state=42))
    ]:
        pipe = Pipeline([("preprocess", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "pipeline": pipe, "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "matrix": confusion_matrix(y_test, pred, labels=[0,1]),
            "prediction": int(pipe.predict(X.iloc[[-1]])[0]),
            "test_size": len(y_test)
        }
    return {"results": results, "features": features, "rows": x}, None

st.title("💧 Water Supply Interruption Analytics Dashboard")
st.caption("Barangay San Andres, Bunawan, Agusan del Sur | Data Mining-Driven Decision Support")

with st.sidebar:
    st.header("Dashboard Navigation")
    page = st.radio("Select module", [
        "Overview",
        "1. Data Exploration",
        "2. Data Mining Analysis",
        "3. Interactive Visualization",
        "4. Interpretation and Insights",
        "5. Decision Support",
        "6. Reporting"
    ])
    st.divider()
    uploaded = st.file_uploader("Upload water-system CSV", type=["csv"])
    st.caption("Required columns: date, interruption_occurred (Yes/No). Other columns are optional.")
    demo_path = Path(__file__).parent / "data" / "sample_water_system_data.csv"
    use_demo = st.checkbox("Use synthetic sample dataset", value=uploaded is None)

try:
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        data_source = "Uploaded dataset"
    elif use_demo:
        raw_df = pd.read_csv(demo_path)
        data_source = "Synthetic demonstration data"
    else:
        st.info("Upload your barangay water-system CSV file or select the synthetic sample dataset.")
        st.stop()
    df = clean_data(raw_df)
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

if df.empty:
    st.warning("No valid records found after cleaning.")
    st.stop()

start_date, end_date = df["date"].min().date(), df["date"].max().date()
with st.sidebar:
    st.subheader("Filters")
    date_range = st.date_input("Date range", value=(start_date, end_date),
                               min_value=start_date, max_value=end_date)
    causes = sorted(df["reported_cause"].dropna().unique().tolist())
    selected_causes = st.multiselect("Reported cause", causes, default=causes)
    statuses = ["Yes", "No"]
    selected_status = st.multiselect("Interruption status", statuses, default=statuses)

if isinstance(date_range, tuple) and len(date_range) == 2:
    filtered = df[(df.date.dt.date >= date_range[0]) & (df.date.dt.date <= date_range[1])]
else:
    filtered = df.copy()
filtered = filtered[filtered["reported_cause"].isin(selected_causes)]
filtered = filtered[filtered["interruption_occurred"].map({1:"Yes", 0:"No"}).isin(selected_status)]

st.caption(f"Data source: **{data_source}** | Records shown: **{len(filtered):,}**")
if data_source.startswith("Synthetic"):
    st.warning("DEMO ONLY: These are synthetic records for testing the dashboard. They are not actual Barangay San Andres records or research findings.")

total = len(filtered)
outages = int(filtered["interruption_occurred"].sum())
hours = float(filtered["interruption_duration_hours"].fillna(0).sum())
rate = (outages / total * 100) if total else 0

def metric_row():
    a,b,c,d = st.columns(4)
    a.metric("Recorded days", f"{total:,}")
    b.metric("Interruption days", f"{outages:,}")
    c.metric("Recorded interruption hours", f"{hours:,.1f}")
    d.metric("Interruption rate", f"{rate:.1f}%")

if page == "Overview":
    metric_row()
    st.subheader("Interruption trend")
    trend = filtered.groupby(filtered.date.dt.to_period("W").astype(str)).agg(
        interruption_days=("interruption_occurred", "sum"),
        recorded_days=("date", "count")).reset_index(names="week")
    if not trend.empty:
        st.plotly_chart(px.line(trend, x="week", y="interruption_days", markers=True,
                                title="Interruption days by week"), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.pie(filtered, names="water_availability_status",
                               title="Water availability status"), use_container_width=True)
    with right:
        cause_df = filtered[filtered.interruption_occurred == 1]["reported_cause"].value_counts().reset_index()
        cause_df.columns = ["Cause", "Count"]
        st.plotly_chart(px.bar(cause_df, x="Cause", y="Count", title="Recorded causes"), use_container_width=True)
    st.info("Use the sidebar filters to explore a selected period, interruption status, or reported cause.")

elif page == "1. Data Exploration":
    metric_row()
    st.subheader("Dataset overview")
    c1,c2 = st.columns(2)
    c1.write("**Data types and non-null values**")
    c1.dataframe(pd.DataFrame({"Column": df.columns, "Data type": df.dtypes.astype(str).values,
                               "Non-missing": df.notna().sum().values}), use_container_width=True)
    c2.write("**Missing-value analysis**")
    miss = df.isna().sum().reset_index()
    miss.columns = ["Column", "Missing values"]
    st.plotly_chart(px.bar(miss, x="Column", y="Missing values", title="Missing values per column"),
                    use_container_width=True)
    st.subheader("Summary statistics")
    st.dataframe(filtered.describe(include="all").transpose(), use_container_width=True)
    st.subheader("Data preview")
    st.dataframe(filtered, use_container_width=True)

elif page == "Interruption Pattern Analysis":
    st.subheader("Interruption patterns over time")
    daily = filtered.set_index("date").resample("D")["interruption_occurred"].sum().reset_index()
    st.plotly_chart(px.line(daily, x="date", y="interruption_occurred", markers=True,
                            title="Daily interruption occurrences"), use_container_width=True)
    monthly = filtered.assign(month=filtered.date.dt.to_period("M").astype(str)).groupby("month").agg(
        interruption_days=("interruption_occurred", "sum"),
        average_duration=("interruption_duration_hours", "mean")).reset_index()
    c1,c2 = st.columns(2)
    c1.plotly_chart(px.bar(monthly, x="month", y="interruption_days", title="Interruption days by month"),
                    use_container_width=True)
    c2.plotly_chart(px.bar(monthly, x="month", y="average_duration", title="Average duration by month (hours)"),
                    use_container_width=True)
    st.subheader("Duration distribution")
    outage_rows = filtered[filtered.interruption_occurred == 1]
    if outage_rows["interruption_duration_hours"].notna().any():
        st.plotly_chart(px.histogram(outage_rows, x="interruption_duration_hours", nbins=20,
                                     title="Distribution of interruption duration (hours)"),
                        use_container_width=True)
    else:
        st.info("No recorded duration values are available.")

elif page == "Cause Analysis":
    st.subheader("Reported interruption causes")
    outage_rows = filtered[filtered.interruption_occurred == 1]
    if outage_rows.empty:
        st.info("No interruption records in the current filter.")
    else:
        cause = outage_rows["reported_cause"].value_counts().reset_index()
        cause.columns = ["Reported cause", "Count"]
        c1,c2 = st.columns(2)
        c1.plotly_chart(px.bar(cause, x="Reported cause", y="Count", title="Frequency by cause"),
                        use_container_width=True)
        c2.plotly_chart(px.pie(cause, names="Reported cause", values="Count",
                               title="Share of recorded causes"), use_container_width=True)
        st.dataframe(cause, use_container_width=True)


elif page == "3. Interactive Visualization":
    st.subheader("Interactive charts, comparisons, and drill-down")
    st.markdown("Use the global filters in the sidebar, then compare selected measures and inspect the records behind each chart.")
    view = filtered.copy()
    if view.empty:
        st.info("No records match the current filters.")
    else:
        compare_mode = st.selectbox(
            "Compare results by",
            ["Reported cause", "Affected area", "Month", "Equipment status"]
        )
        measure = st.selectbox(
            "Measure to compare",
            ["Interruption days", "Total interruption hours", "Average duration (hours)"]
        )
        if compare_mode == "Month":
            view["comparison_group"] = view["date"].dt.to_period("M").astype(str)
        else:
            column_map = {
                "Reported cause": "reported_cause",
                "Affected area": "affected_area",
                "Equipment status": "equipment_status"
            }
            view["comparison_group"] = view[column_map[compare_mode]].fillna("Not recorded").astype(str)

        outage_view = view[view["interruption_occurred"] == 1].copy()
        if measure == "Interruption days":
            summary = view.groupby("comparison_group")["interruption_occurred"].sum().reset_index(name="value")
            y_label = "Interruption days"
        elif measure == "Total interruption hours":
            summary = outage_view.groupby("comparison_group")["interruption_duration_hours"].sum().reset_index(name="value")
            y_label = "Total hours"
        else:
            summary = outage_view.groupby("comparison_group")["interruption_duration_hours"].mean().reset_index(name="value")
            y_label = "Average hours"
        summary = summary.sort_values("value", ascending=False)
        st.plotly_chart(
            px.bar(summary, x="comparison_group", y="value", title=f"{measure} by {compare_mode}",
                   labels={"comparison_group": compare_mode, "value": y_label}),
            use_container_width=True
        )
        st.subheader("Drill-down")
        groups = summary["comparison_group"].astype(str).tolist()
        chosen_group = st.selectbox("Select a chart category to inspect", groups)
        detail = view[view["comparison_group"].astype(str) == chosen_group].sort_values("date", ascending=False)
        st.write(f"Showing **{len(detail)}** record(s) for **{chosen_group}**.")
        st.dataframe(detail, use_container_width=True)
        st.download_button(
            "Download selected drill-down records (CSV)",
            detail.to_csv(index=False),
            file_name="water_interruption_drilldown.csv",
            mime="text/csv"
        )

elif page == "2. Data Mining Analysis":
    st.subheader("Classification: next-day interruption prediction")
    st.caption("Target is derived from the following day's recorded interruption status. The chronological split uses earlier records for training and later records for testing.")
    trained, error = train_models(df)
    if error:
        st.warning(error)
    else:
        results = trained["results"]
        names = list(results.keys())
        chosen = st.selectbox("Select classification model", names, index=1)
        r = results[chosen]
        metrics = st.columns(4)
        metrics[0].metric("Accuracy", f"{r['accuracy']:.3f}")
        metrics[1].metric("Precision", f"{r['precision']:.3f}")
        metrics[2].metric("Recall", f"{r['recall']:.3f}")
        metrics[3].metric("F1-score", f"{r['f1']:.3f}")
        cm = r["matrix"]
        fig = go.Figure(data=go.Heatmap(z=cm, x=["Predicted No", "Predicted Yes"],
                                       y=["Actual No", "Actual Yes"], text=cm,
                                       texttemplate="%{text}", colorscale="Blues"))
        fig.update_layout(title="Confusion matrix", xaxis_title="Prediction", yaxis_title="Actual")
        st.plotly_chart(fig, use_container_width=True)
        label = "YES" if r["prediction"] == 1 else "NO"
        st.info(f"Latest available next-day model output ({chosen}): **{label}**. This is a model estimate, not a guarantee.")
        st.write(f"Chronological test records: {r['test_size']}")
        comparison = pd.DataFrame([{"Model": n, "Accuracy": v["accuracy"], "Precision": v["precision"],
                                    "Recall": v["recall"], "F1-score": v["f1"]} for n,v in results.items()])
        st.dataframe(comparison, use_container_width=True)

    st.divider()
    st.subheader("Clustering: K-Means")
    cluster_cols = ["interruption_duration_hours", "interruption_occurred"]
    cluster_data = df[cluster_cols].copy().dropna()
    if len(cluster_data) >= 10 and cluster_data.nunique().min() > 1:
        scaled = StandardScaler().fit_transform(cluster_data)
        k = st.slider("Number of clusters", min_value=2, max_value=min(5, len(cluster_data)-1), value=3)
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        sil = silhouette_score(scaled, labels) if len(set(labels)) > 1 and len(set(labels)) < len(labels) else np.nan
        cluster_view = cluster_data.assign(cluster=labels.astype(str))
        st.metric("Silhouette score", f"{sil:.3f}" if pd.notna(sil) else "Not available")
        st.plotly_chart(px.scatter(cluster_view, x="interruption_duration_hours",
                                   y="interruption_occurred", color="cluster",
                                   title="K-Means cluster profiles"), use_container_width=True)
        st.dataframe(cluster_view.groupby("cluster").agg(
            days=("interruption_occurred","count"),
            interruption_rate=("interruption_occurred","mean"),
            average_duration=("interruption_duration_hours","mean")).reset_index(),
            use_container_width=True)
    else:
        st.info("Clustering needs at least 10 records and variation in the selected numerical attributes.")

elif page == "4. Interpretation and Insights":
    st.subheader("Data-based observations")
    if total == 0:
        st.info("No records match the selected filters.")
    else:
        st.write(f"- **{outages} of {total}** recorded days had an interruption ({rate:.1f}%).")
        if outages:
            top_cause = filtered[filtered.interruption_occurred == 1]["reported_cause"].value_counts()
            if not top_cause.empty:
                st.write(f"- Most frequently recorded cause in this filtered view: **{top_cause.index[0]}** ({int(top_cause.iloc[0])} records).")
            longest = filtered.loc[filtered["interruption_duration_hours"].idxmax()] if filtered["interruption_duration_hours"].notna().any() else None
            if longest is not None:
                st.write(f"- Longest recorded duration in this filtered view: **{longest['interruption_duration_hours']:.2f} hours** on {longest['date'].date()}.")
        st.subheader("Suggested management actions")
        st.markdown("""
        - Review recurring causes and prioritize inspection of equipment associated with repeated interruptions.
        - Schedule preventive maintenance based on documented maintenance and interruption records.
        - Check whether longer interruptions are concentrated in a particular affected area or zone.
        - Prepare communication and contingency measures when model outputs indicate elevated next-day interruption likelihood.
        - Validate every model output with water-system personnel before taking operational action.
        """)
        st.caption("These are decision-support suggestions. Confirm them against actual records and the operator's assessment; do not treat synthetic sample results as evidence.")


elif page == "5. Decision Support":
    st.subheader("Recommended interventions and management actions")
    st.caption("Recommendations are generated from the currently filtered records. Validate them with authorized water-system personnel.")
    if filtered.empty:
        st.info("No records match the current filters. Adjust the filters to generate decision-support indicators.")
    else:
        outage_rows = filtered[filtered["interruption_occurred"] == 1]
        if outage_rows.empty:
            st.success("No interruptions are recorded in the selected period. Continue routine monitoring and preventive maintenance.")
        else:
            cause_counts = outage_rows["reported_cause"].value_counts()
            top_cause = cause_counts.index[0]
            top_count = int(cause_counts.iloc[0])
            area_counts = outage_rows["affected_area"].value_counts()
            top_area = area_counts.index[0]
            avg_duration = outage_rows["interruption_duration_hours"].mean()
            longest_duration = outage_rows["interruption_duration_hours"].max()

            k1, k2, k3 = st.columns(3)
            k1.metric("Priority cause", top_cause)
            k2.metric("Most affected area", top_area)
            k3.metric("Average duration", f"{avg_duration:.2f} hrs" if pd.notna(avg_duration) else "Not recorded")

            st.markdown("**Recommended management actions**")
            st.markdown(f"""
            1. **Investigate recurring causes:** {top_cause} is the most frequently recorded cause ({top_count} interruption record(s)) in this filtered period. Review related equipment, operating conditions, and maintenance logs.
            2. **Prioritize monitoring:** Give additional attention to {top_area}, the area with the most interruption records in this filtered period.
            3. **Review long interruptions:** Check the response and repair process for events approaching the longest recorded duration ({longest_duration:.2f} hours where available).
            4. **Plan preventive maintenance:** Use the recorded causes and equipment status to schedule inspections before recurring problems develop into longer service interruptions.
            5. **Communicate with households:** Prepare timely advisories when a service interruption is confirmed or when operational staff identify elevated risk.
            """)
            st.warning("These are data-informed suggestions, not automatic instructions. Confirm the cause, location, and operational context before allocating resources or announcing a disruption.")

        st.subheader("Priority indicators")
        priority = outage_rows.groupby("reported_cause").agg(
            interruption_records=("interruption_occurred", "count"),
            total_hours=("interruption_duration_hours", "sum"),
            average_hours=("interruption_duration_hours", "mean")
        ).sort_values(["interruption_records", "total_hours"], ascending=False).reset_index()
        st.dataframe(priority, use_container_width=True)

elif page == "6. Reporting":
    st.subheader("Downloadable analytical report")
    report = io.StringIO()
    report.write("WATER SUPPLY INTERRUPTION ANALYTICAL SUMMARY\n")
    report.write(f"Data source: {data_source}\n")
    report.write(f"Coverage: {start_date} to {end_date}\n")
    report.write(f"Records in current filter: {total}\n")
    report.write(f"Interruption days: {outages}\n")
    report.write(f"Interruption rate: {rate:.2f}%\n")
    report.write(f"Recorded interruption hours: {hours:.2f}\n\n")
    report.write("Cause counts:\n")
    report.write(filtered[filtered.interruption_occurred == 1]["reported_cause"].value_counts().to_string())
    st.download_button("Download summary report (TXT)", report.getvalue(),
                       file_name="water_interruption_summary.txt", mime="text/plain")
    st.download_button("Download filtered records (CSV)", filtered.to_csv(index=False),
                       file_name="filtered_water_interruption_records.csv", mime="text/csv")
    st.dataframe(filtered, use_container_width=True)

st.divider()
st.caption("Academic prototype | Verify data quality, permissions, and model performance before operational use.")
