import streamlit as st
import pandas as pd
import requests
import plotly.express as px

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="STP Explainable AI Monitor", page_icon="💧", layout="wide")
st.title("💧 STP Explainable AI Anomaly Monitor")
st.caption("Detect unusual sensor readings and display possible reasons and verification actions.")

st.sidebar.header("Dataset")
upload = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
demo = st.sidebar.button("Run sample demonstration", use_container_width=True)
st.sidebar.warning("Possible causes are AI-assisted hypotheses, not confirmed diagnoses. Reference ranges in this demo must be validated for your plant.")

payload = None
if demo:
    try:
        sample_response = requests.get(f"{API_URL}/sample", timeout=15)
        sample_response.raise_for_status()
        sample_df = pd.DataFrame(sample_response.json())
        analyze_response = requests.post(
            f"{API_URL}/analyze",
            files={"file": ("sample.csv", sample_df.to_csv(index=False).encode(), "text/csv")},
            timeout=60
        )
        analyze_response.raise_for_status()
        payload = analyze_response.json()
    except Exception as e:
        st.error(f"Backend is not responding. Start it first. Details: {e}")

if upload is not None:
    try:
        response = requests.post(
            f"{API_URL}/analyze",
            files={"file": (upload.name, upload.getvalue(), upload.type)},
            timeout=120
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as e:
        st.error(f"Upload/analysis failed: {e}")

if payload:
    df = pd.DataFrame(payload["records"])
    anomalies = df[df["AI_Status"] == "Abnormal"].copy()

    st.subheader("Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Records analyzed", payload["rows_processed"])
    col2.metric("Normal", payload["normal_count"])
    col3.metric("Abnormal", payload["anomaly_count"])
    col4.metric("Anomaly percentage", f'{payload["anomaly_percentage"]}%')

    st.write("**Numeric features used:**", ", ".join(payload["features_used"]))

    st.subheader("Sensor Trend")
    selected_sensor = st.selectbox("Select parameter", payload["features_used"])
    x_col = "Timestamp" if "Timestamp" in df.columns else None
    if x_col:
        df[x_col] = pd.to_datetime(df[x_col], errors="coerce")
        chart = px.line(df, x=x_col, y=selected_sensor, title=selected_sensor + " over time")
    else:
        df["Record_Number"] = range(1, len(df)+1)
        chart = px.line(df, x="Record_Number", y=selected_sensor, title=selected_sensor)
    if not anomalies.empty:
        if x_col:
            chart.add_scatter(x=anomalies[x_col], y=anomalies[selected_sensor],
                              mode="markers", name="Anomaly", marker={"symbol":"x","size":10})
        else:
            chart.add_scatter(x=anomalies.index+1, y=anomalies[selected_sensor],
                              mode="markers", name="Anomaly", marker={"symbol":"x","size":10})
    st.plotly_chart(chart, use_container_width=True)

    st.subheader("🚨 Abnormal Readings: Reason, Possible Cause & Action")
    if anomalies.empty:
        st.success("No anomalies were flagged in this dataset.")
    else:
        for number, (_, row) in enumerate(anomalies.iterrows(), start=1):
            heading = f"{number}. {row.get('Sensor_Label') or row.get('Main_Sensor')} | {row.get('Location')} | {row.get('Severity')}"
            with st.expander(heading, expanded=(number == 1)):
                a, b, c = st.columns(3)
                a.metric("Reading", f"{row.get(row.get('Main_Sensor'), 'N/A')} {row.get('Unit','')}")
                b.metric("Reference range", row.get("Reference_Range", "Not configured"))
                c.metric("Status", row.get("AI_Status", "Abnormal"))
                st.markdown(f"**Sensor:** {row.get('Main_Sensor')}")
                st.markdown(f"**Reason:** {row.get('Reason')}")
                st.markdown(f"**Possible cause category:** {row.get('Cause_Category')}")
                st.markdown(f"**Possible cause:** {row.get('Possible_Cause')}")
                st.markdown(f"**Recommended action:** {row.get('Recommended_Action')}")
                st.caption("This is an AI-generated hypothesis; confirm with qualified staff and plant procedures.")

        st.dataframe(anomalies, use_container_width=True)

    st.subheader("Normal vs Abnormal")
    counts = df["AI_Status"].value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    st.plotly_chart(px.pie(counts, names="Status", values="Count", hole=0.4), use_container_width=True)

    st.download_button("Download analyzed CSV", df.to_csv(index=False).encode("utf-8"),
                       "stp_explainable_results.csv", "text/csv")
else:
    st.info("Use the sidebar to upload your own data or run the demonstration dataset.")
    st.markdown("""
    **Novelty:** The system does not only flag abnormal data. It provides a likely reason,
    possible cause category, and recommended verification action for each flagged record.
    """)
