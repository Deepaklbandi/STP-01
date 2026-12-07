from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

app = FastAPI(title="STP Explainable AI API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Prototype only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Demo/reference limits only. Replace with plant-approved limits for your site.
SENSOR_RULES = {
    "do": {"display": "Dissolved Oxygen (DO)", "unit": "mg/L", "location": "Aeration Tank",
           "low": 2.0, "high": 4.0},
    "dissolved_oxygen": {"display": "Dissolved Oxygen (DO)", "unit": "mg/L", "location": "Aeration Tank",
           "low": 2.0, "high": 4.0},
    "ph": {"display": "pH", "unit": "", "location": "Treatment Tank",
           "low": 6.5, "high": 8.5},
    "turbidity": {"display": "Turbidity", "unit": "NTU", "location": "Outlet",
           "low": 0, "high": 50},
    "temperature": {"display": "Temperature", "unit": "°C", "location": "Treatment Process",
           "low": 15, "high": 40},
    "flow": {"display": "Flow Rate", "unit": "m³/h", "location": "Inlet / Process Line",
           "low": 0, "high": None},
    "cod": {"display": "COD", "unit": "mg/L", "location": "Influent / Process Stream",
           "low": 0, "high": 150},
    "bod": {"display": "BOD", "unit": "mg/L", "location": "Influent / Process Stream",
           "low": 0, "high": 50},
    "tss": {"display": "TSS", "unit": "mg/L", "location": "Treatment / Outlet Stream",
           "low": 0, "high": 100},
    "tn": {"display": "Total Nitrogen (TN)", "unit": "mg/L", "location": "Treatment Stream",
           "low": 0, "high": None},
    "tp": {"display": "Total Phosphorus (TP)", "unit": "mg/L", "location": "Treatment Stream",
           "low": 0, "high": None},
}

def sample_data():
    rng = np.random.default_rng(42)
    n = 100
    data = pd.DataFrame({
        "Timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "pH": rng.normal(7.2, 0.25, n).clip(6.5, 8.1),
        "Temperature_C": rng.normal(28, 1.5, n),
        "Turbidity_NTU": rng.normal(18, 4, n).clip(5, 35),
        "Dissolved_Oxygen_mg_L": rng.normal(3.2, 0.45, n).clip(2.1, 4.5),
        "Flow_m3_h": rng.normal(42, 5, n).clip(25, 60),
        "COD_mg_L": rng.normal(85, 12, n).clip(50, 120),
        "BOD_mg_L": rng.normal(28, 5, n).clip(12, 45),
        "TSS_mg_L": rng.normal(32, 6, n).clip(15, 50),
    })
    # Synthetic anomalies for demo visualization
    data.loc[15, "Dissolved_Oxygen_mg_L"] = 1.2
    data.loc[30, "Turbidity_NTU"] = 82
    data.loc[44, "pH"] = 5.3
    data.loc[62, "COD_mg_L"] = 210
    data.loc[78, "Flow_m3_h"] = 0
    return data

def get_sensor_rule(column):
    name = str(column).lower().replace("-", "_").replace(" ", "_")
    for key, rule in SENSOR_RULES.items():
        if key in name:
            return rule
    return {
        "display": str(column), "unit": "", "location": "Not specified",
        "low": None, "high": None
    }

def identify_reason(sensor_name, value, df, row_index):
    name = str(sensor_name).lower()
    rule = get_sensor_rule(sensor_name)
    low, high = rule["low"], rule["high"]

    # Limit-based explanation, where configured limits exist.
    if low is not None and value < low:
        reason = f"{rule['display']} is below the configured reference limit ({low} {rule['unit']}).".strip()
    elif high is not None and value > high:
        reason = f"{rule['display']} is above the configured reference limit ({high} {rule['unit']}).".strip()
    else:
        reason = f"{rule['display']} differs substantially from the learned data pattern."

    # Simple data-quality clues. These are indicators, not diagnoses.
    series = pd.to_numeric(df[sensor_name], errors="coerce").dropna()
    repeated = False
    if len(series) >= 5:
        tail = series.iloc[max(0, row_index-4):row_index+1]
        repeated = len(tail) >= 4 and tail.nunique() == 1

    if repeated:
        category = "Sensor malfunction / Communication-data problem"
        possible = "The value is repeated over several records; a stuck sensor or data transmission issue is possible."
        action = "Check sensor signal, data connection, timestamps, and verify with an independent measurement."
    elif ("do" in name or "dissolved_oxygen" in name) and value < 2:
        category = "Equipment problem / Sudden process change"
        possible = "Low DO may be related to aeration/process conditions, equipment, or sensor/calibration problems."
        action = "Verify the reading and inspect aeration equipment and process conditions."
    elif "ph" in name and (value < 6.5 or value > 8.5):
        category = "Unusual wastewater characteristics / Calibration problem"
        possible = "Wastewater composition may have changed, or the sensor may require calibration verification."
        action = "Confirm with a second measurement, check calibration, and review influent conditions."
    elif "turbidity" in name and value > 50:
        category = "Unusual wastewater characteristics / Process change"
        possible = "Higher suspended material, process change, or sensor fouling may explain the reading."
        action = "Verify the sensor and inspect sampling and treatment conditions."
    elif "cod" in name or "bod" in name:
        category = "Unusual wastewater characteristics"
        possible = "A change in organic loading or influent wastewater characteristics may be contributing."
        action = "Confirm by sample/lab testing and review incoming wastewater conditions."
    elif "flow" in name and value <= 0:
        category = "Equipment problem / Sensor malfunction"
        possible = "A pump interruption, flow sensor issue, or communication problem is possible."
        action = "Verify flow, check the instrument signal, and inspect relevant equipment."
    else:
        category = "Cause uncertain - investigation required"
        possible = "Possible sensor malfunction, calibration issue, process change, equipment issue, wastewater change, or communication problem."
        action = "Verify this reading, compare related sensors, and review process/equipment records."

    range_text = "Not configured"
    if low is not None and high is not None:
        range_text = f"{low}–{high} {rule['unit']}".strip()
    elif low is not None:
        range_text = f">= {low} {rule['unit']}".strip()
    elif high is not None:
        range_text = f"<= {high} {rule['unit']}".strip()

    return {
        "Reason": reason,
        "Cause_Category": category,
        "Possible_Cause": possible,
        "Recommended_Action": action,
        "Sensor_Label": rule["display"],
        "Location": rule["location"],
        "Reference_Range": range_text,
        "Unit": rule["unit"],
    }

def process_data(df):
    df = df.copy()
    if df.empty:
        raise ValueError("File has no rows.")

    # Select usable numeric columns; exclude time/date/identifier columns.
    features = []
    for col in df.columns:
        lower = str(col).lower()
        if any(word in lower for word in ["timestamp", "date", "time", "id", "serial", "index"]):
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() >= 3 and converted.nunique(dropna=True) > 1:
            df[col] = converted
            features.append(col)

    if len(features) < 2:
        raise ValueError("Please provide at least two usable numeric sensor columns.")

    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    df[features] = df[features].fillna(df[features].median()).fillna(0)

    model = IsolationForest(
        n_estimators=150,
        contamination=0.08 if len(df) >= 25 else "auto",
        random_state=42
    )
    predictions = model.fit_predict(df[features])
    scores = model.decision_function(df[features])
    df["AI_Status"] = np.where(predictions == -1, "Abnormal", "Normal")
    df["Anomaly_Score"] = (-scores).round(5)

    extra_cols = ["Main_Sensor", "Sensor_Label", "Location", "Reference_Range",
                  "Reason", "Cause_Category", "Possible_Cause", "Recommended_Action"]
    for c in extra_cols:
        df[c] = ""

    for idx in df.index:
        if df.at[idx, "AI_Status"] != "Abnormal":
            continue
        # Identify feature with largest standardized deviation from its dataset median.
        deviation = {}
        for col in features:
            median = df[col].median()
            sd = df[col].std()
            deviation[col] = abs(df.at[idx, col] - median) / (sd if sd and not np.isnan(sd) else 1)
        sensor = max(deviation, key=deviation.get)
        explanation = identify_reason(sensor, float(df.at[idx, sensor]), df, int(idx))
        df.at[idx, "Main_Sensor"] = sensor
        for key, val in explanation.items():
            df.at[idx, key] = val

    abnormal_idx = df.index[df["AI_Status"] == "Abnormal"]
    df["Severity"] = "Normal"
    if len(abnormal_idx):
        vals = df.loc[abnormal_idx, "Anomaly_Score"]
        threshold = vals.quantile(0.75) if len(vals) > 1 else vals.iloc[0]
        df.loc[abnormal_idx, "Severity"] = np.where(vals >= threshold, "High", "Moderate")

    return df, features

@app.get("/")
def home():
    return {"message": "Explainable STP Anomaly Detection API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/sample")
def sample():
    return sample_data().to_dict(orient="records")

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    content = await file.read()
    name = (file.filename or "").lower()
    try:
        if name.endswith(".csv"):
            df = pd.read_csv(BytesIO(content))
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Upload a CSV or Excel file.")
        result, features = process_data(df)
    except HTTPException:
        raise
    except Exception as ex:
        raise HTTPException(status_code=400, detail=f"Unable to analyze file: {ex}")

    abnormal = result[result["AI_Status"] == "Abnormal"]
    return {
        "rows_processed": int(len(result)),
        "normal_count": int((result["AI_Status"] == "Normal").sum()),
        "anomaly_count": int(len(abnormal)),
        "anomaly_percentage": round(len(abnormal) * 100 / max(len(result), 1), 2),
        "features_used": features,
        "records": result.replace({np.nan: None}).to_dict(orient="records")
    }
