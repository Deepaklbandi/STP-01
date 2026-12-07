# STP Explainable AI Prototype

## Files
- `backend/main.py`: FastAPI API + Isolation Forest + explanation logic
- `frontend/app.py`: Streamlit dashboard
- `dataset/sample_stp_data.csv`: demonstration data
- `requirements.txt`: dependencies

## Windows setup (recommended: VS Code Command Prompt terminal)

From project folder:

```bat
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

## Run backend (Terminal 1)

```bat
venv\Scripts\activate.bat
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to see the API.

## Run frontend (Terminal 2)

```bat
venv\Scripts\activate.bat
streamlit run frontend/app.py
```

Open the URL Streamlit prints, normally `http://localhost:8501`.

## Demo
Click **Run sample demonstration** in the dashboard.

## Your dataset
Upload CSV or Excel. Each row should represent one timestamp/record, with numeric sensor columns. Examples:
`Timestamp, pH, Temperature_C, Turbidity_NTU, Dissolved_Oxygen_mg_L, Flow_m3_h, COD_mg_L, BOD_mg_L, TSS_mg_L`

## Important
The reference limits in the code are demonstration values, not universal STP limits. Replace with plant-specific limits approved by your project guide/STP professionals. AI explanations are possible causes, not confirmed fault diagnoses. Validate before operational use.
