# Crime Pattern & Public-Safety Resource Dashboard

An interactive, state-level dashboard for exploring registered crime data and a transparent resource-priority indicator. It does **not** predict crime or profile individuals.

## Streamlit deployment

The Streamlit app is `streamlit_app.py` and is designed to deploy directly from the repository root.
Live app: https://crime-pattern-resource-dashboard.streamlit.app/

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app** and connect the repository.
3. Set the main file path to `streamlit_app.py`, then deploy.

The root `requirements.txt` is used by Streamlit Cloud. The app has been deployed with Python 3.14.11. It starts with included synthetic demonstration data; users can upload crime and/or population CSVs from the sidebar.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The original React + Vite frontend and FastAPI API are retained:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

## Data

`backend/data/sample_crime.csv` and `sample_population.csv` contain **synthetic demonstration data, not NCRB data**. The app marks this in the interface.

Crime CSV, long format:

```csv
state,year,category,cases
Kerala,2021,Murder,330
```

Wide format (`state,year,Murder,Theft,...`) is also supported, as are common column aliases and an optional `population` column.

Population CSV:

```csv
state,year,population
Kerala,2021,35699443
```

The year column is optional. State names are normalized, invalid rows dropped, and duplicates summed for crime data.

## Dashboard features

- Overview KPIs and priority ranking
- Year-over-year changes for cases and pooled rates, plus a filtered overview CSV export
- On-dashboard side-by-side state comparison with current-year metrics and historical trends
- Historical trends with selectable year ranges, state comparisons, period-change summaries, and CSV export
- Crime category totals and trends
- State-level details and priority-score explanation
- Approximate state-center map markers (not boundary geometry)
- Adjustable trend, severity, and rate weights
- CSV upload and data-quality notes

## Resource-priority score

`Score = 0.30 × Trend + 0.30 × Severity + 0.40 × Rate` by default. Weights can be adjusted in the dashboard and are normalized to sum to 1.

- **Trend:** average annual percent change through the selected year.
- **Severity:** case-weighted average of provisional category weights.
- **Rate:** cases per lakh population.

Components are min-max scaled from 0 to 100. Missing components are dropped and remaining weights renormalized. This is a provisional planning indicator, **not a validated prediction**.
