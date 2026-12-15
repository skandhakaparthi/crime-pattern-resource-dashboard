# Crime Pattern & Public-Safety Resource Dashboard

An interactive, state-level dashboard for exploring registered crime data, historical patterns, and transparent resource-planning indicators. It does **not** predict crime, profile individuals, or recommend enforcement actions.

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

The year column is optional for population data. State names are normalized, invalid crime rows are reported in Data Management and excluded from calculations, and duplicate crime records are summed. Uploaded files are processed for the current session.

## Dashboard features

- Overview KPIs and priority ranking
- Year-over-year changes for cases and pooled rates, plus a filtered overview CSV export
- Overview coverage counts and filter-aware highest / lowest rate indicators
- On-dashboard side-by-side state comparison with current-year metrics and historical trends
- Historical trends with selectable year ranges, state comparisons, period-change summaries, Mann-Kendall screening, and CSV export
- Crime category totals, shares, trends, and comparison with the previous available year
- State-level details and priority-score explanation
- Interactive India state/UT choropleth for cases, rates per lakh, or priority scores; click a region to open state analysis
- Robust-MAD or rolling z-score anomaly screening by state and category, with CSV export
- Deterministic state-pattern clustering, PCA-style visualization, similarity ranking, and CSV export
- Adjustable trend, severity, and rate weights, with rank sensitivity comparison
- Hypothetical equal, score-proportional, and custom budget-allocation scenarios, saved for the session and downloadable
- CSV upload with row-level validation issues, data provenance, and a downloadable quality report
- Filtered PDF report generation
- Local, controlled dashboard Q&A; optional Gemini explanation requires `GEMINI_API_KEY` and explicit per-question consent

## Geographic data attribution

The Streamlit choropleth uses simplified India ADM1 GeoJSON from geoBoundaries.
The source is credited to the DataMeet India community and is licensed under
Creative Commons Attribution 2.5 India (CC BY 2.5 IN). See
[`backend/data/ATTRIBUTION.txt`](backend/data/ATTRIBUTION.txt). The published
boundary vintage is 2011; it may not align with later administrative changes
or all user-uploaded state names. Map values are administrative aggregates,
not precise crime locations.

## Resource-priority score

`Score = 0.30 × Trend + 0.30 × Severity + 0.40 × Rate` by default. Weights can be adjusted in the dashboard and are normalized to sum to 1.

- **Trend:** average annual percent change through the selected year.
- **Severity:** case-weighted average of provisional category weights.
- **Rate:** cases per lakh population.

Components are min-max scaled from 0 to 100. Missing components are dropped and remaining weights renormalized. This is a provisional planning indicator, **not a validated prediction**.

## Optional Gemini explanation

The assistant can answer supported questions locally from computed aggregates.
If the user checks the Gemini-consent option, only the question and those
computed aggregate facts are sent to Google's Gemini API; raw uploaded rows
are not sent. Configure `GEMINI_API_KEY` in Streamlit Community Cloud secrets
or the server environment, and never commit the key. `GEMINI_MODEL` may
optionally select a model; the default is `gemini-2.5-flash`. Without a key,
local deterministic answers remain available.

## Tests

Run the Streamlit tests from the repository root:

```powershell
python -m unittest discover -s tests -p "test_streamlit_app.py"
```
