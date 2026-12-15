from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import httpx

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

import data_processor as dp  # noqa: E402
from analytics import (  # noqa: E402
    allocate_resources,
    build_state_features,
    cluster_state_patterns,
    detect_anomalies,
    find_similar_states,
    mann_kendall_test,
)
from priority_score import DEFAULT_WEIGHTS, compute_priority, normalise_weights  # noqa: E402


STATE_CENTERS = {
    "Andaman and Nicobar Islands": (11.7401, 92.6586),
    "Andhra Pradesh": (15.9129, 79.7400),
    "Arunachal Pradesh": (28.2180, 94.7278),
    "Assam": (26.2006, 92.9376),
    "Bihar": (25.0961, 85.3131),
    "Chandigarh": (30.7333, 76.7794),
    "Chhattisgarh": (21.2787, 81.8661),
    "Dadra and Nagar Haveli": (20.1809, 73.0169),
    "Daman and Diu": (20.4283, 72.8397),
    "Delhi": (28.7041, 77.1025),
    "Goa": (15.2993, 74.1240),
    "Gujarat": (22.2587, 71.1924),
    "Haryana": (29.0588, 76.0856),
    "Himachal Pradesh": (31.1048, 77.1733),
    "Jammu and Kashmir": (33.7782, 76.5762),
    "Jharkhand": (23.6102, 85.2799),
    "Karnataka": (15.3173, 75.7139),
    "Kerala": (10.8505, 76.2711),
    "Ladakh": (34.1526, 77.5770),
    "Lakshadweep": (10.5667, 72.6417),
    "Madhya Pradesh": (22.9734, 78.6569),
    "Maharashtra": (19.7515, 75.7139),
    "Manipur": (24.6637, 93.9063),
    "Meghalaya": (25.4670, 91.3662),
    "Mizoram": (23.1645, 92.9376),
    "Nagaland": (26.1584, 94.5624),
    "Odisha": (20.9517, 85.0985),
    "Puducherry": (11.9416, 79.8083),
    "Punjab": (31.1471, 75.3412),
    "Rajasthan": (27.0238, 74.2179),
    "Sikkim": (27.533, 88.5122),
    "Tamil Nadu": (11.1271, 78.6569),
    "Telangana": (18.1124, 79.0193),
    "Tripura": (23.9408, 91.9882),
    "Uttar Pradesh": (26.8467, 80.9462),
    "Uttarakhand": (30.0668, 79.0193),
    "West Bengal": (22.9868, 87.855),
}
CHART_COLORS = [
    "#117A70",
    "#B77A2D",
    "#4F6F8F",
    "#78628A",
    "#6E855E",
    "#C3634A",
    "#3B7A8F",
    "#806B45",
]
MAP_COLORS = [
    [219, 237, 232, 230],
    [149, 204, 189, 235],
    [81, 163, 145, 240],
    [31, 112, 101, 245],
    [23, 56, 50, 250],
]
MAP_MISSING_COLOR = [191, 199, 194, 210]

def load_default_dataset() -> dp.Dataset:
    return dp.load_default()


def get_dataset() -> dp.Dataset:
    if "dataset" not in st.session_state:
        st.session_state.dataset = load_default_dataset()
    return st.session_state.dataset


def number(value: object, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def metric_delta(current: object, previous: object, previous_year: int | None) -> str | None:
    if previous_year is None or pd.isna(current) or pd.isna(previous):
        return None
    previous_value = float(previous)
    if previous_value == 0:
        return None
    percent = (float(current) - previous_value) / abs(previous_value) * 100
    return f"{percent:+.1f}% vs {previous_year}"


def build_overview_export(
    current: pd.DataFrame,
    dataset: dp.Dataset,
    category: str | None,
) -> pd.DataFrame:
    report = current[["state", "year", "cases", "population", "rate"]].copy()
    report = report.rename(
        columns={
            "cases": "registered_cases",
            "rate": "rate_per_lakh",
        }
    )
    report.insert(2, "crime_category", category or "All categories")
    report["data_source"] = dataset.label
    report["synthetic_demo_data"] = dataset.synthetic
    return report


def chart_colors(count: int) -> list[str]:
    return [CHART_COLORS[index % len(CHART_COLORS)] for index in range(count)]


def apply_dashboard_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --atlas-paper: #F3F6F2;
            --atlas-white: #FFFFFF;
            --atlas-evergreen: #173832;
            --atlas-ink: #1D2D28;
            --atlas-teal: #117A70;
            --atlas-brass: #B77A2D;
            --atlas-rule: #C8D4CD;
            --atlas-muted: #586A63;
        }
        [data-testid="stAppViewContainer"] {
            background: var(--atlas-paper);
            color: var(--atlas-ink);
            font-family: "Aptos", "Segoe UI Variable", "Segoe UI", sans-serif;
            font-variant-numeric: tabular-nums;
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: var(--atlas-evergreen);
            border-right: 1px solid #2E514A;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #EAF2ED;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: var(--atlas-white);
            border-color: #9BAFA5;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] * {
            color: var(--atlas-ink);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 4px;
            padding: 0.28rem 0.45rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child {
            background: transparent !important;
            border-color: #AFC7BD !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:not([data-selected="true"]) > div > div:first-child > div {
            background: transparent !important;
        }
        .main .block-container {
            max-width: 1560px;
            padding: 2.1rem clamp(1.25rem, 3.5vw, 3.25rem) 3rem;
        }
        main h1 {
            color: var(--atlas-evergreen);
            font-size: clamp(1.9rem, 3vw, 2.55rem);
            font-weight: 650;
            letter-spacing: -0.045em;
            line-height: 1.12;
            margin-bottom: 0.35rem;
        }
        main h2 {
            border-left: 3px solid var(--atlas-teal);
            color: var(--atlas-evergreen);
            font-size: 1.35rem;
            font-weight: 620;
            letter-spacing: -0.025em;
            padding-left: 0.7rem;
        }
        main h3 {
            color: var(--atlas-evergreen);
            font-size: 1.15rem;
            font-weight: 620;
            line-height: 1.3;
        }
        [data-testid="stCaptionContainer"] {
            color: var(--atlas-muted);
        }
        main [data-testid="stMetric"] {
            background: transparent;
            border-left: 1px solid var(--atlas-rule);
            padding: 0.25rem 0.9rem;
        }
        main [data-testid="stHorizontalBlock"] > div:first-child [data-testid="stMetric"] {
            border-left: 0;
            padding-left: 0.1rem;
        }
        [data-testid="stMetricLabel"] {
            color: var(--atlas-muted);
            font-size: 0.88rem;
            font-weight: 550;
        }
        [data-testid="stMetricValue"] {
            color: var(--atlas-evergreen);
            font-size: clamp(1.2rem, 1.55vw, 1.4rem);
            font-weight: 650;
            letter-spacing: -0.035em;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #D7E1DA;
            border-radius: 5px;
            overflow: hidden;
        }
        [data-testid="stDownloadButton"] button {
            background: var(--atlas-teal);
            border: 1px solid var(--atlas-teal);
            color: var(--atlas-white);
        }
        [data-testid="stDownloadButton"] button:hover {
            background: var(--atlas-evergreen);
            border-color: var(--atlas-evergreen);
            color: var(--atlas-white);
        }
        button:focus-visible,
        input:focus-visible,
        [role="combobox"]:focus-visible {
            outline: 3px solid var(--atlas-brass) !important;
            outline-offset: 2px;
        }
        [data-testid="stRadioOption"]:focus-within {
            outline: 3px solid var(--atlas-brass);
            outline-offset: 2px;
        }
        @media (max-width: 640px) {
            .main .block-container {
                padding: 1.4rem 1rem 2rem;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            *,
            *::before,
            *::after {
                scroll-behavior: auto !important;
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_priority_disclaimer() -> None:
    st.caption("Exploratory planning score · Provisional weights; not a validated prediction.")


def build_trend_comparison(
    state_year: pd.DataFrame,
    column: str,
    selected_states: list[str],
    start_year: int,
    end_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    period = state_year[state_year["year"].between(start_year, end_year)]
    if selected_states:
        selected = period[period["state"].isin(selected_states)]
        chart = selected.pivot(index="year", columns="state", values=column)
        comparison_states = selected_states
        comparison_data = state_year[state_year["state"].isin(selected_states)]
    else:
        if column == "rate":
            valid = period[period["population"].notna()]
            cases = valid.groupby("year")["cases"].sum()
            population = valid.groupby("year")["population"].sum()
            chart = (cases / population * dp.LAKH).to_frame("India (pooled rate)")
            comparison_data = state_year[state_year["population"].notna()]
        else:
            chart = period.groupby("year")["cases"].sum().to_frame("India (all states)")
            comparison_data = state_year
        comparison_states = [chart.columns[0]]

    chart = chart.reset_index()
    rows = []
    for state_name in comparison_states:
        if selected_states:
            values = comparison_data[comparison_data["state"] == state_name].set_index("year")[column]
        elif column == "rate":
            valid = comparison_data[comparison_data["population"].notna()]
            cases = valid.groupby("year")["cases"].sum()
            population = valid.groupby("year")["population"].sum()
            values = cases / population * dp.LAKH
        else:
            values = comparison_data.groupby("year")["cases"].sum()

        start_value = values.get(start_year, float("nan"))
        end_value = values.get(end_year, float("nan"))
        has_endpoints = pd.notna(start_value) and pd.notna(end_value)
        change = end_value - start_value if has_endpoints else float("nan")
        pct_change = (
            change / start_value * 100
            if has_endpoints and start_value != 0
            else float("nan")
        )
        rows.append(
            {
                "State / area": state_name,
                f"{start_year}": start_value,
                f"{end_year}": end_value,
                "Absolute change": change,
                "Change (%)": pct_change,
            }
        )
    return chart, pd.DataFrame(rows)


def build_state_comparison(
    dataset: dp.Dataset,
    first_state: str,
    second_state: str,
    year: int,
    category: str | None,
) -> pd.DataFrame:
    data = dataset.state_year(category)
    selected = data[(data["year"] == year) & data["state"].isin([first_state, second_state])]
    return selected.set_index("state").reindex([first_state, second_state]).rename_axis("state").reset_index()


def priority(dataset: dp.Dataset, year: int, weights: dict | None = None) -> pd.DataFrame:
    return compute_priority(dataset.state_year(), dataset.crime, year, weights)


def upload_datasets(dataset: dp.Dataset, crime_file, population_file) -> dp.Dataset:
    crime, population, notes = dataset.crime, dataset.pop, dataset.notes
    label, synthetic = dataset.label, dataset.synthetic
    quality_reports: list[pd.DataFrame] = []
    source_files: list[str] = []
    source_rows = 0

    if crime_file is not None:
        if len(crime_file.getvalue()) > 20 * 1024 * 1024:
            raise dp.DataError("Crime CSV exceeds the 20 MB upload limit.")
        raw = dp.read_csv_bytes(crime_file.getvalue())
        crime_quality = dp.inspect_crime_upload(raw)
        crime_quality.insert(0, "source_file", crime_file.name)
        quality_reports.append(crime_quality)
        source_files.append(crime_file.name)
        source_rows += len(raw)
        crime, uploaded_population, notes = dp.parse_crime(raw)
        if uploaded_population is not None:
            population = uploaded_population
        elif population is not None and not set(crime["state"]) & set(population["state"]):
            population = None
        label, synthetic = f"Uploaded: {crime_file.name}", False

    if population_file is not None:
        if len(population_file.getvalue()) > 20 * 1024 * 1024:
            raise dp.DataError("Population CSV exceeds the 20 MB upload limit.")
        raw_population = dp.read_csv_bytes(population_file.getvalue())
        population_quality = dp.inspect_population_upload(raw_population)
        population_quality.insert(0, "source_file", population_file.name)
        quality_reports.append(population_quality)
        source_files.append(population_file.name)
        source_rows += len(raw_population)
        population = dp.parse_population(raw_population)

    if crime_file is None and population_file is None:
        raise dp.DataError("Choose at least one CSV file to upload.")

    quality_report = (
        pd.concat(quality_reports, ignore_index=True)
        if quality_reports
        else pd.DataFrame(
            columns=["source_file", "source_row", "field", "issue", "severity", "value"]
        )
    )
    return dp.Dataset(
        crime,
        population,
        label,
        synthetic,
        notes,
        quality_report=quality_report,
        source_rows=source_rows or len(crime),
        provenance={
            "files": source_files,
            "uploaded_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def render_sidebar(dataset: dp.Dataset) -> tuple[str, int, str | None, str | None]:
    st.sidebar.title("Crime & Public Safety")
    if dataset.synthetic:
        st.sidebar.markdown(
            """
            <div style="display:inline-flex;gap:.45rem;align-items:center;margin:.15rem 0 .65rem;
                        padding:.3rem .6rem;border:1px solid #d97706;border-radius:999px;
                        color:#fcd9a5;background:#d9770618;font-size:.72rem">
              <strong style="letter-spacing:.06em">DEMO DATA</strong>
              <span>synthetic · not NCRB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.caption(dataset.label)

    page = st.sidebar.radio(
        "Dashboard",
        [
            "Overview",
            "Crime Trends",
            "Crime Categories",
            "State Analysis",
            "State Map",
            "Anomaly Detection",
            "Pattern Discovery",
            "Resource Priority",
            "Allocation Simulator",
            "Data Management",
            "Report Generator",
            "AI Dashboard Assistant",
            "About",
        ],
        key="dashboard_page",
    )
    st.sidebar.divider()
    st.sidebar.header("Filters")
    year = st.sidebar.selectbox("Year", dataset.years, index=len(dataset.years) - 1)
    state_options = ["All states", *dataset.states]
    if st.session_state.get("state_filter") not in state_options:
        st.session_state["state_filter"] = "All states"
    state = st.sidebar.selectbox(
        "State / UT", state_options, key="state_filter"
    )
    category = st.sidebar.selectbox("Crime category", ["All categories", *dataset.categories])
    selected_state = None if state == "All states" else state
    selected_category = None if category == "All categories" else category

    st.sidebar.divider()
    with st.sidebar.expander("Upload CSV data"):
        st.caption("Upload a crime CSV, population CSV, or both. Files are held in this session.")
        with st.form("dataset_upload", clear_on_submit=True):
            crime_file = st.file_uploader("Crime data", type=["csv"], key="crime_upload")
            population_file = st.file_uploader("Population data", type=["csv"], key="population_upload")
            submitted = st.form_submit_button("Load dataset", width="stretch")
        if submitted:
            try:
                st.session_state.dataset = upload_datasets(dataset, crime_file, population_file)
                st.sidebar.success("Dataset loaded.")
                st.rerun()
            except dp.DataError as exc:
                st.sidebar.error(str(exc))
            except (OSError, UnicodeError, pd.errors.ParserError) as exc:
                st.sidebar.error(f"Could not load the CSV: {exc}")

    return page, year, selected_state, selected_category


def render_overview(dataset: dp.Dataset, year: int, state: str | None, category: str | None) -> None:
    st.title("Crime patterns across states")
    st.caption("Registered cases, population-adjusted rates, and public-safety planning indicators.")
    filtered = dataset.state_year(category)
    current = filtered[filtered["year"] == year]
    if state:
        current = current[current["state"] == state]
    total_cases = current["cases"].sum()
    has_population = current["population"].notna()
    population_total = current.loc[has_population, "population"].sum()
    cases_with_population = current.loc[has_population, "cases"].sum()
    avg_rate = dp.safe_rate(pd.Series([cases_with_population]), pd.Series([population_total])).iloc[0]

    year_index = dataset.years.index(year)
    previous_year = dataset.years[year_index - 1] if year_index > 0 else None
    previous = filtered[filtered["year"] == previous_year] if previous_year is not None else filtered.iloc[0:0]
    if state:
        previous = previous[previous["state"] == state]
    previous_cases = previous["cases"].sum() if not previous.empty else None
    previous_with_population = previous[previous["population"].notna()]
    previous_population = previous_with_population["population"].sum()
    previous_cases_with_population = previous_with_population["cases"].sum()
    previous_rate = (
        dp.safe_rate(
            pd.Series([previous_cases_with_population]),
            pd.Series([previous_population]),
        ).iloc[0]
        if not previous.empty
        else None
    )

    rates = filtered[(filtered["year"] == year) & filtered["rate"].notna()]
    if state:
        rates = rates[rates["state"] == state]
    top_rate = rates.sort_values("rate", ascending=False).head(1)
    bottom_rate = rates.sort_values("rate", ascending=True).head(1)
    ranking = priority(dataset, year)
    priority_scope = ranking.dropna(subset=["priority_score"])
    if state:
        priority_scope = priority_scope[priority_scope["state"] == state]
    top_priority = priority_scope.head(1)

    kpis = st.columns([1.1, 0.9, 1.15, 1.1, 1.1])
    kpis[0].metric(
        "Registered cases",
        number(total_cases),
        metric_delta(total_cases, previous_cases, previous_year),
        delta_color="off",
    )
    kpis[1].metric(
        "Pooled rate / lakh",
        number(avg_rate, 1),
        metric_delta(avg_rate, previous_rate, previous_year),
        delta_color="off",
    )
    kpis[2].metric(
        "Highest crime rate",
        top_rate.iloc[0]["state"] if not top_rate.empty else "—",
        f"{number(top_rate.iloc[0]['rate'], 1)} per lakh" if not top_rate.empty else None,
    )
    kpis[3].metric(
        "Highest priority",
        top_priority.iloc[0]["state"] if not top_priority.empty else "—",
        f"Score {number(top_priority.iloc[0]['priority_score'], 1)}" if not top_priority.empty else None,
    )
    kpis[4].metric(
        "Lowest crime rate",
        bottom_rate.iloc[0]["state"] if not bottom_rate.empty else "—",
        f"{number(bottom_rate.iloc[0]['rate'], 1)} per lakh" if not bottom_rate.empty else None,
    )
    selected_crime = dataset.crime[dataset.crime["year"] == year]
    if state:
        selected_crime = selected_crime[selected_crime["state"] == state]
    if category:
        selected_crime = selected_crime[selected_crime["category"] == category]
    coverage = st.columns(4)
    coverage[0].metric("States / UTs in selection", current["state"].nunique())
    coverage[1].metric("Categories in selection", selected_crime["category"].nunique())
    coverage[2].metric("State-year records", len(current))
    coverage[3].metric(
        "Population coverage",
        f"{current['population'].notna().mean() * 100:.1f}%" if not current.empty else "—",
    )
    if category:
        st.caption("Priority scores use all crime categories and the default weights.")

    left, right = st.columns([1.5, 1])
    with left:
        st.header("Crime trend")
        series = filtered if not state else filtered[filtered["state"] == state]
        trend = series.groupby("year", as_index=False)["cases"].sum().set_index("year")
        st.line_chart(
            trend.reset_index(),
            x="year",
            y="cases",
            y_label="Registered cases",
            color=CHART_COLORS[0],
            alt=f"Registered case trend from {dataset.years[0]} to {dataset.years[-1]}.",
        )
    with right:
        st.header(f"Category totals · {year}")
        crime_year = dataset.crime[dataset.crime["year"] == year]
        if state:
            crime_year = crime_year[crime_year["state"] == state]
        if category:
            crime_year = crime_year[crime_year["category"] == category]
        categories = crime_year.groupby("category")["cases"].sum().sort_values(ascending=False)
        if categories.empty:
            st.info("No category data for this selection.")
        else:
            st.bar_chart(
                categories,
                horizontal=True,
                color=CHART_COLORS[0],
                alt=f"Registered crime totals by category for {year}.",
            )

    st.header("Compare two states")
    if len(dataset.states) < 2:
        st.info("Upload a dataset containing at least two states to compare them.")
    else:
        first_column, second_column = st.columns(2)
        first_state = first_column.selectbox(
            "First state / UT",
            dataset.states,
            index=0,
            key="overview_compare_first",
        )
        second_state = second_column.selectbox(
            "Second state / UT",
            dataset.states,
            index=1,
            key="overview_compare_second",
        )
        if first_state == second_state:
            st.info("Choose two different states to compare.")
        else:
            st.caption(
                f"Year: {year} · Category: {category or 'All categories'}. "
                "The sidebar state filter does not affect this comparison."
            )
            comparison = build_state_comparison(
                dataset, first_state, second_state, year, category
            ).set_index("state")
            state_columns = st.columns(2)
            for column, state_name in zip(state_columns, [first_state, second_state]):
                row = comparison.loc[state_name]
                with column:
                    st.subheader(state_name)
                    metrics = st.columns(3)
                    metrics[0].metric("Registered cases", number(row["cases"]))
                    metrics[1].metric("Population", number(row["population"]))
                    metrics[2].metric("Rate / lakh", number(row["rate"], 1))

            trend_chart, _ = build_trend_comparison(
                filtered,
                "cases",
                [first_state, second_state],
                dataset.years[0],
                dataset.years[-1],
            )
            st.line_chart(
                trend_chart,
                x="year",
                y=[first_state, second_state],
                y_label="Registered cases",
                color=CHART_COLORS[:2],
                alt=(
                    f"Registered case trends for {first_state} and {second_state} "
                    f"from {dataset.years[0]} to {dataset.years[-1]}."
                ),
            )

    st.header("Priority ranking")
    show_priority_disclaimer()
    ranking_view = ranking[["rank", "state", "priority_score", "priority_level"]].copy()
    st.dataframe(ranking_view, hide_index=True, width="stretch")
    report = build_overview_export(current, dataset, category)
    st.download_button(
        "Download current overview CSV",
        report.to_csv(index=False).encode("utf-8"),
        file_name=f"crime-overview-{year}.csv",
        mime="text/csv",
        disabled=report.empty,
    )
    st.caption("The export follows the selected year, state, and crime category.")


def render_trends(dataset: dp.Dataset, category: str | None) -> None:
    st.title("Crime Trends")
    metric = st.radio("Metric", ["Registered cases", "Rate per lakh"], horizontal=True)
    if metric == "Rate per lakh" and not dataset.has_population:
        st.warning("Rate charts need population data.")
        return
    selected_states = st.multiselect("Compare states (leave empty for national total)", dataset.states)
    sy = dataset.state_year(category)
    column = "cases" if metric == "Registered cases" else "rate"
    if len(dataset.years) > 1:
        year_range = st.select_slider(
            "Year range",
            options=dataset.years,
            value=(dataset.years[0], dataset.years[-1]),
        )
    else:
        year_range = (dataset.years[0], dataset.years[0])
        st.caption(f"Dataset year: {dataset.years[0]}")
    start_year, end_year = year_range
    chart, comparison = build_trend_comparison(
        sy, column, selected_states, start_year, end_year
    )
    chart_columns = chart.columns[chart.columns != "year"].tolist()
    if not chart_columns or not chart[chart_columns].notna().any().any():
        st.info("No trend data is available for this selection.")
        return
    colors = chart_colors(len(chart_columns))
    st.line_chart(
        chart,
        x="year",
        y=chart_columns,
        y_label=metric,
        color=colors[0] if len(colors) == 1 else colors,
        alt=(
            f"{metric} trend for {', '.join(selected_states) if selected_states else 'India'} "
            f"from {start_year} to {end_year}."
        ),
    )
    st.header("Period comparison")
    st.caption(
        f"{metric} · {start_year} to {end_year}. National rates use pooled cases "
        "and population for states with population data."
        if not selected_states and column == "rate"
        else f"{metric} · {start_year} to {end_year}."
    )
    display_comparison = comparison.copy()
    decimals = 0 if column == "cases" else 1
    for value_column in (str(start_year), str(end_year), "Absolute change"):
        display_comparison[value_column] = display_comparison[value_column].map(
            lambda value: number(value, decimals)
        )
    display_comparison["Change (%)"] = display_comparison["Change (%)"].map(
        lambda value: f"{number(value, 1)}%" if pd.notna(value) else "—"
    )
    st.dataframe(display_comparison, hide_index=True, width="stretch")
    st.header("Monotonic trend test")
    st.caption(
        "Mann-Kendall screening uses available observations in the selected range. "
        "It tests monotonic association, not causation; fewer than five observations "
        "are reported as insufficient."
    )
    trend_rows = []
    for series_name in chart_columns:
        test = mann_kendall_test(chart.set_index("year")[series_name])
        trend_rows.append(
            {
                "Series": series_name,
                "Observations": test["observations"],
                "Direction": test["direction"],
                "Kendall tau": test["kendall_tau"],
                "p-value": test["p_value"],
                "Significant at 0.05": (
                    "Yes" if test["significant"] else "No"
                    if test["observations"] >= 5
                    else "Not tested"
                ),
            }
        )
    trend_test = pd.DataFrame(trend_rows)
    if not trend_test.empty:
        st.dataframe(trend_test, hide_index=True, width="stretch")
    st.download_button(
        "Download comparison CSV",
        comparison.to_csv(index=False).encode("utf-8"),
        file_name="crime-trend-comparison.csv",
        mime="text/csv",
    )


def render_categories(
    dataset: dp.Dataset,
    year: int,
    state: str | None,
    category: str | None,
) -> None:
    st.title("Crime Categories")
    crime = dataset.crime[dataset.crime["year"] == year]
    if state:
        crime = crime[crime["state"] == state]
    if category:
        crime = crime[crime["category"] == category]
    totals = crime.groupby("category", as_index=False)["cases"].sum().sort_values("cases", ascending=False)
    if not totals.empty and totals["cases"].sum() > 0:
        totals["Share (%)"] = totals["cases"] / totals["cases"].sum() * 100
    left, right = st.columns(2)
    with left:
        st.header(f"Category totals · {year}")
        if not totals.empty:
            st.bar_chart(
                totals.set_index("category")["cases"],
                horizontal=True,
                color=CHART_COLORS[0],
                alt=f"Registered crime totals by category for {year}.",
            )
        else:
            st.info("No category data for this selection.")
    with right:
        st.header("Category trend")
        history = dataset.crime
        if state:
            history = history[history["state"] == state]
        if category:
            history = history[history["category"] == category]
        chart = history.pivot_table(index="year", columns="category", values="cases", aggfunc="sum").fillna(0)
        chart = chart.reset_index()
        trend_columns = chart.columns[chart.columns != "year"].tolist()
        colors = chart_colors(len(trend_columns))
        st.line_chart(
            chart,
            x="year",
            y=trend_columns,
            color=colors[0] if len(colors) == 1 else colors,
            alt=f"Crime category trends from {dataset.years[0]} to {dataset.years[-1]}.",
        )
    st.dataframe(totals, hide_index=True, width="stretch")
    if len(dataset.years) > 1:
        previous_year = dataset.years[dataset.years.index(year) - 1] if year != dataset.years[0] else None
        if previous_year is not None:
            previous = dataset.crime[dataset.crime["year"] == previous_year]
            if state:
                previous = previous[previous["state"] == state]
            if category:
                previous = previous[previous["category"] == category]
            prior_totals = previous.groupby("category")["cases"].sum()
            changes = totals[["category", "cases"]].copy()
            changes["previous_available_year"] = changes["category"].map(prior_totals)
            changes["absolute_change"] = changes["cases"] - changes["previous_available_year"]
            changes["change_percent"] = np.where(
                changes["previous_available_year"] > 0,
                changes["absolute_change"] / changes["previous_available_year"] * 100,
                np.nan,
            )
            st.header(f"Change vs {previous_year}")
            st.caption("Percentage change is omitted when the earlier count is zero or missing.")
            st.dataframe(
                changes.sort_values("change_percent", ascending=False, na_position="last"),
                hide_index=True,
                width="stretch",
            )


def render_state(dataset: dp.Dataset, year: int, state: str | None) -> None:
    st.title("State Analysis")
    selected = state or dataset.states[0]
    st.caption(f"Detailed view for {selected}. Change the state using the sidebar filter.")
    sy = dataset.state_year()
    row = sy[(sy["state"] == selected) & (sy["year"] == year)]
    if row.empty:
        st.info("No data for this state and year.")
        return
    row = row.iloc[0]
    state_priority = priority(dataset, year)
    state_priority = state_priority[state_priority["state"] == selected]
    columns = st.columns(4)
    columns[0].metric("Registered cases", number(row["cases"]))
    columns[1].metric("Population", number(row["population"]))
    columns[2].metric("Crime rate / lakh", number(row["rate"], 1))
    columns[3].metric(
        "Priority score",
        number(state_priority.iloc[0]["priority_score"], 1) if not state_priority.empty else "—",
        state_priority.iloc[0]["priority_level"] if not state_priority.empty else None,
    )
    left, right = st.columns(2)
    with left:
        st.header("Registered crime over time")
        history = sy[sy["state"] == selected].set_index("year")
        st.line_chart(
            history.reset_index(),
            x="year",
            y="cases",
            y_label="Registered cases",
            color=CHART_COLORS[0],
            alt=(
                f"Registered crime trend for {selected} "
                f"from {dataset.years[0]} to {dataset.years[-1]}."
            ),
        )
    with right:
        st.header(f"Category distribution · {year}")
        categories = dataset.crime[
            (dataset.crime["state"] == selected) & (dataset.crime["year"] == year)
        ].groupby("category")["cases"].sum().sort_values(ascending=False)
        st.bar_chart(
            categories,
            horizontal=True,
            color=CHART_COLORS[0],
            alt=f"Registered crime totals by category in {selected} for {year}.",
        )
    if not state_priority.empty:
        r = state_priority.iloc[0]
        st.header("Priority score breakdown")
        show_priority_disclaimer()
        details = pd.DataFrame(
            [
                {"Component": "Trend", "Raw value": r["trend_pct"], "Score / 100": r["trend_score"],
                 "Weight": r["w_trend"], "Points": r["trend_contribution"]},
                {"Component": "Severity", "Raw value": r["severity_index"], "Score / 100": r["severity_score"],
                 "Weight": r["w_severity"], "Points": r["severity_contribution"]},
                {"Component": "Rate", "Raw value": r["crime_rate"], "Score / 100": r["rate_score"],
                 "Weight": r["w_rate"], "Points": r["rate_contribution"]},
            ]
        )
        st.dataframe(details, hide_index=True, width="stretch")
        st.caption(f"Missing data: {r['data_notes'] or 'none'}")


def build_map_data(dataset: dp.Dataset, year: int) -> pd.DataFrame:
    data = dataset.state_year()
    data = data[(data["year"] == year) & data["state"].isin(STATE_CENTERS)].copy()
    data["latitude"] = data["state"].map(lambda name: STATE_CENTERS[name][0])
    data["longitude"] = data["state"].map(lambda name: STATE_CENTERS[name][1])
    data["cases_display"] = data["cases"].map(number)
    data["population_display"] = data["population"].map(number)
    data["rate_display"] = data["rate"].map(lambda value: number(value, 1))
    return data


@st.cache_data(show_spinner=False)
def load_india_boundaries() -> dict:
    boundary_path = BACKEND / "data" / "india_states.geojson"
    if not boundary_path.exists():
        raise dp.DataError(f"India boundary data is missing: {boundary_path.name}.")
    geojson = json.loads(boundary_path.read_text(encoding="utf-8"))
    if geojson.get("type") != "FeatureCollection" or not geojson.get("features"):
        raise dp.DataError("India boundary data is not a valid GeoJSON FeatureCollection.")
    return geojson


def _normalise_geo_state(name: str) -> str:
    return "".join(character.lower() for character in name if character.isalnum())


def build_choropleth_data(
    dataset: dp.Dataset,
    boundaries: dict,
    year: int,
    category: str | None,
    metric: str,
    weights: dict | None = None,
) -> dict:
    metric_columns = {
        "Registered cases": "cases",
        "Rate per lakh": "rate",
        "Priority score": "priority_score",
    }
    if metric not in metric_columns:
        raise ValueError(f"Unsupported map metric: {metric}.")
    year_data = dataset.state_year(category)
    year_data = year_data[year_data["year"] == year].set_index("state")
    rankings = priority(dataset, year, weights).set_index("state")
    state_by_key = {_normalise_geo_state(name): name for name in year_data.index}
    aliases = {
        "andamannicobar": "andamanandnicobarislands",
        "jammuandkashmir": "jammuandkashmir",
    }
    combined_regions = {
        "dadraandnagarhavelianddamananddiu": [
            "Dadra and Nagar Haveli",
            "Daman and Diu",
        ]
    }
    observations: list[float] = []
    feature_records: list[tuple[dict, list[str], dict[str, float | None]]] = []
    for feature in boundaries["features"]:
        properties = feature.get("properties") or {}
        region_name = str(properties.get("shapeName", ""))
        key = _normalise_geo_state(region_name)
        if key in combined_regions:
            matched_states = [
                state_name
                for state_name in combined_regions[key]
                if state_name in year_data.index
            ]
        else:
            state_key = aliases.get(key, key)
            matched = state_by_key.get(state_key)
            matched_states = [matched] if matched is not None else []
        rows = year_data.reindex(matched_states).dropna(subset=["cases"])
        cases = float(rows["cases"].sum()) if not rows.empty else None
        population_values = rows["population"].dropna()
        population = float(population_values.sum()) if not population_values.empty else None
        rate = (
            float(dp.safe_rate(pd.Series([cases]), pd.Series([population])).iloc[0])
            if cases is not None and population is not None and population > 0
            else None
        )
        score_values = (
            rankings.reindex(matched_states)["priority_score"].dropna()
            if len(matched_states) == 1
            else pd.Series(dtype=float)
        )
        score = float(score_values.iloc[0]) if not score_values.empty else None
        metric_value = {
            "cases": cases,
            "rate": rate,
            "priority_score": score,
        }[metric_columns[metric]]
        if metric_value is not None and np.isfinite(metric_value):
            observations.append(metric_value)
        record = {
            "state": region_name,
            "matched_states": matched_states,
            "cases": cases,
            "population": population,
            "rate": rate,
            "priority_score": score,
            "metric_value": metric_value,
        }
        feature_records.append((feature, matched_states, record))

    cuts = np.quantile(observations, [0.2, 0.4, 0.6, 0.8]) if observations else []
    geojson = {"type": "FeatureCollection", "features": []}
    rows_for_table: list[dict[str, object]] = []
    for original_feature, matched_states, record in feature_records:
        feature = {
            **original_feature,
            "properties": dict(original_feature.get("properties") or {}),
        }
        value = record["metric_value"]
        color = MAP_MISSING_COLOR
        if value is not None and np.isfinite(value):
            color = MAP_COLORS[int(np.searchsorted(cuts, value, side="right"))]
        feature["properties"].update(
            {
                "state": record["state"],
                "cases_display": number(record["cases"]),
                "population_display": number(record["population"]),
                "rate_display": number(record["rate"], 1),
                "priority_display": number(record["priority_score"], 1),
                "metric_display": number(value, 1 if metric != "Registered cases" else 0),
                "fill_color": color,
                "detail_state": matched_states[0] if len(matched_states) == 1 else "",
            }
        )
        geojson["features"].append(feature)
        rows_for_table.append(
            {
                "State / UT": record["state"],
                "Matched dataset state(s)": ", ".join(matched_states) or "No match",
                "Registered cases": record["cases"],
                "Population": record["population"],
                "Rate per lakh": record["rate"],
                "Priority score": record["priority_score"],
                metric: record["metric_value"],
            }
        )
    return {
        "geojson": geojson,
        "table": pd.DataFrame(rows_for_table),
        "breaks": cuts,
    }


def render_map(dataset: dp.Dataset, year: int, category: str | None) -> None:
    st.title("Geographic Intelligence")
    st.caption(
        "State and union-territory administrative totals—not precise crime locations. "
        "Boundary source: geoBoundaries / DataMeet India, CC BY 2.5 IN; "
        "administrative vintage 2011."
    )
    metric = st.radio(
        "Map metric",
        ["Registered cases", "Rate per lakh", "Priority score"],
        horizontal=True,
    )
    if metric == "Rate per lakh" and not dataset.has_population:
        st.warning("Population data is required to map rates per lakh.")
        return
    try:
        mapped = build_choropleth_data(
            dataset,
            load_india_boundaries(),
            year,
            category,
            metric,
        )
    except (OSError, json.JSONDecodeError, dp.DataError) as exc:
        st.error(f"Could not load the state boundary map: {exc}")
        return
    layer = pdk.Layer(
        "GeoJsonLayer",
        id="india_states",
        data=mapped["geojson"],
        stroked=True,
        filled=True,
        extruded=False,
        pickable=True,
        auto_highlight=True,
        get_fill_color="properties.fill_color",
        get_line_color=[255, 255, 255, 230],
        line_width_min_pixels=0.8,
    )
    tooltip_fields = [
        "<b>{state}</b>",
        f"{metric}: <b>{{metric_display}}</b>",
    ]
    if metric != "Registered cases":
        tooltip_fields.append("Registered cases: {cases_display}")
    tooltip_fields.extend(
        [
            "Population: {population_display}",
            "Rate / lakh: {rate_display}",
            "Priority score: {priority_display}",
        ]
    )
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=22.5, longitude=82.5, zoom=3.7, pitch=0),
        map_provider="carto",
        map_style="light",
        tooltip={
            "html": "<br/>".join(tooltip_fields),
            "style": {
                "backgroundColor": "#173832",
                "color": "#EAF2ED",
                "fontFamily": "sans-serif",
                "zIndex": "10000",
            },
        },
    )
    chart_event = st.pydeck_chart(
        deck,
        width="stretch",
        height=560,
        key="india_state_choropleth",
        on_select="rerun",
        selection_mode="single-object",
        alt=f"India state and union-territory choropleth for {metric} in {year}.",
    )
    selection = chart_event.selection or {}
    selected_objects = selection.get("objects", {}).get("india_states", [])
    if selected_objects:
        detail_state = selected_objects[0].get("properties", {}).get("detail_state")
        if detail_state in dataset.states:
            st.session_state["state_filter"] = detail_state
            st.session_state["dashboard_page"] = "State Analysis"
            st.rerun()
    st.caption(
        "Colors show relative quintile groups for the displayed metric. Grey indicates "
        "missing values or a boundary that does not map to the uploaded dataset. "
        "The boundary geometry is sourced from geoBoundaries and reflects its published vintage."
    )
    selected_state = st.selectbox(
        "Open state detail",
        ["Select a state", *dataset.states],
        key="map_detail_state",
    )
    if st.button("Open selected state analysis", disabled=selected_state == "Select a state"):
        st.session_state["state_filter"] = selected_state
        st.session_state["dashboard_page"] = "State Analysis"
        st.rerun()
    table = mapped["table"]
    st.dataframe(
        table.sort_values(metric, ascending=False, na_position="last"),
        hide_index=True,
        width="stretch",
    )
    if len(mapped["breaks"]):
        st.caption(
            "Quintile thresholds: "
            + " · ".join(number(value, 1) for value in mapped["breaks"])
        )
    legend_items = []
    for index, color in enumerate(MAP_COLORS):
        red, green, blue = color[:3]
        breaks = mapped["breaks"]
        if len(breaks) == 4:
            label = (
                f"≤ {number(breaks[0], 1)}"
                if index == 0
                else f"{number(breaks[index - 1], 1)}–{number(breaks[index], 1)}"
                if index < 4
                else f"> {number(breaks[-1], 1)}"
            )
        else:
            label = "No values"
        legend_items.append(
            f'<span style="display:inline-flex;align-items:center;gap:.35rem;margin-right:.8rem">'
            f'<i style="display:inline-block;width:.8rem;height:.8rem;background:rgb({red},{green},{blue})"></i>'
            f'{label}</span>'
        )
    legend_items.append(
        '<span style="display:inline-flex;align-items:center;gap:.35rem">'
        '<i style="display:inline-block;width:.8rem;height:.8rem;background:rgb(191,199,194)"></i>'
        "Missing</span>"
    )
    st.markdown("".join(legend_items), unsafe_allow_html=True)


def render_anomalies(
    dataset: dp.Dataset,
    year: int,
    state: str | None,
    category: str | None,
) -> None:
    st.title("Anomaly Detection")
    st.caption(
        "Screens historical registered-case changes against prior observations. "
        "A statistical anomaly is not proof of an actual crime surge."
    )
    metric_label = st.radio(
        "Measure", ["Registered cases", "Rate per lakh"], horizontal=True
    )
    if metric_label == "Rate per lakh" and not dataset.has_population:
        st.warning("Rate screening needs population data. Choose registered cases or upload population data.")
        return
    method_label = st.selectbox(
        "Detection method",
        ["Robust MAD", "Rolling z-score"],
        help="Both compare with earlier observations only; they do not imply a real-world event.",
    )
    history_window = st.slider(
        "Prior observations in baseline",
        min_value=2,
        max_value=5,
        value=3,
    )
    threshold = st.slider(
        "Deviation threshold (standardized units)",
        min_value=2.0,
        max_value=6.0,
        value=3.5,
        step=0.1,
        help="Higher thresholds flag fewer observations.",
    )
    metric = "cases" if metric_label == "Registered cases" else "rate"
    results = detect_anomalies(
        dataset.crime,
        dataset.pop,
        metric=metric,
        threshold=threshold,
        window=history_window,
        method="robust_mad" if method_label == "Robust MAD" else "rolling_zscore",
    )
    results = results[results["year"] <= year]
    if state:
        results = results[results["state"] == state]
    if category:
        results = results[results["category"] == category]
    st.caption(
        f"Each value is compared with {history_window} prior available observations "
        f"using {method_label.lower()} for the same state and category. Fewer than "
        f"{history_window} prior "
        "observations are not scored."
    )
    flagged = results[results["is_anomaly"]]
    metric_columns = st.columns(3)
    metric_columns[0].metric("Observations screened", len(results))
    metric_columns[1].metric("Flagged observations", len(flagged))
    metric_columns[2].metric("Threshold", f"{threshold:.1f} robust deviations")
    if flagged.empty:
        st.info("No observations met this threshold for the selected filters and year.")
    else:
        display = flagged.sort_values(
            "robust_z", key=lambda scores: scores.abs(), ascending=False
        )[
            [
                "state",
                "category",
                "year",
                "observed_value",
                "baseline_value",
                "absolute_deviation",
                "percentage_deviation",
                "detection_method",
                "direction",
            ]
        ]
        display = display.rename(
            columns={
                "state": "State / UT",
                "category": "Category",
                "year": "Year",
                "observed_value": metric_label,
                "baseline_value": "Prior median",
                "absolute_deviation": "Deviation",
                "percentage_deviation": "Deviation (%)",
                "detection_method": "Method",
                "direction": "Direction",
            }
        )
        st.dataframe(display, hide_index=True, width="stretch")
    st.download_button(
        "Download screened observations CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name=f"crime-anomaly-screening-{year}.csv",
        mime="text/csv",
    )


def render_patterns(
    dataset: dp.Dataset,
    year: int,
    category: str | None,
) -> None:
    st.title("Pattern Discovery")
    st.caption(
        "Groups states by aggregate historical crime patterns. Similarity does "
        "not imply identical causes or circumstances."
    )
    feature_label = st.radio(
        "Compare using",
        ["Category mix", "Rate per lakh"],
        horizontal=True,
    )
    if feature_label == "Rate per lakh" and not dataset.has_population:
        st.warning("Rate-based patterns need population data.")
        return
    metric = "category_mix" if feature_label == "Category mix" else "rate"
    features = build_state_features(
        dataset.crime,
        dataset.pop,
        year,
        metric=metric,
        category=category,
    )
    if len(features) < 2:
        st.info("At least two states with usable data are needed for this comparison.")
        return
    selected_state = st.selectbox("Find states similar to", features.index.tolist())
    similar = find_similar_states(features, selected_state)
    st.subheader(f"States most similar to {selected_state}")
    st.dataframe(similar.head(10), hide_index=True, width="stretch")
    st.caption(
        "Similarity is calculated from standardized category features. "
        "Category mix compares proportions; rate mode compares cases per lakh."
    )
    if len(features) < 3:
        st.info("Clustering needs at least three states; similarity results are available above.")
        return
    maximum_clusters = min(8, len(features) - 1)
    cluster_count = st.slider(
        "Number of clusters",
        min_value=2,
        max_value=maximum_clusters,
        value=min(3, maximum_clusters),
    )
    clusters = cluster_state_patterns(features, cluster_count)
    st.subheader("State pattern clusters")
    st.scatter_chart(
        clusters,
        x="component_1",
        y="component_2",
        color="cluster",
        x_label="Pattern component 1",
        y_label="Pattern component 2",
    )
    st.caption(
        "The chart uses a two-component projection of standardized features; "
        "cluster labels are statistical groupings, not risk labels."
    )
    st.dataframe(clusters.sort_values(["cluster", "state"]), hide_index=True, width="stretch")
    st.download_button(
        "Download state cluster CSV",
        clusters.to_csv(index=False).encode("utf-8"),
        file_name=f"state-pattern-clusters-{year}.csv",
        mime="text/csv",
    )


def render_priority(dataset: dp.Dataset, year: int) -> None:
    st.title("Resource Priority")
    st.caption("Adjust component weights to explore their effect on the state ranking.")
    show_priority_disclaimer()
    cols = st.columns(3)
    weights = {
        "trend": cols[0].slider("Trend weight", 0.0, 1.0, DEFAULT_WEIGHTS["trend"], 0.05),
        "severity": cols[1].slider("Severity weight", 0.0, 1.0, DEFAULT_WEIGHTS["severity"], 0.05),
        "rate": cols[2].slider("Rate weight", 0.0, 1.0, DEFAULT_WEIGHTS["rate"], 0.05),
    }
    if sum(weights.values()) == 0:
        st.error("At least one component weight must be greater than zero.")
        return
    normalized = normalise_weights(weights)
    st.caption("Normalized weights: " + " · ".join(f"{key.title()} {value:.0%}" for key, value in normalized.items()))
    ranking = priority(dataset, year, normalized)
    st.bar_chart(
        ranking.set_index("state")["priority_score"].dropna().head(15),
        horizontal=True,
        color=CHART_COLORS[1],
        alt=f"Top 15 states by exploratory resource-priority score for {year}.",
    )
    st.dataframe(ranking, hide_index=True, width="stretch")
    default_ranks = priority(dataset, year, DEFAULT_WEIGHTS)[["state", "rank"]].rename(
        columns={"rank": "Default-weight rank"}
    )
    sensitivity = ranking[["state", "rank", "priority_score"]].rename(
        columns={"rank": "Adjusted-weight rank", "priority_score": "Adjusted score"}
    ).merge(default_ranks, on="state", how="left")
    sensitivity["Rank movement"] = (
        sensitivity["Default-weight rank"] - sensitivity["Adjusted-weight rank"]
    )
    st.header("Weight sensitivity")
    st.caption(
        "Positive movement means a state ranked higher under the selected weights "
        "than under the default weights. Rankings depend on these provisional assumptions."
    )
    st.dataframe(
        sensitivity.sort_values("Adjusted-weight rank"),
        hide_index=True,
        width="stretch",
    )


def render_allocation(dataset: dp.Dataset, year: int) -> None:
    st.title("Resource Allocation Simulator")
    st.caption(
        "Explore hypothetical budget scenarios only. These calculations are "
        "not staffing, enforcement, or government spending recommendations."
    )
    show_priority_disclaimer()
    ranking = priority(dataset, year)
    if ranking.empty:
        st.info("No priority scores are available for this year.")
        return
    default_states = ranking["state"].head(min(5, len(ranking))).tolist()
    selected_states = st.multiselect(
        "States / UTs to include",
        ranking["state"].tolist(),
        default=default_states,
        max_selections=10,
    )
    if not selected_states:
        st.info("Select at least one state to simulate an allocation.")
        return
    budget = st.number_input(
        "Hypothetical budget (₹ crore)",
        min_value=0.0,
        value=10.0,
        step=1.0,
        format="%.2f",
    )
    equal = allocate_resources(ranking, selected_states, budget, method="equal")
    priority_based = allocate_resources(ranking, selected_states, budget, method="priority")

    st.subheader("Compare allocation scenarios")
    display = equal[["state", "priority_score", "allocation_share", "allocation_amount"]].rename(
        columns={
            "state": "State / UT",
            "priority_score": "Priority score",
            "allocation_share": "Equal share",
            "allocation_amount": "Equal allocation (₹ crore)",
        }
    )
    display["Priority-based share"] = priority_based["allocation_share"].to_numpy()
    display["Priority-based allocation (₹ crore)"] = priority_based["allocation_amount"].to_numpy()

    custom = None
    with st.expander("Create a custom scenario"):
        st.caption("Enter each state's share. The total may be less than 100%; the balance remains unallocated.")
        share_columns = st.columns(3)
        custom_shares = {
            state_name: share_columns[index % 3].slider(
                f"{state_name} share (%)",
                min_value=0,
                max_value=100,
                value=0,
                step=5,
                key=f"allocation_share_{state_name}",
            )
            for index, state_name in enumerate(selected_states)
        }
        share_total = sum(custom_shares.values())
        if share_total <= 100:
            custom = allocate_resources(
                ranking,
                selected_states,
                budget,
                method="custom",
                custom_shares=custom_shares,
            )
            display["Custom share"] = custom["allocation_share"].to_numpy()
            display["Custom allocation (₹ crore)"] = custom["allocation_amount"].to_numpy()
            st.caption(
                f"Custom scenario allocated: {share_total}% · "
                f"Remaining: ₹{budget * (100 - share_total) / 100:,.2f} crore"
            )
        else:
            st.error("Custom shares exceed 100%. Reduce the sliders to continue.")
        scenario_name = st.text_input("Custom scenario name", key="allocation_scenario_name")
        if st.button("Save custom scenario"):
            if not scenario_name.strip():
                st.error("Enter a name before saving the scenario.")
            elif share_total > 100:
                st.error("Reduce the custom shares to 100% or less before saving.")
            else:
                saved_scenarios = st.session_state.setdefault("allocation_scenarios", {})
                saved_scenarios[scenario_name.strip()] = {
                    "year": year,
                    "budget_crore": budget,
                    "allocations": custom.to_dict(orient="records"),
                }
                st.success("Scenario saved for this session.")

    st.dataframe(display, hide_index=True, width="stretch")
    saved_scenarios = st.session_state.get("allocation_scenarios", {})
    if saved_scenarios:
        st.subheader("Saved scenarios for this session")
        saved_name = st.selectbox("Compare with saved scenario", sorted(saved_scenarios))
        saved = saved_scenarios[saved_name]
        saved_frame = pd.DataFrame(saved["allocations"])[
            ["state", "allocation_share", "allocation_amount"]
        ].rename(
            columns={
                "allocation_share": "Saved share",
                "allocation_amount": "Saved allocation (₹ crore)",
            }
        )
        comparison = display.merge(saved_frame, left_on="State / UT", right_on="state", how="left")
        comparison = comparison.drop(columns=["state"])
        st.caption(
            f"{saved_name} · Year {saved['year']} · "
            f"Hypothetical budget ₹{saved['budget_crore']:,.2f} crore"
        )
        st.dataframe(comparison, hide_index=True, width="stretch")
    chart_columns = [
        "Equal allocation (₹ crore)",
        "Priority-based allocation (₹ crore)",
    ]
    if "Custom allocation (₹ crore)" in display:
        chart_columns.append("Custom allocation (₹ crore)")
    st.bar_chart(
        display.set_index("State / UT")[chart_columns],
        horizontal=True,
        alt="Comparison of hypothetical budget allocation scenarios by state.",
    )
    st.download_button(
        "Download allocation scenarios CSV",
        display.to_csv(index=False).encode("utf-8"),
        file_name=f"hypothetical-allocation-{year}.csv",
        mime="text/csv",
    )


def render_data_management(dataset: dp.Dataset) -> None:
    st.title("Data Management")
    st.caption(
        "Review the active dataset's source, coverage, population availability, "
        "and validation findings. Uploaded files are processed for this session."
    )
    quality = dataset.quality_report
    error_issues = quality[quality["severity"] == "Error"] if "severity" in quality else quality
    warning_issues = quality[quality["severity"] == "Warning"] if "severity" in quality else quality
    if not error_issues.empty and {"source_file", "source_row"}.issubset(error_issues.columns):
        invalid_rows = error_issues[["source_file", "source_row"]].drop_duplicates().shape[0]
    else:
        invalid_rows = 0
    source_rows = max(int(dataset.source_rows), 0)
    completeness = (
        max(0.0, (source_rows - invalid_rows) / source_rows * 100)
        if source_rows
        else 0.0
    )
    state_year = dataset.state_year()
    population_missing = int(state_year["population"].isna().sum())
    metrics = st.columns(4)
    metrics[0].metric("Cleaned crime records", f"{len(dataset.crime):,}")
    metrics[1].metric("Source rows checked", f"{source_rows:,}")
    metrics[2].metric("Validation errors", f"{len(error_issues):,}")
    metrics[3].metric("Source-row pass rate", f"{completeness:.1f}%")
    st.caption(
        "Pass rate = uploaded source rows without validation errors divided by "
        "all uploaded source rows. Warnings do not reduce it; this is not a "
        "statistical measure of dataset completeness."
    )

    st.header("Dataset provenance")
    st.json(dataset.meta())
    st.caption(
        f"Coverage: {len(dataset.states)} states / UTs · "
        f"{len(dataset.categories)} categories · "
        f"{dataset.years[0]}–{dataset.years[-1]}."
    )
    st.caption(f"State-year rows missing population: {population_missing:,}.")
    available_years = set(dataset.years)
    year_coverage = []
    for state_name, group in dataset.crime.groupby("state"):
        observed_years = set(group["year"].astype(int))
        missing_years = sorted(available_years - observed_years)
        year_coverage.append(
            {
                "State / UT": state_name,
                "Available years": len(observed_years),
                "Years with no records": ", ".join(map(str, missing_years)) or "None",
            }
        )
    st.subheader("State-year coverage")
    st.caption(
        "A year with no source row is listed as a gap; it may indicate missing "
        "reporting or a true zero and should be checked against the data source."
    )
    st.dataframe(pd.DataFrame(year_coverage), hide_index=True, width="stretch")
    if dataset.synthetic:
        st.info("The active crime dataset is synthetic demonstration data, not official NCRB data.")
    if dataset.notes:
        st.subheader("Cleaning and coverage notes")
        for note in dataset.notes:
            st.write(f"- {note}")
    if quality.empty:
        st.info(
            "No raw-upload validation findings are stored for this dataset. "
            "Upload a CSV to inspect row-level issues before cleaning."
        )
    else:
        st.subheader("CSV validation findings")
        st.caption(
            f"{len(error_issues):,} errors · {len(warning_issues):,} warnings. "
            "Errors identify rows that may be excluded; warnings identify "
            "normalization or duplicate handling."
        )
        st.dataframe(quality, hide_index=True, width="stretch")
        st.download_button(
            "Download validation findings CSV",
            quality.to_csv(index=False).encode("utf-8"),
            file_name="crime-data-validation.csv",
            mime="text/csv",
        )


def build_pdf_report(
    dataset: dp.Dataset,
    year: int,
    state: str | None,
    category: str | None,
) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.graphics.charts.barcharts import HorizontalBarChart
    from reportlab.graphics.shapes import Drawing
    from xml.sax.saxutils import escape

    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Crime Pattern and Public-Safety Dashboard Report",
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Crime Pattern &amp; Public-Safety Analytics", styles["Title"]),
        Paragraph("Exploratory report · Not an official crime-statistics publication", styles["Italic"]),
        Spacer(1, 5 * mm),
    ]

    def safe_paragraph(value: object, style: str = "BodyText") -> Paragraph:
        return Paragraph(escape(str(value)), styles[style])

    def append_table(rows: list[list[object]], widths: list[float] | None = None) -> None:
        table_data = [
            [safe_paragraph(cell, "BodyText") for cell in row]
            for row in rows
        ]
        table = Table(table_data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173832")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C8D4CD")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F2")]),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(table)
        story.append(Spacer(1, 4 * mm))

    scope = dataset.state_year(category)
    current = scope[scope["year"] == year]
    if state:
        current = current[current["state"] == state]
    population_rows = current[current["population"].notna()]
    pooled_rate = dp.safe_rate(
        pd.Series([population_rows["cases"].sum()]),
        pd.Series([population_rows["population"].sum()]),
    ).iloc[0]
    story.append(Paragraph("Report scope", styles["Heading2"]))
    append_table(
        [
            ["Item", "Selected value"],
            ["Dataset", dataset.label],
            ["Source type", "Synthetic demonstration data" if dataset.synthetic else "User-uploaded data"],
            ["Year", year],
            ["State / UT", state or "All available states"],
            ["Crime category", category or "All categories"],
            ["Generated (UTC)", datetime.now(timezone.utc).isoformat(timespec="seconds")],
        ],
        [48 * mm, 125 * mm],
    )

    story.append(Paragraph("Summary", styles["Heading2"]))
    append_table(
        [
            ["Metric", "Value"],
            ["Registered cases", number(current["cases"].sum())],
            ["Pooled rate per lakh", number(pooled_rate, 1)],
            ["States / UTs in selection", current["state"].nunique()],
            ["Categories in dataset", len(dataset.categories)],
        ],
        [90 * mm, 83 * mm],
    )

    crime_scope = dataset.crime[dataset.crime["year"] == year]
    if state:
        crime_scope = crime_scope[crime_scope["state"] == state]
    if category:
        crime_scope = crime_scope[crime_scope["category"] == category]
    category_totals = (
        crime_scope.groupby("category")["cases"].sum().sort_values(ascending=False).head(10)
    )
    if not category_totals.empty:
        story.append(Paragraph(f"Category totals · {year}", styles["Heading2"]))
        chart_width = 170 * mm
        chart = HorizontalBarChart()
        chart.x = 55
        chart.y = 5
        chart.width = chart_width - 65
        chart.height = max(55, min(150, len(category_totals) * 14))
        chart.data = [tuple(float(value) for value in category_totals.values)]
        chart.categoryAxis.categoryNames = [str(name) for name in category_totals.index]
        chart.categoryAxis.labels.fontSize = 7
        chart.valueAxis.labels.fontSize = 7
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max(float(category_totals.max()) * 1.1, 1)
        chart.bars[0].fillColor = colors.HexColor("#117A70")
        chart.barWidth = 8
        drawing = Drawing(chart_width, chart.height + 16)
        drawing.add(chart)
        story.append(drawing)
        append_table(
            [["Category", "Registered cases"]]
            + [[name, number(value)] for name, value in category_totals.items()],
            [90 * mm, 83 * mm],
        )

    history = scope if not state else scope[scope["state"] == state]
    trend = history.groupby("year", as_index=False).agg(
        registered_cases=("cases", "sum"),
        population=("population", "sum"),
    )
    trend["rate_per_lakh"] = dp.safe_rate(trend["registered_cases"], trend["population"])
    story.append(Paragraph("Historical trend", styles["Heading2"]))
    append_table(
        [["Year", "Registered cases", "Rate per lakh"]]
        + [
            [int(row.year), number(row.registered_cases), number(row.rate_per_lakh, 1)]
            for row in trend.itertuples(index=False)
        ],
        [35 * mm, 68 * mm, 70 * mm],
    )

    ranking = priority(dataset, year)
    if state:
        ranking = ranking[ranking["state"] == state]
    ranking = ranking.head(10)
    story.append(Paragraph("Exploratory resource-priority scores", styles["Heading2"]))
    append_table(
        [["Rank", "State / UT", "Score", "Level"]]
        + [
            [int(row.rank), row.state, number(row.priority_score, 1), row.priority_level]
            for row in ranking.itertuples(index=False)
        ],
        [22 * mm, 67 * mm, 35 * mm, 49 * mm],
    )

    anomalies = detect_anomalies(dataset.crime, dataset.pop, metric="cases")
    anomalies = anomalies[(anomalies["year"] == year) & anomalies["is_anomaly"]]
    if state:
        anomalies = anomalies[anomalies["state"] == state]
    if category:
        anomalies = anomalies[anomalies["category"] == category]
    story.append(Paragraph("Statistical anomaly screening", styles["Heading2"]))
    story.append(
        safe_paragraph(
            "Flags are comparisons against prior observations, not proof of an actual crime surge."
        )
    )
    anomaly_rows = [["State / UT", "Category", "Year", "Deviation (%)"]]
    anomaly_rows.extend(
        [
            [row.state, row.category, int(row.year), number(row.percentage_deviation, 1)]
            for row in anomalies.itertuples(index=False)
        ]
    )
    if len(anomaly_rows) == 1:
        anomaly_rows.append(["No observations flagged for this selection", "", "", ""])
    append_table(anomaly_rows, [50 * mm, 50 * mm, 22 * mm, 51 * mm])

    quality = dataset.quality_report
    error_count = int((quality["severity"] == "Error").sum()) if "severity" in quality else 0
    warning_count = int((quality["severity"] == "Warning").sum()) if "severity" in quality else 0
    story.append(Paragraph("Data quality and methodology", styles["Heading2"]))
    story.append(
        safe_paragraph(
            f"Active dataset: {len(dataset.crime)} cleaned crime records; "
            f"{error_count} upload validation errors and {warning_count} warnings."
        )
    )
    if dataset.notes:
        for note in dataset.notes:
            story.append(safe_paragraph(f"• {note}"))
    story.append(Spacer(1, 3 * mm))
    story.append(
        safe_paragraph(
            "The priority score uses provisional trend, severity, and rate weights. "
            "Registered cases do not equal actual crime prevalence. Rates depend on "
            "population quality and coverage. Results are descriptive and must not "
            "be interpreted as individual risk, validated prediction, causation, or "
            "a recommendation about enforcement or public spending."
        )
    )
    if dataset.synthetic:
        story.append(
            Paragraph(
                "<b>Important:</b> the included dataset is synthetic demonstration data, not NCRB data.",
                styles["BodyText"],
            )
        )

    def draw_footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#C8D4CD"))
        canvas.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#586A63"))
        canvas.drawString(16 * mm, 8 * mm, "Exploratory public-safety analytics")
        canvas.drawRightString(A4[0] - 16 * mm, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return output.getvalue()


def answer_dashboard_question(
    question: str,
    dataset: dp.Dataset,
    year: int,
    state: str | None,
    category: str | None,
) -> dict[str, object] | None:
    """Resolve a small set of factual questions using local, validated aggregates."""
    query = question.strip().casefold()
    if not query:
        return None
    states_in_question = [
        state_name
        for state_name in sorted(dataset.states, key=len, reverse=True)
        if re.search(rf"(?<!\w){re.escape(state_name.casefold())}(?!\w)", query)
    ]
    state_year = dataset.state_year(category)
    current = state_year[state_year["year"] == year]
    if state:
        current = current[current["state"] == state]

    if "compare" in query and len(states_in_question) >= 2:
        first_state, second_state = states_in_question[:2]
        comparison = build_state_comparison(
            dataset, first_state, second_state, year, category
        ).set_index("state")
        facts = {
            "year": year,
            "category": category or "All categories",
            "states": {
                name: {
                    "registered_cases": number(comparison.loc[name, "cases"]),
                    "population": number(comparison.loc[name, "population"]),
                    "rate_per_lakh": number(comparison.loc[name, "rate"], 1),
                }
                for name in (first_state, second_state)
            },
        }
        return {
            "answer": (
                f"For {year} ({category or 'all categories'}): "
                f"{first_state} registered {facts['states'][first_state]['registered_cases']} cases "
                f"at {facts['states'][first_state]['rate_per_lakh']} per lakh; "
                f"{second_state} registered {facts['states'][second_state]['registered_cases']} "
                f"cases at {facts['states'][second_state]['rate_per_lakh']} per lakh."
            ),
            "facts": facts,
        }

    if "categor" in query and any(
        word in query for word in ("highest", "most", "increase", "growth", "change")
    ):
        current_categories = dataset.crime[dataset.crime["year"] == year]
        if state:
            current_categories = current_categories[current_categories["state"] == state]
        if category:
            current_categories = current_categories[
                current_categories["category"] == category
            ]
        current_totals = current_categories.groupby("category")["cases"].sum()
        if any(word in query for word in ("increase", "growth", "change")):
            previous_year = (
                dataset.years[dataset.years.index(year) - 1]
                if year != dataset.years[0]
                else None
            )
            if previous_year is None:
                return None
            previous_categories = dataset.crime[
                dataset.crime["year"] == previous_year
            ]
            if state:
                previous_categories = previous_categories[
                    previous_categories["state"] == state
                ]
            if category:
                previous_categories = previous_categories[
                    previous_categories["category"] == category
                ]
            previous_totals = previous_categories.groupby("category")["cases"].sum()
            changes = pd.DataFrame({"cases": current_totals}).join(
                previous_totals.rename("previous_cases"), how="left"
            )
            changes["previous_cases"] = changes["previous_cases"].fillna(0)
            changes["absolute_change"] = changes["cases"] - changes["previous_cases"]
            changes = changes[changes["absolute_change"] > 0].sort_values(
                "absolute_change", ascending=False
            )
            if changes.empty:
                return None
            top_category = changes.iloc[0]
            percent_change = (
                top_category["absolute_change"] / top_category["previous_cases"] * 100
                if top_category["previous_cases"] > 0
                else np.nan
            )
            facts = {
                "category": str(changes.index[0]),
                "year": year,
                "previous_year": previous_year,
                "registered_cases": number(top_category["cases"]),
                "absolute_increase": number(top_category["absolute_change"]),
                "percentage_increase": number(percent_change, 1),
            }
            return {
                "answer": (
                    f"{facts['category']} had the largest absolute increase in "
                    f"registered cases: {facts['absolute_increase']} from "
                    f"{previous_year} to {year}."
                ),
                "facts": facts,
            }
        if current_totals.empty:
            return None
        top_category_name = current_totals.idxmax()
        facts = {
            "category": top_category_name,
            "year": year,
            "registered_cases": number(current_totals.loc[top_category_name]),
            "data_source": dataset.label,
        }
        return {
            "answer": (
                f"{top_category_name} has the most registered cases in {year} "
                "for the current filters."
            ),
            "facts": facts,
        }

    if "priority" in query or "score" in query:
        target_state = states_in_question[0] if states_in_question else state
        ranking = priority(dataset, year)
        if target_state:
            ranking = ranking[ranking["state"] == target_state]
        else:
            ranking = ranking.head(1)
        if ranking.empty:
            return None
        row = ranking.iloc[0]
        facts = {
            "state": row["state"],
            "year": year,
            "score": number(row["priority_score"], 1),
            "rank": number(row["rank"]),
            "trend_points": number(row["trend_contribution"], 1),
            "severity_points": number(row["severity_contribution"], 1),
            "rate_points": number(row["rate_contribution"], 1),
            "missing_components": row["data_notes"] or "None",
        }
        return {
            "answer": (
                f"{row['state']} has an exploratory priority score of "
                f"{facts['score']} (rank {facts['rank']}) for {year}. "
                f"Weighted contributions: trend {facts['trend_points']}, "
                f"severity {facts['severity_points']}, rate {facts['rate_points']} points. "
                f"Unavailable components: {facts['missing_components']}."
            ),
            "facts": facts,
        }

    if ("highest" in query or "most" in query) and any(
        word in query for word in ("state", "rate", "case", "crime")
    ):
        if "rate" in query:
            candidates = current.dropna(subset=["rate"]).sort_values("rate", ascending=False)
            value_column, label = "rate", "rate per lakh"
        else:
            candidates = current.sort_values("cases", ascending=False)
            value_column, label = "cases", "registered cases"
        if candidates.empty:
            return None
        row = candidates.iloc[0]
        value = number(row[value_column], 1 if value_column == "rate" else 0)
        facts = {
            "state": row["state"],
            "year": year,
            "category": category or "All categories",
            "metric": label,
            "value": value,
            "data_source": dataset.label,
        }
        return {
            "answer": f"{row['state']} has the highest {label} ({value}) in {year} for the current filters.",
            "facts": facts,
        }

    if "trend" in query and states_in_question:
        target_state = states_in_question[0]
        history = state_year[
            (state_year["state"] == target_state) & (state_year["year"] <= year)
        ].sort_values("year")
        facts = {
            "state": target_state,
            "category": category or "All categories",
            "observations": [
                {
                    "year": int(row.year),
                    "registered_cases": number(row.cases),
                    "rate_per_lakh": number(row.rate, 1),
                }
                for row in history.itertuples(index=False)
            ],
        }
        return {
            "answer": (
                f"The available historical series for {target_state} contains "
                f"{len(history)} state-year observations through {year}."
            ),
            "facts": facts,
        }

    if any(word in query for word in ("summary", "filters", "overview", "current")):
        population_rows = current[current["population"].notna()]
        pooled_rate = dp.safe_rate(
            pd.Series([population_rows["cases"].sum()]),
            pd.Series([population_rows["population"].sum()]),
        ).iloc[0]
        facts = {
            "year": year,
            "state_filter": state or "All states",
            "category_filter": category or "All categories",
            "registered_cases": number(current["cases"].sum()),
            "pooled_rate_per_lakh": number(pooled_rate, 1),
            "states_in_selection": int(current["state"].nunique()),
            "data_source": dataset.label,
            "synthetic_demo_data": dataset.synthetic,
        }
        return {
            "answer": (
                f"Current selection: {year}, {state or 'all states'}, "
                f"{category or 'all categories'}. It contains {facts['registered_cases']} "
                f"registered cases across {facts['states_in_selection']} states/UTs, "
                f"with a pooled rate of {facts['pooled_rate_per_lakh']} per lakh."
            ),
            "facts": facts,
        }
    return None


def get_gemini_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:
        return None


def generate_gemini_explanation(question: str, facts: dict[str, object], api_key: str) -> str:
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    response = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": api_key},
        json={
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "Explain the supplied dashboard facts clearly and briefly. "
                            "Use only those facts; do not infer causes, make predictions, "
                            "or invent statistics. If the facts do not answer the question, "
                            "say that the available data cannot answer it."
                        )
                    }
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"Question: {question}\n"
                                f"Computed dashboard facts (JSON): {json.dumps(facts, ensure_ascii=True)}"
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 400},
        },
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    candidates = payload.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini did not return an answer for this request.")
    parts = candidates[0].get("content", {}).get("parts", [])
    answer = "\n".join(part.get("text", "") for part in parts if part.get("text"))
    if not answer.strip():
        raise ValueError("Gemini returned an empty answer.")
    return answer.strip()


def render_assistant(
    dataset: dp.Dataset,
    year: int,
    state: str | None,
    category: str | None,
) -> None:
    st.title("AI Dashboard Assistant")
    st.caption(
        "Answers a limited set of questions from computed dashboard summaries. "
        "It does not predict crime, identify people, or infer causes."
    )
    st.info(
        "Local data answers are computed in this app. If you opt into Gemini, only "
        "your question and those computed aggregate facts are sent to Google; raw "
        "uploaded rows are not sent."
    )
    with st.form("dashboard_assistant"):
        question = st.text_input(
            "Ask about rates, case totals, state comparisons, priority scores, or trends"
        )
        allow_gemini = st.checkbox(
            "For this question, I consent to send the question and computed aggregate facts to Google's Gemini API."
        )
        submitted = st.form_submit_button("Ask dashboard")
    if not submitted:
        return
    result = answer_dashboard_question(question, dataset, year, state, category)
    if result is None:
        st.info(
            "I can't answer that from the available dashboard data. Try asking for "
            "the highest cases or rate, a state comparison, a priority score, a "
            "state's historical trend, or a summary of the current filters."
        )
        return
    st.write(result["answer"])
    if allow_gemini:
        api_key = get_gemini_api_key()
        if not api_key:
            st.error(
                "Gemini is not configured. Add GEMINI_API_KEY to Streamlit secrets "
                "or the server environment, then submit again."
            )
            return
        try:
            explanation = generate_gemini_explanation(
                question, result["facts"], api_key
            )
        except (httpx.HTTPError, ValueError) as exc:
            st.error(f"Gemini could not provide an explanation: {exc}")
            return
        st.subheader("Gemini explanation")
        st.write(explanation)
    st.caption(f"Data source: {dataset.label} · Year: {year}.")


def render_report_generator(
    dataset: dp.Dataset,
    year: int,
    state: str | None,
    category: str | None,
) -> None:
    st.title("Report Generator")
    st.caption(
        "Create a downloadable PDF using the active dataset and dashboard filters."
    )
    if dataset.synthetic:
        st.warning("The report will clearly label the current data as synthetic demonstration data.")
    report_bytes = build_pdf_report(dataset, year, state, category)
    st.download_button(
        "Download filtered PDF report",
        data=report_bytes,
        file_name=f"public-safety-analysis-{year}.pdf",
        mime="application/pdf",
    )
    st.caption(
        "The report includes the selected scope, summary metrics, historical trends, "
        "category totals, priority scores, anomaly screening, provenance, and limitations."
    )


def render_about(dataset: dp.Dataset) -> None:
    st.title("About this dashboard")
    st.markdown(
        """
        State-level descriptive analysis of registered crime and a transparent,
        configurable resource-priority indicator. This dashboard does **not**
        predict crime, profile individuals, or recommend enforcement actions.

        **Data:** uploaded datasets or the included synthetic demonstration data.
        Synthetic figures are not NCRB data and must not be presented as official statistics.

        **CSV formats:** crime data can use long columns (`state,year,category,cases`)
        or wide category columns. Population data uses `state,population`, optionally
        with `year`. Upload validation identifies invalid rows before they are excluded.
        """
    )
    st.header("Dashboard guide")
    st.markdown(
        """
        - **Overview:** headline metrics, yearly changes, category totals, state comparison, and CSV export.
        - **Crime Trends:** compare case counts or rates across states and years; download the comparison.
        - **Crime Categories:** inspect category totals and how categories change over time.
        - **State Analysis:** review one state's cases, rate, trend, and priority-score components.
        - **Geographic Intelligence:** explore India state boundaries by cases, rates, or priority score.
        - **Anomaly Detection:** screen historical changes against prior observations.
        - **Pattern Discovery:** compare state patterns and explore aggregate clusters.
        - **Resource Priority:** adjust provisional weights and compare the resulting planning scores.
        - **Allocation Simulator:** compare hypothetical budget scenarios.
        - **Data Management:** inspect dataset provenance and row-level upload validation results.
        - **Report Generator:** download a filtered PDF report with methodology and limitations.
        - **AI Dashboard Assistant:** ask supported questions about computed aggregates; Gemini is optional and requires consent and an API key.
        - **CSV upload:** use crime data, population data, or both for this session.
        """
    )
    st.header("Dataset information")
    st.json(dataset.meta())
    st.header("Priority score")
    st.latex(r"\mathrm{Score}=w_t\cdot\mathrm{Trend}+w_s\cdot\mathrm{Severity}+w_r\cdot\mathrm{Rate}")
    st.write(
        "Each component is min-max scaled across states. Missing components are omitted "
        "and the remaining weights are renormalized. Severity weights are provisional."
    )
    st.header("Data quality notes")
    if dataset.notes:
        for note in dataset.notes:
            st.write(f"- {note}")
    else:
        st.write("No data quality notes.")


def main() -> None:
    st.set_page_config(page_title="Crime & Public-Safety Dashboard", page_icon="📊", layout="wide")
    apply_dashboard_styles()
    try:
        dataset = get_dataset()
        page, year, state, category = render_sidebar(dataset)
        if page == "Overview":
            render_overview(dataset, year, state, category)
        elif page == "Crime Trends":
            render_trends(dataset, category)
        elif page == "Crime Categories":
            render_categories(dataset, year, state, category)
        elif page == "State Analysis":
            render_state(dataset, year, state)
        elif page == "State Map":
            render_map(dataset, year, category)
        elif page == "Anomaly Detection":
            render_anomalies(dataset, year, state, category)
        elif page == "Pattern Discovery":
            render_patterns(dataset, year, category)
        elif page == "Resource Priority":
            render_priority(dataset, year)
        elif page == "Allocation Simulator":
            render_allocation(dataset, year)
        elif page == "Data Management":
            render_data_management(dataset)
        elif page == "Report Generator":
            render_report_generator(dataset, year, state, category)
        elif page == "AI Dashboard Assistant":
            render_assistant(dataset, year, state, category)
        else:
            render_about(dataset)
    except dp.DataError as exc:
        st.error(f"Could not load the dataset: {exc}")


if __name__ == "__main__":
    main()
