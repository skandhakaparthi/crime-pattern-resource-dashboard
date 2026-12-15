from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

import data_processor as dp  # noqa: E402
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

    if crime_file is not None:
        if len(crime_file.getvalue()) > 20 * 1024 * 1024:
            raise dp.DataError("Crime CSV exceeds the 20 MB upload limit.")
        raw = dp.read_csv_bytes(crime_file.getvalue())
        crime, uploaded_population, notes = dp.parse_crime(raw)
        if uploaded_population is not None:
            population = uploaded_population
        elif population is not None and not set(crime["state"]) & set(population["state"]):
            population = None
        label, synthetic = f"Uploaded: {crime_file.name}", False

    if population_file is not None:
        if len(population_file.getvalue()) > 20 * 1024 * 1024:
            raise dp.DataError("Population CSV exceeds the 20 MB upload limit.")
        population = dp.parse_population(dp.read_csv_bytes(population_file.getvalue()))

    if crime_file is None and population_file is None:
        raise dp.DataError("Choose at least one CSV file to upload.")

    return dp.Dataset(crime, population, label, synthetic, notes)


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
        ["Overview", "Crime Trends", "Crime Categories", "State Analysis", "State Map", "Resource Priority", "About"],
    )
    st.sidebar.divider()
    st.sidebar.header("Filters")
    year = st.sidebar.selectbox("Year", dataset.years, index=len(dataset.years) - 1)
    state = st.sidebar.selectbox("State / UT", ["All states", *dataset.states])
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
    top_rate = rates.sort_values("rate", ascending=False).head(1)
    ranking = priority(dataset, year)
    top_priority = ranking.dropna(subset=["priority_score"]).head(1)

    kpis = st.columns([1.1, 0.9, 1.25, 1.1])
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
    st.download_button(
        "Download comparison CSV",
        comparison.to_csv(index=False).encode("utf-8"),
        file_name="crime-trend-comparison.csv",
        mime="text/csv",
    )


def render_categories(dataset: dp.Dataset, year: int, state: str | None) -> None:
    st.title("Crime Categories")
    crime = dataset.crime[dataset.crime["year"] == year]
    if state:
        crime = crime[crime["state"] == state]
    totals = crime.groupby("category", as_index=False)["cases"].sum().sort_values("cases", ascending=False)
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


def render_map(dataset: dp.Dataset, year: int) -> None:
    st.title("State Map")
    st.caption("Hover over a marker to see state values. Marker locations are approximate state/UT centers.")
    if not STATE_CENTERS:
        st.info("No map coordinates are available.")
        return
    data = build_map_data(dataset, year)
    if data.empty:
        st.info("No mapped data for this year.")
        return
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=data,
        get_position="[longitude, latitude]",
        get_radius=45000,
        radius_min_pixels=6,
        radius_max_pixels=18,
        get_fill_color="[22, 166, 184, 210]",
        get_line_color="[255, 255, 255, 230]",
        line_width_min_pixels=1,
        stroked=True,
        pickable=True,
        auto_highlight=True,
    )
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=22.5, longitude=82.5, zoom=4.2, pitch=0),
        map_provider="carto",
        map_style="light",
        tooltip={
            "html": (
                "<b>{state}</b><br/>"
                "Registered cases: <b>{cases_display}</b><br/>"
                "Population: <b>{population_display}</b><br/>"
                "Rate: <b>{rate_display}</b> per lakh"
            ),
            "style": {
                "backgroundColor": "#173832",
                "color": "#EAF2ED",
                "fontFamily": "sans-serif",
                "zIndex": "10000",
            },
        },
    )
    st.pydeck_chart(deck, width="stretch", height=480)
    st.dataframe(
        data[["state", "cases", "population", "rate"]].sort_values("rate", ascending=False),
        hide_index=True,
        width="stretch",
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
        with `year`. Invalid rows are removed during cleaning.
        """
    )
    st.header("Dashboard guide")
    st.markdown(
        """
        - **Overview:** headline metrics, yearly changes, category totals, state comparison, and CSV export.
        - **Crime Trends:** compare case counts or rates across states and years; download the comparison.
        - **Crime Categories:** inspect category totals and how categories change over time.
        - **State Analysis:** review one state's cases, rate, trend, and priority-score components.
        - **State Map:** hover over approximate state-center markers for cases, population, and rate.
        - **Resource Priority:** adjust provisional weights and compare the resulting planning scores.
        - **CSV upload:** replace the demo dataset with crime data, population data, or both for this session.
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
            render_categories(dataset, year, state)
        elif page == "State Analysis":
            render_state(dataset, year, state)
        elif page == "State Map":
            render_map(dataset, year)
        elif page == "Resource Priority":
            render_priority(dataset, year)
        else:
            render_about(dataset)
    except dp.DataError as exc:
        st.error(f"Could not load the dataset: {exc}")


if __name__ == "__main__":
    main()
