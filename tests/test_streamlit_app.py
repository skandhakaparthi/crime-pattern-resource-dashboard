import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

from streamlit_app import (
    build_overview_export,
    build_map_data,
    build_state_comparison,
    build_trend_comparison,
    load_default_dataset,
    metric_delta,
    upload_datasets,
)


class StreamlitAppTests(unittest.TestCase):
    def test_all_dashboard_pages_render_with_sample_data(self):
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=90)
        self.assertFalse(app.exception)

        for page in [
            "Overview",
            "Crime Trends",
            "Crime Categories",
            "State Analysis",
            "State Map",
            "Resource Priority",
            "About",
        ]:
            app.sidebar.radio[0].set_value(page).run(timeout=90)
            self.assertFalse(
                app.exception,
                f"{page} raised: {[error.message for error in app.exception]}",
            )

    def test_overview_uses_hierarchical_section_headings(self):
        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        app = AppTest.from_file(str(app_path)).run(timeout=90)
        section_headings = [heading.value for heading in app.header]
        state_headings = [heading.value for heading in app.subheader]

        self.assertIn("Crime trend", section_headings)
        self.assertIn("Compare two states", section_headings)
        self.assertIn("Andhra Pradesh", state_headings)

    def test_csv_upload_loads_crime_and_population_data(self):
        crime = SimpleNamespace(
            name="crime.csv",
            getvalue=lambda: b"state,year,category,cases\nKerala,2020,Murder,10\n",
        )
        population = SimpleNamespace(
            name="population.csv",
            getvalue=lambda: b"state,year,population\nKerala,2020,35000000\n",
        )

        dataset = upload_datasets(load_default_dataset(), crime, population)

        self.assertFalse(dataset.synthetic)
        self.assertEqual(dataset.crime.iloc[0]["cases"], 10)
        state_year = dataset.state_year().iloc[0]
        self.assertEqual(state_year["population"], 35_000_000)
        self.assertEqual(state_year["rate"], 10 / 35_000_000 * 100_000)

    def test_invalid_csv_upload_reports_a_data_error(self):
        crime = SimpleNamespace(name="invalid.csv", getvalue=lambda: b"not,a,crime,csv\n1,2,3,4\n")
        with self.assertRaises(ValueError):
            upload_datasets(load_default_dataset(), crime, None)

    def test_map_data_contains_hover_values_for_selected_year(self):
        dataset = load_default_dataset()
        map_data = build_map_data(dataset, 2022).set_index("state")
        expected = dataset.state_year()
        expected = expected[(expected["state"] == "Kerala") & (expected["year"] == 2022)].iloc[0]
        marker = map_data.loc["Kerala"]

        self.assertEqual(marker["cases"], expected["cases"])
        self.assertEqual(marker["population"], expected["population"])
        self.assertEqual(marker["rate"], expected["rate"])
        self.assertEqual(marker["cases_display"], f"{expected['cases']:,.0f}")
        self.assertEqual(marker["rate_display"], f"{expected['rate']:,.1f}")

    def test_trend_comparison_uses_selected_year_range(self):
        dataset = load_default_dataset()
        start_year, end_year = dataset.years[1], dataset.years[-1]
        chart, comparison = build_trend_comparison(
            dataset.state_year(), "cases", ["Kerala"], start_year, end_year
        )
        state_data = dataset.state_year()
        start = state_data[
            (state_data["state"] == "Kerala") & (state_data["year"] == start_year)
        ]["cases"].iloc[0]
        end = state_data[
            (state_data["state"] == "Kerala") & (state_data["year"] == end_year)
        ]["cases"].iloc[0]

        self.assertEqual(chart["year"].tolist(), dataset.years[1:])
        self.assertEqual(comparison.iloc[0][str(start_year)], start)
        self.assertEqual(comparison.iloc[0][str(end_year)], end)
        self.assertAlmostEqual(comparison.iloc[0]["Change (%)"], (end - start) / start * 100)

    def test_national_rate_comparison_is_pooled_and_handles_missing_start(self):
        dataset = load_default_dataset()
        data = dataset.state_year()
        start_year, end_year = dataset.years[:2]
        incomplete = data[~((data["state"] == "Kerala") & (data["year"] == start_year))]
        _, state_comparison = build_trend_comparison(
            incomplete, "cases", ["Kerala"], start_year, end_year
        )
        self.assertTrue(pd.isna(state_comparison.iloc[0][str(start_year)]))
        self.assertTrue(pd.isna(state_comparison.iloc[0]["Absolute change"]))

        chart, national = build_trend_comparison(
            data, "rate", [], start_year, end_year
        )
        expected = data[data["year"] == end_year]
        expected_rate = expected["cases"].sum() / expected["population"].sum() * 100_000
        self.assertAlmostEqual(national.iloc[0][str(end_year)], expected_rate)
        self.assertIn("India (pooled rate)", chart.columns)

    def test_overview_state_comparison_uses_selected_year_and_category(self):
        dataset = load_default_dataset()
        state_a, state_b = dataset.states[:2]
        year = dataset.years[-1]
        comparison = build_state_comparison(dataset, state_a, state_b, year, "Murder")
        expected = dataset.state_year("Murder").set_index("state")

        self.assertEqual(comparison["state"].tolist(), [state_a, state_b])
        for state_name in (state_a, state_b):
            row = comparison.set_index("state").loc[state_name]
            expected_row = expected.loc[state_name]
            self.assertEqual(row["cases"], expected_row.loc[expected_row["year"] == year, "cases"].iloc[0])

        missing_year = dataset.years[-1] + 1
        missing = build_state_comparison(dataset, state_a, state_b, missing_year, None)
        self.assertTrue(pd.isna(missing.iloc[0]["cases"]))

    def test_overview_kpi_delta_compares_with_previous_available_year(self):
        self.assertEqual(metric_delta(110, 100, 2021), "+10.0% vs 2021")
        self.assertEqual(metric_delta(80, 100, 2021), "-20.0% vs 2021")
        self.assertIsNone(metric_delta(10, 0, 2021))
        self.assertIsNone(metric_delta(10, 5, None))

    def test_overview_export_contains_active_filters_and_provenance(self):
        dataset = load_default_dataset()
        year = dataset.years[-1]
        current = dataset.state_year("Murder")
        current = current[(current["state"] == "Kerala") & (current["year"] == year)]
        report = build_overview_export(current, dataset, "Murder")

        self.assertEqual(report.iloc[0]["crime_category"], "Murder")
        self.assertEqual(report.iloc[0]["registered_cases"], current.iloc[0]["cases"])
        self.assertEqual(report.iloc[0]["rate_per_lakh"], current.iloc[0]["rate"])
        self.assertEqual(report.iloc[0]["data_source"], dataset.label)
        self.assertTrue(report.iloc[0]["synthetic_demo_data"])


if __name__ == "__main__":
    unittest.main()
