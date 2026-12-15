import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from streamlit_app import (
    allocate_resources,
    answer_dashboard_question,
    build_choropleth_data,
    build_overview_export,
    build_pdf_report,
    build_map_data,
    build_state_features,
    build_state_comparison,
    build_trend_comparison,
    cluster_state_patterns,
    detect_anomalies,
    dp,
    find_similar_states,
    load_default_dataset,
    mann_kendall_test,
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
            "Anomaly Detection",
            "Pattern Discovery",
            "Resource Priority",
            "Allocation Simulator",
            "Data Management",
            "Report Generator",
            "AI Dashboard Assistant",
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

    def test_upload_validation_reports_invalid_rows_before_cleaning(self):
        crime = SimpleNamespace(
            name="crime.csv",
            getvalue=lambda: (
                b"state,year,category,cases\n"
                b"Kerala,2020,Theft,10\n"
                b",not-a-year,, -2\n"
                b"Kerala,2020,Theft,5\n"
            ),
        )

        dataset = upload_datasets(load_default_dataset(), crime, None)

        issues = dataset.quality_report
        self.assertIn("state name is missing.", " ".join(issues["issue"]).lower())
        self.assertTrue((issues["severity"] == "Error").any())
        self.assertTrue((issues["severity"] == "Warning").any())
        self.assertEqual(dataset.source_rows, 3)
        self.assertEqual(dataset.provenance["files"], ["crime.csv"])

    def test_cleaning_rejects_fractional_years_and_non_finite_cases(self):
        raw = pd.DataFrame(
            {
                "state": ["Alpha", "Alpha", "Alpha", "Alpha"],
                "year": [2020, 2020.5, 2021, 2022],
                "category": ["Theft"] * 4,
                "cases": [10, 20, np.inf, -1],
            }
        )

        cleaned, _, notes = dp.parse_crime(raw)

        self.assertEqual(cleaned[["year", "cases"]].to_dict("records"), [{"year": 2020, "cases": 10}])
        self.assertTrue(any("Dropped 3 rows" in note for note in notes))
        crime_issues = dp.inspect_crime_upload(raw)
        self.assertTrue((crime_issues["severity"] == "Error").any())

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

    def test_choropleth_maps_states_and_marks_unmatched_boundaries(self):
        year = 2022
        dataset = dp.Dataset(
            pd.DataFrame(
                [
                    {
                        "state": "Andaman and Nicobar Islands",
                        "year": year,
                        "category": "Theft",
                        "cases": 20,
                    }
                ]
            ),
            pd.DataFrame(
                [
                    {
                        "state": "Andaman and Nicobar Islands",
                        "year": year,
                        "population": 300_000,
                    }
                ]
            ),
            "Test dataset",
        )
        boundaries = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"shapeName": "Andaman & Nicobar"},
                    "geometry": {"type": "Polygon", "coordinates": []},
                },
                {
                    "type": "Feature",
                    "properties": {"shapeName": "Unknown Island"},
                    "geometry": {"type": "Polygon", "coordinates": []},
                },
            ],
        }

        mapped = build_choropleth_data(
            dataset, boundaries, year, None, "Registered cases"
        )
        table = mapped["table"].set_index("State / UT")
        mapped_features = mapped["geojson"]["features"]

        self.assertEqual(
            table.loc["Andaman & Nicobar", "Matched dataset state(s)"],
            "Andaman and Nicobar Islands",
        )
        self.assertEqual(table.loc["Unknown Island", "Matched dataset state(s)"], "No match")
        self.assertEqual(mapped_features[1]["properties"]["fill_color"], [191, 199, 194, 210])

    def test_choropleth_aggregates_legacy_combined_territory_data(self):
        year = 2022
        states = ["Dadra and Nagar Haveli", "Daman and Diu"]
        crime = pd.DataFrame(
            [
                {"state": state, "year": year, "category": "Theft", "cases": cases}
                for state, cases in zip(states, [10, 30])
            ]
        )
        population = pd.DataFrame(
            [
                {"state": state, "year": year, "population": people}
                for state, people in zip(states, [100_000, 200_000])
            ]
        )
        dataset = dp.Dataset(crime, population, "Test dataset")
        boundaries = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "shapeName": "Dadra and Nagar Haveli and Daman and Diu"
                    },
                    "geometry": {"type": "Polygon", "coordinates": []},
                }
            ],
        }

        mapped = build_choropleth_data(
            dataset, boundaries, year, None, "Rate per lakh"
        )

        self.assertEqual(mapped["table"].iloc[0]["Registered cases"], 40)
        self.assertEqual(mapped["table"].iloc[0]["Population"], 300_000)
        self.assertAlmostEqual(mapped["table"].iloc[0]["Rate per lakh"], 40 / 300_000 * 100_000)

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

    def test_mann_kendall_test_reports_direction_and_short_series(self):
        increasing = mann_kendall_test(pd.Series([1, 2, 3, 4, 5]))
        decreasing = mann_kendall_test(pd.Series([5, 4, 3, 2, 1]))
        short = mann_kendall_test(pd.Series([1, 2, 3, 4]))

        self.assertEqual(increasing["direction"], "Increasing")
        self.assertTrue(increasing["significant"])
        self.assertEqual(decreasing["direction"], "Decreasing")
        self.assertFalse(short["significant"])
        self.assertEqual(short["direction"], "Insufficient observations")

    def test_assistant_answers_only_supported_aggregate_questions(self):
        dataset = load_default_dataset()
        answer = answer_dashboard_question(
            "Which state has the highest rate?",
            dataset,
            dataset.years[-1],
            None,
            None,
        )
        unsupported = answer_dashboard_question(
            "Why did crime increase?",
            dataset,
            dataset.years[-1],
            None,
            None,
        )
        category_growth = answer_dashboard_question(
            "Which crime category increased the most?",
            dataset,
            dataset.years[-1],
            None,
            None,
        )

        self.assertIn("highest rate", answer["answer"])
        self.assertIn("state", answer["facts"])
        self.assertIsNone(unsupported)
        self.assertIn("largest absolute increase", category_growth["answer"])
        self.assertIn("category", category_growth["facts"])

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

    def test_anomaly_detection_uses_prior_observations_and_flags_large_change(self):
        crime = pd.DataFrame(
            [
                {"state": "Alpha", "year": year, "category": "Theft", "cases": cases}
                for year, cases in zip([2018, 2019, 2020, 2021], [10, 10, 10, 100])
            ]
        )
        population = pd.DataFrame(
            [
                {"state": "Alpha", "year": year, "population": 100_000}
                for year in [2018, 2019, 2020, 2021]
            ]
        )

        result = detect_anomalies(crime, population, threshold=3.5)
        flagged = result[result["is_anomaly"]]
        rolling = detect_anomalies(
            crime, population, method="rolling_zscore", threshold=2.0
        )

        self.assertEqual(flagged["year"].tolist(), [2021])
        self.assertEqual(flagged.iloc[0]["baseline_value"], 10)
        self.assertEqual(flagged.iloc[0]["direction"], "Increase")
        self.assertTrue(rolling[rolling["year"] == 2021].iloc[0]["is_anomaly"])
        self.assertTrue(pd.isna(result[result["year"] == 2020].iloc[0]["baseline_value"]))

    def test_state_similarity_and_clustering_are_deterministic(self):
        crime = pd.DataFrame(
            [
                {"state": state, "year": 2022, "category": category, "cases": cases}
                for state, counts in {
                    "Alpha": [90, 10],
                    "Beta": [20, 80],
                    "Gamma": [80, 20],
                    "Delta": [15, 85],
                }.items()
                for category, cases in zip(["A", "B"], counts)
            ]
        )
        population = pd.DataFrame(
            [
                {"state": state, "year": 2022, "population": 100_000}
                for state in ["Alpha", "Beta", "Gamma", "Delta"]
            ]
        )
        features = build_state_features(crime, population, 2022)

        similar = find_similar_states(features, "Alpha")
        first = cluster_state_patterns(features, 2)
        second = cluster_state_patterns(features, 2)

        self.assertEqual(similar.iloc[0]["state"], "Gamma")
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["cluster"].nunique(), 2)

    def test_allocation_scenarios_validate_budget_and_percentages(self):
        ranking = pd.DataFrame(
            {"state": ["Alpha", "Beta"], "priority_score": [80.0, 20.0]}
        )
        equal = allocate_resources(ranking, ["Alpha", "Beta"], 10, method="equal")
        priority_based = allocate_resources(
            ranking, ["Alpha", "Beta"], 10, method="priority"
        )
        custom = allocate_resources(
            ranking,
            ["Alpha", "Beta"],
            10,
            method="custom",
            custom_shares={"Alpha": 50, "Beta": 25},
        )

        self.assertEqual(equal["allocation_amount"].tolist(), [5.0, 5.0])
        self.assertEqual(priority_based["allocation_share"].tolist(), [0.8, 0.2])
        self.assertEqual(custom["allocation_amount"].tolist(), [5.0, 2.5])
        with self.assertRaises(ValueError):
            allocate_resources(
                ranking,
                ["Alpha", "Beta"],
                10,
                method="custom",
                custom_shares={"Alpha": 70, "Beta": 40},
            )
        with self.assertRaises(ValueError):
            allocate_resources(ranking, ["Alpha"], -1)

    def test_pdf_report_contains_a_valid_pdf_header(self):
        dataset = load_default_dataset()

        report = build_pdf_report(dataset, dataset.years[-1], None, None)

        self.assertTrue(report.startswith(b"%PDF-"))
        self.assertGreater(len(report), 1000)


if __name__ == "__main__":
    unittest.main()
