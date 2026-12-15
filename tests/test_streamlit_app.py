import unittest
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from streamlit_app import build_map_data, load_default_dataset, upload_datasets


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


if __name__ == "__main__":
    unittest.main()
