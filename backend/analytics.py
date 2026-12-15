"""Exploratory aggregate analyses for the Streamlit dashboard."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import erfc, sqrt

import numpy as np
import pandas as pd

LAKH = 100_000


def mann_kendall_test(values: pd.Series, minimum_observations: int = 5) -> dict[str, object]:
    """Return a tie-adjusted Mann-Kendall monotonic trend test summary."""
    series = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    count = len(series)
    result: dict[str, object] = {
        "observations": count,
        "kendall_tau": np.nan,
        "z_score": np.nan,
        "p_value": np.nan,
        "direction": "Insufficient observations",
        "significant": False,
    }
    if count < minimum_observations:
        return result
    score = 0
    for left in range(count - 1):
        score += int(np.sign(series[left + 1 :] - series[left]).sum())
    tie_counts = pd.Series(series).value_counts().to_numpy(dtype=float)
    tie_adjustment = np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5))
    variance = (
        count * (count - 1) * (2 * count + 5) - tie_adjustment
    ) / 18
    tau = score / (count * (count - 1) / 2)
    if variance <= 0:
        z_score = 0.0
        p_value = 1.0
    elif score > 0:
        z_score = (score - 1) / sqrt(variance)
        p_value = erfc(abs(z_score) / sqrt(2))
    elif score < 0:
        z_score = (score + 1) / sqrt(variance)
        p_value = erfc(abs(z_score) / sqrt(2))
    else:
        z_score = 0.0
        p_value = 1.0
    direction = (
        "Increasing"
        if tau > 0.05
        else "Decreasing"
        if tau < -0.05
        else "No monotonic trend"
    )
    result.update(
        {
            "kendall_tau": float(tau),
            "z_score": float(z_score),
            "p_value": float(p_value),
            "direction": direction,
            "significant": bool(p_value < 0.05),
        }
    )
    return result


def detect_anomalies(
    crime: pd.DataFrame,
    population: pd.DataFrame,
    metric: str = "cases",
    window: int = 3,
    threshold: float = 3.5,
    method: str = "robust_mad",
) -> pd.DataFrame:
    """Flag unusual values against the preceding available observations."""
    required = {"state", "year", "category", "cases"}
    if not required.issubset(crime.columns):
        raise ValueError(f"Crime data must include {', '.join(sorted(required))}.")
    if metric not in {"cases", "rate"}:
        raise ValueError("Metric must be 'cases' or 'rate'.")
    if method not in {"robust_mad", "rolling_zscore"}:
        raise ValueError("Method must be 'robust_mad' or 'rolling_zscore'.")
    if window < 2:
        raise ValueError("At least two prior observations are required.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be a positive finite number.")

    observations = crime.groupby(
        ["state", "year", "category"], as_index=False
    )["cases"].sum()
    value_column = "cases"
    if metric == "rate":
        if not {"state", "year", "population"}.issubset(population.columns):
            raise ValueError("Rate analysis requires state-year population data.")
        population_values = population[["state", "year", "population"]].drop_duplicates(
            ["state", "year"], keep="last"
        )
        observations = observations.merge(
            population_values, on=["state", "year"], how="left"
        )
        observations["value"] = np.where(
            observations["population"] > 0,
            observations["cases"] / observations["population"] * LAKH,
            np.nan,
        )
        value_column = "value"

    records: list[dict[str, object]] = []
    for (state, category), group in observations.groupby(["state", "category"]):
        group = group.sort_values("year")
        values = pd.to_numeric(group[value_column], errors="coerce")
        years = group["year"].tolist()
        for index, (_, row) in enumerate(group.iterrows()):
            baseline_values = values.iloc[max(0, index - window) : index].dropna()
            observed = values.iloc[index]
            enough_history = len(baseline_values) >= window
            baseline = (
                float(
                    baseline_values.median()
                    if method == "robust_mad"
                    else baseline_values.mean()
                )
                if enough_history
                else np.nan
            )
            robust_z = np.nan
            flagged = False
            if pd.notna(observed) and pd.notna(baseline) and enough_history:
                difference = float(observed - baseline)
                if method == "robust_mad":
                    deviations = (baseline_values - baseline).abs()
                    scale = float(deviations.median()) * 1.4826
                else:
                    scale = float(baseline_values.std(ddof=1))
                if scale > 0:
                    robust_z = difference / scale
                elif difference != 0:
                    robust_z = float(np.copysign(np.inf, difference))
                flagged = abs(robust_z) >= threshold
            difference = (
                float(observed - baseline)
                if pd.notna(observed) and pd.notna(baseline)
                else np.nan
            )
            percent = (
                difference / abs(baseline) * 100
                if pd.notna(difference) and baseline != 0
                else np.nan
            )
            records.append(
                {
                    "state": state,
                    "category": category,
                    "year": years[index],
                    "observed_value": observed,
                    "baseline_value": baseline,
                    "absolute_deviation": difference,
                    "percentage_deviation": percent,
                    "robust_z": robust_z,
                    "history_observations": len(baseline_values),
                    "detection_method": method,
                    "is_anomaly": bool(flagged),
                    "direction": (
                        "Increase"
                        if flagged and difference > 0
                        else "Decrease"
                        if flagged
                        else "Not flagged"
                    ),
                }
            )
    return pd.DataFrame.from_records(records)


def build_state_features(
    crime: pd.DataFrame,
    population: pd.DataFrame,
    year: int,
    metric: str = "category_mix",
    category: str | None = None,
) -> pd.DataFrame:
    """Build one row per state from category shares or rates for one year."""
    if metric not in {"category_mix", "rate"}:
        raise ValueError("Feature metric must be 'category_mix' or 'rate'.")
    year_data = crime[crime["year"] == year]
    if category:
        year_data = year_data[year_data["category"] == category]
    if year_data.empty:
        return pd.DataFrame()
    features = year_data.pivot_table(
        index="state", columns="category", values="cases", aggfunc="sum", fill_value=0
    ).sort_index(axis=1)
    if metric == "category_mix":
        totals = features.sum(axis=1).replace(0, np.nan)
        return features.div(totals, axis=0).fillna(0)

    if not {"state", "year", "population"}.issubset(population.columns):
        raise ValueError("Rate features require state-year population data.")
    year_population = population[population["year"] == year].drop_duplicates(
        "state", keep="last"
    ).set_index("state")["population"]
    year_population = pd.to_numeric(year_population, errors="coerce")
    features = features.mul(LAKH).div(year_population, axis=0)
    return features.loc[year_population.reindex(features.index).gt(0)].dropna()


def _standardized_values(features: pd.DataFrame) -> np.ndarray:
    if features.empty or features.shape[0] < 2:
        raise ValueError("At least two states with data are required.")
    values = features.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("State features contain missing or non-numeric values.")
    means = values.mean(axis=0)
    scales = values.std(axis=0)
    scales[scales == 0] = 1
    return (values - means) / scales


def find_similar_states(features: pd.DataFrame, selected_state: str) -> pd.DataFrame:
    """Rank states by standardized Euclidean similarity to the selected state."""
    if selected_state not in features.index:
        raise ValueError(f"No feature data is available for {selected_state}.")
    values = _standardized_values(features)
    selected_index = features.index.get_loc(selected_state)
    distances = np.linalg.norm(values - values[selected_index], axis=1)
    scale = np.sqrt(max(features.shape[1], 1))
    result = pd.DataFrame(
        {
            "state": features.index,
            "distance": distances,
            "similarity_percent": np.exp(-distances / scale) * 100,
        }
    )
    return (
        result[result["state"] != selected_state]
        .sort_values(["distance", "state"])
        .reset_index(drop=True)
    )


def cluster_state_patterns(
    features: pd.DataFrame,
    cluster_count: int,
    random_state: int = 42,
    max_iterations: int = 100,
) -> pd.DataFrame:
    """Cluster standardized state features with deterministic k-means."""
    values = _standardized_values(features)
    state_count = len(features)
    if not 2 <= cluster_count < state_count:
        raise ValueError("Cluster count must be at least 2 and less than state count.")
    if max_iterations < 1:
        raise ValueError("At least one clustering iteration is required.")

    rng = np.random.default_rng(random_state)
    centers = values[rng.choice(state_count, size=cluster_count, replace=False)].copy()
    labels = np.zeros(state_count, dtype=int)
    for _ in range(max_iterations):
        distances = np.linalg.norm(values[:, None, :] - centers[None, :, :], axis=2)
        labels = distances.argmin(axis=1)
        new_centers = centers.copy()
        nearest_distances = distances.min(axis=1)
        for cluster in range(cluster_count):
            members = values[labels == cluster]
            if len(members):
                new_centers[cluster] = members.mean(axis=0)
            else:
                new_centers[cluster] = values[int(nearest_distances.argmax())]
        if np.allclose(new_centers, centers):
            centers = new_centers
            break
        centers = new_centers

    centered = values - values.mean(axis=0)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    projected = centered @ components[: min(2, components.shape[0])].T
    if projected.shape[1] == 1:
        projected = np.column_stack([projected[:, 0], np.zeros(state_count)])
    return pd.DataFrame(
        {
            "state": features.index,
            "cluster": labels + 1,
            "component_1": projected[:, 0],
            "component_2": projected[:, 1],
        }
    )


def allocate_resources(
    ranking: pd.DataFrame,
    states: Sequence[str],
    budget: float,
    method: str = "priority",
    custom_shares: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Create an explicitly hypothetical allocation for selected states."""
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Budget must be a non-negative finite number.")
    if method not in {"equal", "priority", "custom"}:
        raise ValueError("Method must be 'equal', 'priority', or 'custom'.")
    selected = list(dict.fromkeys(states))
    if not selected:
        raise ValueError("Select at least one state.")
    if not {"state", "priority_score"}.issubset(ranking.columns):
        raise ValueError("Priority ranking must include state and priority_score.")
    available = set(ranking["state"])
    missing = [state for state in selected if state not in available]
    if missing:
        raise ValueError(f"No priority score is available for: {', '.join(missing)}.")

    result = ranking.set_index("state").reindex(selected)[["priority_score"]].reset_index()
    if method == "equal":
        weights = np.ones(len(selected), dtype=float)
        basis = "Equal split"
    elif method == "priority":
        weights = pd.to_numeric(result["priority_score"], errors="coerce").fillna(0).clip(lower=0).to_numpy()
        if weights.sum() == 0:
            weights = np.ones(len(selected), dtype=float)
            basis = "Equal split (all selected scores are zero or missing)"
        else:
            basis = "Proportional to selected priority scores"
    else:
        shares = [float((custom_shares or {}).get(state, 0)) for state in selected]
        if any(not np.isfinite(share) or share < 0 or share > 100 for share in shares):
            raise ValueError("Custom shares must be between 0 and 100 percent.")
        if sum(shares) > 100 + 1e-9:
            raise ValueError("Custom shares cannot exceed 100 percent in total.")
        weights = np.asarray(shares, dtype=float)
        basis = "User-entered percentages"

    result["allocation_share"] = weights / 100 if method == "custom" else weights / weights.sum()
    result["allocation_amount"] = result["allocation_share"] * budget
    result["allocation_basis"] = basis
    return result
