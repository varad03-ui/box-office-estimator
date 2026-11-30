"""Movie box-office regression project.

Project by Varad Kulkarni
Certificate Program in Business Analytics in Gen and Agentic AI
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


FEATURES = ["budget_m", "summer", "holiday", "sequel", "rated_r"]
TARGET = "gross_m"
TEST_SIZE = 0.30
RANDOM_STATE = 42
SUMMER_MONTHS = {5, 6, 7, 8}
HOLIDAY_MONTHS = {11, 12}
SEQUEL_PATTERN = re.compile(
    r"\b(?:part|chapter|volume|vol\.?)\s*(?:[ivxlcdm]+|\d+)\b"
    r"|\b(?:ii|iii|iv|v|vi|vii|viii|ix|x)\b"
    r"|\b(?:2|3|4|5|6|7|8|9|10)\b",
    flags=re.IGNORECASE,
)


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _resolve_column(columns: list[str], aliases: tuple[str, ...], label: str) -> str:
    normalized = {_normalize_name(column): column for column in columns}
    for alias in aliases:
        if _normalize_name(alias) in normalized:
            return normalized[_normalize_name(alias)]
    raise ValueError(
        f"Could not find the {label} column. Available columns: {columns}. "
        "Provide a CSV with the required movie fields or update the column aliases in this module."
    )


def _money_to_number(series: pd.Series) -> pd.Series:
    """Convert numeric or currency-formatted values to numeric dollar amounts."""
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.str.replace(r"[,$\s]", "", regex=True)
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "-": pd.NA})
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_release_dates(series: pd.Series) -> pd.Series:
    """Parse dates while interpreting two-digit years as historical movie dates.

    The source movie file uses dates such as 12-Jun-98. Generic date parsers may
    interpret years like 75 as 2075. This dataset ends around 2010, so 00–10 map
    to 2000–2010 and 11–99 map to 1911–1999. Four-digit and year-only values are
    parsed normally.
    """
    values = series.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    short_year_mask = values.str.fullmatch(r"\d{1,2}-[A-Za-z]{3}-\d{2}").fillna(False)

    if short_year_mask.any():
        parts = values.loc[short_year_mask].str.extract(
            r"^(\d{1,2})-([A-Za-z]{3})-(\d{2})$"
        )
        two_digit_year = parts[2].astype(int)
        full_year = two_digit_year.where(two_digit_year <= 10, 1900 + two_digit_year)
        full_year = full_year.where(two_digit_year > 10, 2000 + two_digit_year)
        expanded = parts[0] + "-" + parts[1] + "-" + full_year.astype(str)
        parsed.loc[short_year_mask] = pd.to_datetime(
            expanded, format="%d-%b-%Y", errors="coerce"
        ).to_numpy()

    other_mask = ~short_year_mask
    if other_mask.any():
        parsed.loc[other_mask] = pd.to_datetime(
            values.loc[other_mask], format="mixed", errors="coerce", dayfirst=True
        ).to_numpy()
    return parsed


def prepare_data(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the CSV, clean core fields, and create the required model features.

    The money columns in the dataset are dollar amounts. They are converted
    to millions of dollars to keep model inputs and outputs on an interpretable scale.
    Missing MPAA ratings become rated_r=0.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place movies_project.csv in data/, or run: python download_data.py"
        )

    raw = pd.read_csv(path)
    columns = list(raw.columns)
    source_rows = len(raw)

    title_col = _resolve_column(columns, ("title", "movie title", "movie"), "movie title")
    date_col = _resolve_column(columns, ("release date", "release_date", "date"), "release date")
    budget_col = _resolve_column(
        columns, ("production budget", "production_budget", "budget"), "production budget"
    )
    gross_col = _resolve_column(
        columns,
        ("worldwide gross", "worldwide_gross", "worldwide earnings", "gross"),
        "worldwide gross",
    )
    rating_col = _resolve_column(
        columns, ("mpaa rating", "mpa rating", "mpaa_rating", "rating"), "MPAA rating"
    )

    data = pd.DataFrame(
        {
            "title": raw[title_col].astype("string").str.strip(),
            "release_date_raw": raw[date_col],
            "production_budget_usd": _money_to_number(raw[budget_col]),
            "worldwide_gross_usd": _money_to_number(raw[gross_col]),
            "mpaa_rating": raw[rating_col].astype("string").str.strip(),
        }
    )
    data["release_date"] = _parse_release_dates(data["release_date_raw"])

    missing_required = data[
        ["title", "release_date", "production_budget_usd", "worldwide_gross_usd"]
    ].isna().any(axis=1)
    dropped_missing = int(missing_required.sum())
    data = data.loc[~missing_required].copy()

    low_budget = data["production_budget_usd"] < 1_000_000
    dropped_low_budget = int(low_budget.sum())
    data = data.loc[~low_budget].copy()

    no_gross = data["worldwide_gross_usd"] <= 0
    dropped_nonpositive_gross = int(no_gross.sum())
    data = data.loc[~no_gross].copy()

    data["budget_m"] = data["production_budget_usd"] / 1_000_000
    data["gross_m"] = data["worldwide_gross_usd"] / 1_000_000
    data["release_month"] = data["release_date"].dt.month.astype(int)
    data["summer"] = data["release_month"].isin(SUMMER_MONTHS).astype(int)
    data["holiday"] = data["release_month"].isin(HOLIDAY_MONTHS).astype(int)
    data["sequel"] = data["title"].fillna("").map(
        lambda title: int(bool(SEQUEL_PATTERN.search(str(title))))
    )
    data["rated_r"] = (
        data["mpaa_rating"].fillna("").str.strip().str.upper().eq("R").astype(int)
    )

    report = {
        "source_rows": source_rows,
        "dropped_missing_required_fields": dropped_missing,
        "dropped_budget_below_1m": dropped_low_budget,
        "dropped_nonpositive_gross": dropped_nonpositive_gross,
        "clean_rows": len(data),
    }
    return data.reset_index(drop=True), report


def budget_band(budget_m: float) -> str:
    """Return the lecture's budget band for the approximate estimate range."""
    if budget_m < 20:
        return "Under $20M"
    if budget_m < 60:
        return "$20M to under $60M"
    return "$60M and above"


def fit_and_evaluate(data: pd.DataFrame) -> dict[str, Any]:
    """Fit a training-mean baseline, budget-only model, and full linear model."""
    missing = [column for column in [*FEATURES, TARGET] if column not in data.columns]
    if missing:
        raise ValueError(f"Prepared data is missing required columns: {missing}")
    if len(data) < 10:
        raise ValueError("At least 10 cleaned movie rows are needed for a train/test split.")

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    baseline_predictions = np.full(len(y_test), float(y_train.mean()))
    budget_model = LinearRegression()
    budget_model.fit(X_train[["budget_m"]], y_train)
    budget_predictions = budget_model.predict(X_test[["budget_m"]])

    full_model = LinearRegression()
    full_model.fit(X_train, y_train)
    full_predictions = full_model.predict(X_test)
    full_predictions = np.maximum(full_predictions, 0)

    candidates = {
        "Training-mean baseline": baseline_predictions,
        "Budget-only linear regression": budget_predictions,
        "Full linear regression": full_predictions,
    }
    metric_rows = []
    for name, predictions in candidates.items():
        metric_rows.append(
            {
                "model": name,
                "MAE (USD millions)": mean_absolute_error(y_test, predictions),
                "R-squared": r2_score(y_test, predictions),
            }
        )
    metrics = pd.DataFrame(metric_rows).set_index("model")

    test_predictions = pd.DataFrame(
        {
            "title": data.loc[X_test.index, "title"].to_numpy(),
            "budget_m": X_test["budget_m"].to_numpy(),
            "actual_gross_m": y_test.to_numpy(),
            "predicted_gross_m": full_predictions,
        },
        index=X_test.index,
    )
    test_predictions["absolute_error_m"] = (
        test_predictions["actual_gross_m"] - test_predictions["predicted_gross_m"]
    ).abs()
    overall_mae = float(test_predictions["absolute_error_m"].mean())

    band_errors = {}
    for band in ("Under $20M", "$20M to under $60M", "$60M and above"):
        errors = test_predictions.loc[
            test_predictions["budget_m"].map(budget_band).eq(band), "absolute_error_m"
        ]
        if not errors.empty:
            band_errors[band] = float(errors.mean())

    coefficient_table = pd.DataFrame(
        {"feature": FEATURES, "coefficient": full_model.coef_}
    ).set_index("feature")

    error_band_table = (
        test_predictions.assign(budget_band=test_predictions["budget_m"].map(budget_band))
        .groupby("budget_band", observed=False)
        .agg(movie_count=("absolute_error_m", "size"), band_mae_m=("absolute_error_m", "mean"))
        .reindex(["Under $20M", "$20M to under $60M", "$60M and above"])
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "metrics": metrics,
        "baseline_predictions": baseline_predictions,
        "budget_model": budget_model,
        "budget_predictions": budget_predictions,
        "full_model": full_model,
        "full_predictions": full_predictions,
        "test_predictions": test_predictions,
        "overall_mae_m": overall_mae,
        "band_errors_m": band_errors,
        "error_band_table": error_band_table,
        "coefficient_table": coefficient_table,
    }


@dataclass
class BoxOfficeEstimator:
    """Reusable predictor returning a point estimate and a historical error range."""

    model: LinearRegression
    band_errors_m: dict[str, float]
    overall_mae_m: float

    def estimate(
        self,
        budget_m: float,
        summer: int,
        holiday: int,
        sequel: int,
        rated_r: int,
    ) -> dict[str, float | str]:
        """Estimate worldwide gross in millions of dollars for one new movie."""
        values = {
            "budget_m": float(budget_m),
            "summer": int(summer),
            "holiday": int(holiday),
            "sequel": int(sequel),
            "rated_r": int(rated_r),
        }
        input_frame = pd.DataFrame([values], columns=FEATURES)
        prediction_m = max(0.0, float(self.model.predict(input_frame)[0]))
        band = budget_band(float(budget_m))
        error_m = float(self.band_errors_m.get(band, self.overall_mae_m))
        return {
            "prediction_m": prediction_m,
            "lower_bound_m": max(0.0, prediction_m - error_m),
            "upper_bound_m": prediction_m + error_m,
            "budget_band": band,
            "typical_error_m": error_m,
        }
