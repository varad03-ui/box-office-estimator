"""Run the complete box-office estimation pipeline from the VS Code terminal.

Project by Varad Kulkarni
Certificate Program in Business Analytics in Gen and Agentic AI
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.box_office import BoxOfficeEstimator, fit_and_evaluate, prepare_data


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the movie box-office estimator project.")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "movies_project.csv",
        help="Path to a movie dataset CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Folder where metrics, predictions, and the fitted model are saved.",
    )
    args = parser.parse_args()

    data, cleaning_report = prepare_data(args.data)
    results = fit_and_evaluate(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("\nBOX OFFICE ESTIMATOR | worldwide gross in USD millions")
    print("Cleaning summary:")
    for label, value in cleaning_report.items():
        print(f"  {label.replace('_', ' ')}: {value:,}")

    print("\nTest-set model comparison:")
    print(results["metrics"].round(3).to_string())
    print("\nFull-model coefficients (gross millions per feature unit):")
    print(results["coefficient_table"].round(3).to_string())
    print(f"\nIntercept: {results['full_model'].intercept_:.3f} USD millions")
    print("\nHistorical error by budget band:")
    print(results["error_band_table"].round(3).to_string())

    estimator = BoxOfficeEstimator(
        model=results["full_model"],
        band_errors_m=results["band_errors_m"],
        overall_mae_m=results["overall_mae_m"],
    )
    example = estimator.estimate(
        budget_m=35, summer=1, holiday=0, sequel=1, rated_r=0
    )
    print("\nExample estimate (budget $35M, summer, not holiday, sequel, not R-rated):")
    print(
        f"  Point estimate: ${example['prediction_m']:.1f}M; "
        f"approximate range: ${example['lower_bound_m']:.1f}M to "
        f"${example['upper_bound_m']:.1f}M ({example['budget_band']})"
    )

    results["metrics"].to_csv(args.output_dir / "model_metrics.csv")
    results["test_predictions"].to_csv(args.output_dir / "test_predictions.csv", index=False)
    results["error_band_table"].to_csv(args.output_dir / "error_by_budget_band.csv")
    results["coefficient_table"].to_csv(args.output_dir / "model_coefficients.csv")
    (args.output_dir / "cleaning_report.json").write_text(
        json.dumps(cleaning_report, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {
            "model": results["full_model"],
            "band_errors_m": results["band_errors_m"],
            "overall_mae_m": results["overall_mae_m"],
            "features": ["budget_m", "summer", "holiday", "sequel", "rated_r"],
        },
        args.output_dir / "box_office_model.joblib",
    )
    print(f"\nSaved project outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
