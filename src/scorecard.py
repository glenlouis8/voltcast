"""
Grade yesterday's forecast against today's real numbers.

    python src/scorecard.py --region CAL

inference.py saves a dated copy of every forecast it makes (storage.py's
forecast history). By the next day, the EIA data for those same hours has
come in for real. This script lines the two up hour-by-hour and measures how
far off we were — the forecast equivalent of checking a graded test against
the answer key, not just re-simulating the model like drift.py does.
"""

import argparse
from datetime import timedelta

import mlflow
import pandas as pd

from ingestion import RAW_DIR
from mlflow_setup import setup_mlflow
from storage import load_forecast_snapshot


def grade(region: str, date: str) -> None:
    forecast = load_forecast_snapshot(region, date)
    if forecast is None:
        print(f"{region}: no forecast snapshot saved for {date}, nothing to grade yet")
        return

    raw_path = RAW_DIR / f"{region}.parquet"
    if not raw_path.exists():
        print(f"{region}: no raw data on disk to grade against (run ingestion.py first)")
        return
    actual = pd.read_parquet(raw_path)[["timestamp", "load_mw"]]
    actual["timestamp"] = actual["timestamp"].dt.tz_localize("UTC")  # stored naive but is UTC, same as inference.py

    # only the hours we have BOTH a prediction and a real number for
    merged = forecast.merge(actual, on="timestamp", how="inner")
    if merged.empty:
        print(f"{region}: forecast from {date} has no matching actual hours yet")
        return

    error = (merged["predicted_load_mw"] - merged["load_mw"]).abs()
    mae = error.mean()
    wape = mae / merged["load_mw"].mean() * 100

    print(f"\n{region}: graded {date}'s forecast against {len(merged)} real hours")
    print(f"  MAE:  {mae:,.0f} MW")
    print(f"  WAPE: {wape:.2f}%")

    setup_mlflow()
    mlflow.set_experiment(f"voltcast-{region}")
    with mlflow.start_run(run_name=f"scorecard-{region}-{date}"):
        mlflow.log_metrics({
            "scorecard_mae_mw": mae,
            "scorecard_wape": wape,
            "scorecard_hours_graded": len(merged),
        })
        mlflow.set_tag("forecast_date", date)


def main():
    parser = argparse.ArgumentParser(description="Grade a past forecast against the real demand that came in.")
    parser.add_argument("--region", choices=["CAL", "TEX", "PJM", "MISO"], default="CAL")
    parser.add_argument("--date", help="forecast date to grade, YYYY-MM-DD (default: yesterday)")
    args = parser.parse_args()

    date = args.date or (pd.Timestamp.now(tz="UTC") - timedelta(days=1)).strftime("%Y-%m-%d")
    grade(args.region, date)


if __name__ == "__main__":
    main()
