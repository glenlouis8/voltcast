"""
Download hourly temperature for the city each grid region's demand is most
sensitive to (AC/heating load), from Open-Meteo. No API key needed.
Saves one file per region: data/raw/weather/<REGION>.parquet

    python src/weather.py

Demand swings with how hot or cold it is (everyone runs AC on a 105F day),
but the model currently has no way to see that. This is that missing signal.
"""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_DIR = Path(__file__).parent.parent / "data" / "raw" / "weather"
YEARS_OF_DATA = 5

# one point per region: the city whose temperature swings most explain that
# grid's demand swings, i.e. its biggest, most AC/heating-driven load center.
CITY_COORDS = {
    "CAL":  (36.75, -119.77),   # Fresno (Central Valley heat drives CAISO AC load more than coastal LA)
    "TEX":  (29.76, -95.37),    # Houston
    "PJM":  (39.95, -75.16),    # Philadelphia
    "MISO": (41.88, -87.63),    # Chicago
}


def fetch_region_weather(region: str, days: int = 365 * YEARS_OF_DATA) -> pd.DataFrame:
    """Download the last `days` days of hourly temperature (Celsius) for one region."""
    lat, lon = CITY_COORDS[region]
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=days)

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": "temperature_2m",
        "timezone": "UTC",
    }
    response = requests.get(URL, params=params, timeout=120)
    response.raise_for_status()
    hourly = response.json()["hourly"]

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"]),
        "temp_c": hourly["temperature_2m"],
    })
    return df.dropna().reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Download hourly temperature from Open-Meteo.")
    parser.add_argument("--region", choices=list(CITY_COORDS), help="only this region (default: all 4)")
    parser.add_argument("--days", type=int, default=365 * YEARS_OF_DATA,
                        help="how many days back to download (default: 5 years)")
    args = parser.parse_args()

    WEATHER_DIR.mkdir(parents=True, exist_ok=True)

    for region in [args.region] if args.region else list(CITY_COORDS):
        print(f"Downloading {region} weather...")
        df = fetch_region_weather(region, days=args.days)
        df.to_parquet(WEATHER_DIR / f"{region}.parquet", index=False)
        print(f"  saved {len(df):,} rows ({df['timestamp'].min()} -> {df['timestamp'].max()})")


if __name__ == "__main__":
    main()
