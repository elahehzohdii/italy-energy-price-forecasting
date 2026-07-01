"""
Pull day-ahead electricity price, load, and generation-mix data from the
ENTSO-E Transparency Platform for a given bidding zone.

Requires a free ENTSO-E API key (see ../.env.example).
Docs: https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html
Python client: https://github.com/EnergieID/entsoe-py
"""

import os
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(__file__).parent.parent / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)

# Italy's day-ahead market is split into bidding zones (IT_NORD, IT_CNOR, IT_SUD, ...).
# IT_NORD is the largest / most liquid zone and the one most commonly used as "the" Italian price.
DEFAULT_ZONE = "IT_NORD"


def get_client():
    from entsoe import EntsoePandasClient

    api_key = os.getenv("ENTSOE_API_KEY")
    if not api_key or api_key == "your_entsoe_key_here":
        raise RuntimeError(
            "Set ENTSOE_API_KEY in a .env file (copy .env.example -> .env and fill it in)."
        )
    return EntsoePandasClient(api_key=api_key)


def fetch_day_ahead_prices(start: pd.Timestamp, end: pd.Timestamp, zone: str = DEFAULT_ZONE) -> pd.Series:
    """Hourly day-ahead prices in EUR/MWh."""
    client = get_client()
    return client.query_day_ahead_prices(zone, start=start, end=end)


def fetch_load(start: pd.Timestamp, end: pd.Timestamp, zone: str = DEFAULT_ZONE) -> pd.Series:
    """Actual total system load in MW."""
    client = get_client()
    return client.query_load(zone, start=start, end=end)["Actual Load"]


def fetch_generation_mix(start: pd.Timestamp, end: pd.Timestamp, zone: str = DEFAULT_ZONE) -> pd.DataFrame:
    """Generation by fuel type (MW), one column per source (solar, wind onshore, gas, etc.)."""
    client = get_client()
    return client.query_generation(zone, start=start, end=end)


def build_dataset(start: pd.Timestamp, end: pd.Timestamp, zone: str = DEFAULT_ZONE,
                   use_cache: bool = True) -> pd.DataFrame:
    """
    Pull prices + load + generation mix and join them into a single hourly
    DataFrame indexed by timestamp. Caches to parquet so repeated runs don't
    re-hit the API (ENTSO-E rate-limits aggressively).
    """
    cache_file = CACHE_DIR / f"{zone}_{start.date()}_{end.date()}.parquet"
    if use_cache and cache_file.exists():
        return pd.read_parquet(cache_file)

    prices = fetch_day_ahead_prices(start, end, zone).rename("price_eur_mwh")
    load = fetch_load(start, end, zone).rename("load_mw")
    gen_mix = fetch_generation_mix(start, end, zone)

    # Flatten multi-level columns if entsoe-py returns (fuel_type, actual/consumption) tuples
    if isinstance(gen_mix.columns, pd.MultiIndex):
        gen_mix.columns = ["_".join(c).strip().lower().replace(" ", "_") for c in gen_mix.columns]

    # IMPORTANT: ENTSO-E reports load and generation at a finer resolution
    # than day-ahead prices for many zones (often 15-minute vs hourly).
    # Concatenating series at different frequencies without resampling first
    # produces a mostly-empty union index, and the dropna() step downstream
    # would silently wipe out the entire dataset. Normalize everything to
    # hourly before joining.
    prices = prices.resample("h").mean()
    load = load.resample("h").mean()
    gen_mix = gen_mix.resample("h").mean()

    df = pd.concat([prices, load, gen_mix], axis=1, join="inner").sort_index()
    df.index.name = "timestamp"

    if df.empty:
        raise RuntimeError(
            f"No overlapping hourly data returned from ENTSO-E for zone={zone} "
            f"between {start} and {end}. Check that your API key has "
            f"'Restful API' access enabled and that the zone code is valid."
        )

    # Derived fundamentals that matter for price formation
    renewable_cols = [c for c in df.columns if any(k in c for k in ["solar", "wind"])]
    if renewable_cols:
        df["renewable_gen_mw"] = df[renewable_cols].sum(axis=1)
        df["renewable_share"] = (df["renewable_gen_mw"] / df["load_mw"]).clip(0, 1)

    df.to_parquet(cache_file)
    return df


if __name__ == "__main__":
    end = pd.Timestamp.now(tz="Europe/Rome").floor("h")
    start = end - pd.Timedelta(days=90)
    data = build_dataset(start, end)
    print(data.tail())
    print(f"\nRows: {len(data)}  |  Date range: {data.index.min()} -> {data.index.max()}")
