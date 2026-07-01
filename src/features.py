"""
Feature engineering for day-ahead price forecasting.

Follows the "fundamentals + autoregressive" approach that both the academic
benchmark (LEAR, Lago et al. 2021) and commercial forecasters (Montel, TSOs)
use: lagged prices to capture autocorrelation + mean reversion, calendar
features to capture demand periodicity, and exogenous fundamentals (load,
renewable share) to capture supply/demand shocks that pure autoregression
misses.

NOTE: gas price / carbon (EUA) price and weather forecasts are the two
biggest fundamentals used commercially that are NOT pulled here yet — see
build_features() docstring for where to plug them in when you add those
data sources.
"""

import numpy as np
import pandas as pd

# Day-ahead prices are set 24h in advance, so at forecast time the only
# price lags you legitimately have are >= 24h old. Using shorter lags
# would leak information you wouldn't have in production.
PRICE_LAGS_HOURS = [24, 48, 168]  # yesterday, 2 days ago, same hour last week


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = df.index
    df["hour"] = idx.hour
    df["day_of_week"] = idx.dayofweek
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    df["month"] = idx.month
    # Cyclical encoding so the model doesn't treat hour 23 and hour 0 as far apart
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    return df


def add_price_lags(df: pd.DataFrame, price_col: str = "price_eur_mwh") -> pd.DataFrame:
    df = df.copy()
    for lag in PRICE_LAGS_HOURS:
        df[f"price_lag_{lag}h"] = df[price_col].shift(lag)
    # Rolling stats over the last 7 days, computed only from data available
    # at each point (shift(24) so "today" doesn't peek at itself)
    shifted = df[price_col].shift(24)
    df["price_roll_mean_7d"] = shifted.rolling(24 * 7).mean()
    df["price_roll_std_7d"] = shifted.rolling(24 * 7).std()
    return df


def add_fundamentals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Exogenous drivers. Only uses columns if present, so this stays safe to
    call even before you've wired up gas/carbon price feeds.

    To extend with the fundamentals commercial forecasters rely on most:
      - Day-ahead gas price (TTF) -> strong driver of the marginal gas
        generator that usually sets the clearing price
      - EU ETS carbon price (EUA) -> adds to marginal cost of fossil plants
      - Weather forecast (temperature, wind speed, solar irradiance) for
        the *forecast* day, not just historical generation
      - Scheduled outages / maintenance (ENTSO-E publishes this too)
    """
    df = df.copy()
    if "load_mw" in df:
        df["load_lag_24h"] = df["load_mw"].shift(24)
    if "renewable_share" in df:
        df["renewable_share_lag_24h"] = df["renewable_share"].shift(24)
    return df


CALENDAR_COLS = ["hour", "day_of_week", "is_weekend", "month", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
LAG_COLS = ["price_lag_24h", "price_lag_48h", "price_lag_168h", "price_roll_mean_7d", "price_roll_std_7d"]
FUNDAMENTAL_COLS = ["load_lag_24h", "renewable_share_lag_24h"]


def build_feature_matrix(df: pd.DataFrame, price_col: str = "price_eur_mwh") -> pd.DataFrame:
    """
    Full pipeline: calendar + lags + fundamentals, then restrict to only the
    intended modeling columns before dropping NaN rows.

    Two real bugs this guards against:
      1. ENTSO-E returns a raw column per fuel type (solar, gas, geothermal,
         etc). Some are sparsely reported or entirely absent for a given
         zone. If those raw columns were left in and dropna() ran over
         *everything*, a single always-NaN fuel-type column would wipe out
         every row in the dataset.
      2. Using the raw, unlagged `load_mw` / `renewable_share` as model
         inputs is data leakage: at day-ahead forecast time you don't
         actually know today's actual load or renewable output yet, only
         the lagged version. Only the *_lag_24h versions belong as features.
    """
    out = add_calendar_features(df)
    out = add_price_lags(out, price_col)
    out = add_fundamentals(out)

    keep_cols = [price_col] + CALENDAR_COLS + LAG_COLS + [c for c in FUNDAMENTAL_COLS if c in out.columns]
    out = out[keep_cols].dropna()
    return out


def train_test_split_by_time(df: pd.DataFrame, test_days: int = 30):
    """Time-based split — NEVER use a random split for time series, it leaks the future into training."""
    cutoff = df.index.max() - pd.Timedelta(days=test_days)
    return df[df.index <= cutoff], df[df.index > cutoff]
