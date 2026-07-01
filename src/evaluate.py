"""
Evaluation metrics + statistical significance testing for comparing
forecasters. Uses MASE (not just MAE) because raw error units are
meaningless without a baseline for comparison, and the Diebold-Mariano
test because "XGBoost's MAE was lower" is not the same as "XGBoost is
statistically significantly better" — a real methodological detail that
most portfolio projects skip and most interviewers will probe.
"""

import numpy as np
import pandas as pd
from scipy import stats


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mase(y_true: pd.Series, y_pred: pd.Series, y_train: pd.Series, season_length: int = 24) -> float:
    """
    Mean Absolute Scaled Error: error relative to a naive seasonal
    forecast (predicting today's hour-N price = yesterday's hour-N price).
    MASE < 1 means "better than the naive seasonal baseline"; MASE > 1
    means your fancy model is losing to just repeating yesterday's price,
    which does happen and is worth knowing.
    """
    naive_errors = np.abs(y_train.diff(season_length).dropna())
    scale = naive_errors.mean()
    if scale == 0 or np.isnan(scale):
        return float("nan")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def diebold_mariano_test(y_true: pd.Series, pred_a: pd.Series, pred_b: pd.Series, h: int = 1):
    """
    Diebold-Mariano test: is the accuracy difference between model A and
    model B statistically significant, or could it just be noise?

    Returns (dm_stat, p_value). p_value < 0.05 conventionally means the
    difference in forecast accuracy is unlikely to be due to chance.

    Reference: Diebold & Mariano (1995), "Comparing Predictive Accuracy".
    """
    e_a = (y_true - pred_a).values
    e_b = (y_true - pred_b).values
    d = np.abs(e_a) - np.abs(e_b)  # loss differential, using absolute error

    n = len(d)
    d_mean = d.mean()

    # Newey-West style variance with lag truncation at h-1 to account for
    # autocorrelation in the loss differential series
    gamma0 = np.var(d, ddof=0)
    var_d = gamma0
    for lag in range(1, h):
        cov = np.cov(d[lag:], d[:-lag])[0, 1]
        var_d += 2 * cov
    var_d /= n

    if var_d <= 0:
        return float("nan"), float("nan")

    dm_stat = d_mean / np.sqrt(var_d)
    p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
    return float(dm_stat), float(p_value)


def summarize(y_true: pd.Series, y_train: pd.Series, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """forecasts: {"LEAR": series, "XGBoost": series, ...} -> comparison table."""
    rows = []
    for name, preds in forecasts.items():
        rows.append({
            "model": name,
            "MAE": mae(y_true, preds),
            "RMSE": rmse(y_true, preds),
            "MASE": mase(y_true, preds, y_train),
        })
    return pd.DataFrame(rows).set_index("model").sort_values("MAE")
