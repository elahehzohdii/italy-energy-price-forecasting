"""
Two forecasters, trained and compared head-to-head:

1. LEAR  — Lasso-Estimated AutoRegressive model. This is a simplified
   reimplementation of the model from Uniejewski & Weron (2021) / the
   epftoolbox benchmark (Lago et al. 2021): a linear autoregression over
   price lags + exogenous fundamentals, with L1 (Lasso) regularization so
   the model automatically zeroes out irrelevant features. It's the
   field's standard interpretable baseline — you can literally read off
   which lags/fundamentals the model is using from the coefficients.

2. XGBoost — gradient-boosted trees, consistently shown in benchmarks to
   beat both ARIMA and LEAR on raw accuracy by capturing non-linear
   interactions (e.g. "renewable share matters a lot more when load is
   already high"), at the cost of interpretability.

Reporting both, side by side, on the same test set is the point — it lets
you say something evidence-based about the accuracy/interpretability
trade-off instead of just picking one model and hoping.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


@dataclass
class ForecastResult:
    model_name: str
    y_true: pd.Series
    y_pred: pd.Series


def _xy(df: pd.DataFrame, target_col: str):
    feature_cols = [c for c in df.columns if c != target_col]
    return df[feature_cols], df[target_col]


def fit_lear(train_df: pd.DataFrame, target_col: str = "price_eur_mwh") -> Pipeline:
    X_train, y_train = _xy(train_df, target_col)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        # LassoCV picks the regularization strength via time-series-aware
        # cross-validation instead of a single fixed alpha.
        # Note: scikit-learn >=1.9 removed `n_alphas` in favor of passing
        # an integer directly to `alphas` (same effect: auto-generate that
        # many candidate alphas along the regularization path).
        ("lasso", LassoCV(cv=5, alphas=50, max_iter=20000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def fit_xgboost(train_df: pd.DataFrame, target_col: str = "price_eur_mwh") -> XGBRegressor:
    X_train, y_train = _xy(train_df, target_col)
    model = XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)
    return model


def predict(model, test_df: pd.DataFrame, target_col: str = "price_eur_mwh") -> pd.Series:
    X_test, _ = _xy(test_df, target_col)
    preds = model.predict(X_test)
    return pd.Series(preds, index=test_df.index, name="prediction")


def lear_feature_importance(pipe: Pipeline, feature_names: list[str], top_n: int = 15) -> pd.Series:
    """Which features the LEAR model actually kept (non-zero Lasso coefficients) — useful for the AI narrative and for explaining the model in interviews."""
    coefs = pipe.named_steps["lasso"].coef_
    s = pd.Series(coefs, index=feature_names).sort_values(key=np.abs, ascending=False)
    return s.head(top_n)
