"""
AI narrative layer: turns computed daily stats (not raw data) into a
3-4 sentence plain-English market summary using the Anthropic API.

Cost/design notes (worth knowing for interviews):
  - One API call per day (cached to disk), not per page view. A dashboard
    with 1,000 daily visitors makes 1 LLM call, not 1,000.
  - We send *computed statistics*, never the raw hourly series. Smaller
    payload, cheaper, and it forces the model to comment on things you've
    already verified numerically rather than "reading" a chart itself.
  - mock=True lets you build/test the rest of the app with zero API cost
    and no key required.
"""

import json
import os
from datetime import date
from pathlib import Path

import requests

CACHE_DIR = Path(__file__).parent.parent / "narrative_cache"
CACHE_DIR.mkdir(exist_ok=True)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-5"


def _build_prompt(stats: dict) -> str:
    return f"""You are writing a short daily market note for an Italian electricity price
dashboard. Use only the numbers below — do not invent figures.

Data for {stats.get('date')}:
- Average day-ahead price: {stats.get('avg_price')} EUR/MWh (previous day: {stats.get('prev_avg_price')} EUR/MWh)
- Price change: {stats.get('pct_change')}%
- Peak hour price: {stats.get('peak_price')} EUR/MWh at hour {stats.get('peak_hour')}
- Renewable share of load: {stats.get('renewable_share')}%
- Notable anomaly: {stats.get('anomaly_note', 'none detected')}

Write 3-4 sentences, plain English, for someone without a data science
background. State the direction and rough size of the price move and one
plausible driver based on the renewable share figure. Do not use hedging
disclaimers or mention that you are an AI."""


def _mock_narrative(stats: dict) -> str:
    direction = "rose" if (stats.get("pct_change") or 0) >= 0 else "fell"
    return (
        f"[MOCK] Day-ahead prices {direction} {abs(stats.get('pct_change', 0)):.1f}% on "
        f"{stats.get('date')}, averaging {stats.get('avg_price')} EUR/MWh. "
        f"Renewable generation covered {stats.get('renewable_share')}% of load, the largest "
        f"single factor in today's price movement. Peak price hit {stats.get('peak_price')} "
        f"EUR/MWh at hour {stats.get('peak_hour')}."
    )


def generate_market_narrative(stats: dict, api_key: str | None = None, mock: bool = False) -> str:
    cache_file = CACHE_DIR / f"{stats.get('date', date.today().isoformat())}.txt"
    if cache_file.exists():
        return cache_file.read_text()

    if mock or not api_key:
        text = _mock_narrative(stats)
        cache_file.write_text(text)
        return text

    response = requests.post(
        ANTHROPIC_URL,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        data=json.dumps({
            "model": MODEL,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": _build_prompt(stats)}],
        }),
        timeout=30,
    )
    response.raise_for_status()
    text = response.json()["content"][0]["text"]
    cache_file.write_text(text)
    return text


def compute_daily_stats(df, target_col: str = "price_eur_mwh") -> dict:
    """Build the stats dict from a day's worth of the feature dataframe."""
    today = df.iloc[-24:]
    yesterday = df.iloc[-48:-24]
    peak_idx = today[target_col].idxmax()
    return {
        "date": today.index[-1].date().isoformat(),
        "avg_price": round(today[target_col].mean(), 2),
        "prev_avg_price": round(yesterday[target_col].mean(), 2) if len(yesterday) else None,
        "pct_change": round(
            100 * (today[target_col].mean() - yesterday[target_col].mean()) / yesterday[target_col].mean(), 1
        ) if len(yesterday) and yesterday[target_col].mean() else None,
        "peak_price": round(today[target_col].max(), 2),
        "peak_hour": int(peak_idx.hour),
        "renewable_share": round(today["renewable_share"].mean() * 100, 1) if "renewable_share" in today else None,
    }
