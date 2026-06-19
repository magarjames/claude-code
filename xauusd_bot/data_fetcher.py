import requests
import pandas as pd
from datetime import datetime
import config


def fetch_intraday(interval: str = "15min") -> pd.DataFrame:
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "FX_INTRADAY",
        "from_symbol": config.SYMBOL,
        "to_symbol": config.CURRENCY,
        "interval": interval,
        "outputsize": "full",
        "apikey": config.ALPHA_VANTAGE_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    series_key = f"Time Series FX (Intraday)"
    for key in data:
        if "Time Series" in key:
            series_key = key
            break

    if series_key not in data:
        raise ValueError(f"No data returned. Response: {list(data.keys())}")

    series = data[series_key]
    rows = []
    for timestamp, values in series.items():
        rows.append({
            "timestamp": pd.Timestamp(timestamp),
            "open": float(values["1. open"]),
            "high": float(values["2. high"]),
            "low": float(values["3. low"]),
            "close": float(values["4. close"]),
        })

    df = pd.DataFrame(rows)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def fetch_daily() -> pd.DataFrame:
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "FX_DAILY",
        "from_symbol": config.SYMBOL,
        "to_symbol": config.CURRENCY,
        "outputsize": "full",
        "apikey": config.ALPHA_VANTAGE_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    series_key = "Time Series FX (Daily)"
    for key in data:
        if "Time Series" in key:
            series_key = key
            break

    if series_key not in data:
        raise ValueError(f"No data returned. Response: {list(data.keys())}")

    series = data[series_key]
    rows = []
    for timestamp, values in series.items():
        rows.append({
            "timestamp": pd.Timestamp(timestamp),
            "open": float(values["1. open"]),
            "high": float(values["2. high"]),
            "low": float(values["3. low"]),
            "close": float(values["4. close"]),
        })

    df = pd.DataFrame(rows)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_current_price() -> dict:
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "CURRENCY_EXCHANGE_RATE",
        "from_currency": config.SYMBOL,
        "to_currency": config.CURRENCY,
        "apikey": config.ALPHA_VANTAGE_API_KEY,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    rate_data = data.get("Realtime Currency Exchange Rate", {})
    return {
        "price": float(rate_data.get("5. Exchange Rate", 0)),
        "bid": float(rate_data.get("8. Bid Price", 0)),
        "ask": float(rate_data.get("9. Ask Price", 0)),
        "timestamp": rate_data.get("6. Last Refreshed", str(datetime.utcnow())),
    }
