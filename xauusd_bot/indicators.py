import pandas as pd
import numpy as np
import config


def calculate_rsi(df: pd.DataFrame, period: int = None) -> pd.Series:
    period = period or config.RSI_PERIOD
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_macd(df: pd.DataFrame) -> dict:
    ema_fast = df["close"].ewm(span=config.MACD_FAST, adjust=False).mean()
    ema_slow = df["close"].ewm(span=config.MACD_SLOW, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=config.MACD_SIGNAL, adjust=False).mean()
    histogram = macd_line - signal_line
    return {"macd": macd_line, "signal": signal_line, "histogram": histogram}


def calculate_ema(df: pd.DataFrame, period: int) -> pd.Series:
    return df["close"].ewm(span=period, adjust=False).mean()


def calculate_sma(df: pd.DataFrame, period: int) -> pd.Series:
    return df["close"].rolling(window=period).mean()


def calculate_bollinger_bands(df: pd.DataFrame) -> dict:
    sma = df["close"].rolling(window=config.BOLLINGER_PERIOD).mean()
    std = df["close"].rolling(window=config.BOLLINGER_PERIOD).std()
    return {
        "upper": sma + (config.BOLLINGER_STD * std),
        "middle": sma,
        "lower": sma - (config.BOLLINGER_STD * std),
    }


def calculate_stochastic(df: pd.DataFrame) -> dict:
    low_min = df["low"].rolling(window=config.STOCHASTIC_K).min()
    high_max = df["high"].rolling(window=config.STOCHASTIC_K).max()
    k = 100 * (df["close"] - low_min) / (high_max - low_min)
    d = k.rolling(window=config.STOCHASTIC_D).mean()
    return {"k": k, "d": d}


def calculate_atr(df: pd.DataFrame, period: int = None) -> pd.Series:
    period = period or config.ATR_PERIOD
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def find_support_resistance(df: pd.DataFrame, lookback: int = None) -> dict:
    lookback = lookback or config.SUPPORT_RESISTANCE_LOOKBACK
    recent = df.tail(lookback)

    highs = recent["high"].values
    lows = recent["low"].values

    pivot_highs = []
    pivot_lows = []

    for i in range(2, len(highs) - 2):
        if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and highs[i] > highs[i + 1] and highs[i] > highs[i + 2]:
            pivot_highs.append(highs[i])
        if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and lows[i] < lows[i + 1] and lows[i] < lows[i + 2]:
            pivot_lows.append(lows[i])

    resistance_levels = _cluster_levels(pivot_highs) if pivot_highs else []
    support_levels = _cluster_levels(pivot_lows) if pivot_lows else []

    return {"support": sorted(support_levels), "resistance": sorted(resistance_levels)}


def _cluster_levels(levels: list, threshold: float = 5.0) -> list:
    if not levels:
        return []
    levels = sorted(levels)
    clusters = [[levels[0]]]
    for level in levels[1:]:
        if level - clusters[-1][-1] < threshold:
            clusters[-1].append(level)
        else:
            clusters.append([level])
    return [round(np.mean(c), 2) for c in clusters]


def compute_all(df: pd.DataFrame) -> dict:
    rsi = calculate_rsi(df)
    macd = calculate_macd(df)
    ema_short = calculate_ema(df, config.EMA_SHORT)
    ema_long = calculate_ema(df, config.EMA_LONG)
    sma = calculate_sma(df, config.SMA_PERIOD)
    bollinger = calculate_bollinger_bands(df)
    stochastic = calculate_stochastic(df)
    atr = calculate_atr(df)
    sr = find_support_resistance(df)

    return {
        "rsi": rsi,
        "macd": macd["macd"],
        "macd_signal": macd["signal"],
        "macd_histogram": macd["histogram"],
        "ema_short": ema_short,
        "ema_long": ema_long,
        "sma": sma,
        "bollinger_upper": bollinger["upper"],
        "bollinger_middle": bollinger["middle"],
        "bollinger_lower": bollinger["lower"],
        "stochastic_k": stochastic["k"],
        "stochastic_d": stochastic["d"],
        "atr": atr,
        "support": sr["support"],
        "resistance": sr["resistance"],
    }
