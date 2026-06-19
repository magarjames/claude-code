import pandas as pd
from datetime import datetime
import indicators
import config


class Signal:
    def __init__(self, direction: str, strength: int, price: float,
                 stop_loss: float, take_profit: float, reasons: list[str],
                 indicator_values: dict, timestamp: str = None):
        self.direction = direction  # "BUY", "SELL", "NEUTRAL"
        self.strength = strength  # 1-5
        self.price = price
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.reasons = reasons
        self.indicator_values = indicator_values
        self.timestamp = timestamp or datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "strength": self.strength,
            "price": self.price,
            "stop_loss": round(self.stop_loss, 2),
            "take_profit": round(self.take_profit, 2),
            "reasons": self.reasons,
            "indicator_values": self.indicator_values,
            "timestamp": self.timestamp,
        }


def generate_signal(df: pd.DataFrame) -> Signal:
    ind = indicators.compute_all(df)
    last = len(df) - 1
    price = df["close"].iloc[last]

    bullish_score = 0
    bearish_score = 0
    reasons = []

    rsi_val = ind["rsi"].iloc[last]
    if rsi_val < config.RSI_OVERSOLD:
        bullish_score += 2
        reasons.append(f"RSI oversold ({rsi_val:.1f})")
    elif rsi_val > config.RSI_OVERBOUGHT:
        bearish_score += 2
        reasons.append(f"RSI overbought ({rsi_val:.1f})")
    elif rsi_val < 45:
        bullish_score += 1
        reasons.append(f"RSI leaning bullish ({rsi_val:.1f})")
    elif rsi_val > 55:
        bearish_score += 1
        reasons.append(f"RSI leaning bearish ({rsi_val:.1f})")

    macd_val = ind["macd"].iloc[last]
    macd_sig = ind["macd_signal"].iloc[last]
    macd_hist = ind["macd_histogram"].iloc[last]
    macd_hist_prev = ind["macd_histogram"].iloc[last - 1]

    if macd_val > macd_sig:
        bullish_score += 1
        reasons.append("MACD above signal line")
    else:
        bearish_score += 1
        reasons.append("MACD below signal line")

    if macd_hist > 0 and macd_hist_prev < 0:
        bullish_score += 2
        reasons.append("MACD histogram bullish crossover")
    elif macd_hist < 0 and macd_hist_prev > 0:
        bearish_score += 2
        reasons.append("MACD histogram bearish crossover")

    ema_s = ind["ema_short"].iloc[last]
    ema_l = ind["ema_long"].iloc[last]
    ema_s_prev = ind["ema_short"].iloc[last - 1]
    ema_l_prev = ind["ema_long"].iloc[last - 1]

    if ema_s > ema_l:
        bullish_score += 1
        reasons.append(f"EMA{config.EMA_SHORT} above EMA{config.EMA_LONG}")
    else:
        bearish_score += 1
        reasons.append(f"EMA{config.EMA_SHORT} below EMA{config.EMA_LONG}")

    if ema_s_prev < ema_l_prev and ema_s > ema_l:
        bullish_score += 2
        reasons.append("Golden cross (EMA)")
    elif ema_s_prev > ema_l_prev and ema_s < ema_l:
        bearish_score += 2
        reasons.append("Death cross (EMA)")

    sma_val = ind["sma"].iloc[last]
    if not pd.isna(sma_val):
        if price > sma_val:
            bullish_score += 1
            reasons.append(f"Price above SMA{config.SMA_PERIOD}")
        else:
            bearish_score += 1
            reasons.append(f"Price below SMA{config.SMA_PERIOD}")

    bb_upper = ind["bollinger_upper"].iloc[last]
    bb_lower = ind["bollinger_lower"].iloc[last]
    bb_middle = ind["bollinger_middle"].iloc[last]

    if not pd.isna(bb_lower) and price <= bb_lower:
        bullish_score += 2
        reasons.append("Price at lower Bollinger Band (oversold)")
    elif not pd.isna(bb_upper) and price >= bb_upper:
        bearish_score += 2
        reasons.append("Price at upper Bollinger Band (overbought)")

    stoch_k = ind["stochastic_k"].iloc[last]
    stoch_d = ind["stochastic_d"].iloc[last]

    if not pd.isna(stoch_k) and not pd.isna(stoch_d):
        if stoch_k < 20 and stoch_d < 20:
            bullish_score += 2
            reasons.append(f"Stochastic oversold (K={stoch_k:.1f}, D={stoch_d:.1f})")
        elif stoch_k > 80 and stoch_d > 80:
            bearish_score += 2
            reasons.append(f"Stochastic overbought (K={stoch_k:.1f}, D={stoch_d:.1f})")

        if stoch_k > stoch_d and ind["stochastic_k"].iloc[last - 1] < ind["stochastic_d"].iloc[last - 1]:
            bullish_score += 1
            reasons.append("Stochastic bullish crossover")
        elif stoch_k < stoch_d and ind["stochastic_k"].iloc[last - 1] > ind["stochastic_d"].iloc[last - 1]:
            bearish_score += 1
            reasons.append("Stochastic bearish crossover")

    for level in ind["support"]:
        if abs(price - level) < price * 0.002:
            bullish_score += 1
            reasons.append(f"Price near support level ${level:.2f}")
            break

    for level in ind["resistance"]:
        if abs(price - level) < price * 0.002:
            bearish_score += 1
            reasons.append(f"Price near resistance level ${level:.2f}")
            break

    atr_val = ind["atr"].iloc[last]
    if pd.isna(atr_val):
        atr_val = price * 0.01

    total = bullish_score + bearish_score
    if total == 0:
        direction = "NEUTRAL"
        strength = 1
    elif bullish_score > bearish_score:
        direction = "BUY"
        strength = min(5, max(1, bullish_score - bearish_score))
    elif bearish_score > bullish_score:
        direction = "SELL"
        strength = min(5, max(1, bearish_score - bullish_score))
    else:
        direction = "NEUTRAL"
        strength = 1

    if direction == "BUY":
        stop_loss = price - (atr_val * 1.5)
        take_profit = price + (atr_val * 2.5)
    elif direction == "SELL":
        stop_loss = price + (atr_val * 1.5)
        take_profit = price - (atr_val * 2.5)
    else:
        stop_loss = price - (atr_val * 1.5)
        take_profit = price + (atr_val * 1.5)

    indicator_values = {
        "rsi": round(rsi_val, 2) if not pd.isna(rsi_val) else None,
        "macd": round(macd_val, 4) if not pd.isna(macd_val) else None,
        "macd_signal": round(macd_sig, 4) if not pd.isna(macd_sig) else None,
        "macd_histogram": round(macd_hist, 4) if not pd.isna(macd_hist) else None,
        "ema_short": round(ema_s, 2),
        "ema_long": round(ema_l, 2),
        "sma": round(sma_val, 2) if not pd.isna(sma_val) else None,
        "bollinger_upper": round(bb_upper, 2) if not pd.isna(bb_upper) else None,
        "bollinger_middle": round(bb_middle, 2) if not pd.isna(bb_middle) else None,
        "bollinger_lower": round(bb_lower, 2) if not pd.isna(bb_lower) else None,
        "stochastic_k": round(stoch_k, 2) if not pd.isna(stoch_k) else None,
        "stochastic_d": round(stoch_d, 2) if not pd.isna(stoch_d) else None,
        "atr": round(atr_val, 2) if not pd.isna(atr_val) else None,
        "support_levels": ind["support"],
        "resistance_levels": ind["resistance"],
    }

    return Signal(
        direction=direction,
        strength=strength,
        price=round(price, 2),
        stop_loss=stop_loss,
        take_profit=take_profit,
        reasons=reasons,
        indicator_values=indicator_values,
    )
