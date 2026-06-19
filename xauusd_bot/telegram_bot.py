import requests
import config
from signal_engine import Signal


def send_signal(signal: Signal) -> bool:
    if not config.TELEGRAM_BOT_TOKEN or not config.TELEGRAM_CHAT_ID:
        print("Telegram not configured, skipping notification")
        return False

    emoji = {"BUY": "⬆️", "SELL": "⬇️", "NEUTRAL": "➡️"}
    strength_bar = "⭐" * signal.strength + "☆" * (5 - signal.strength)

    reasons_text = "\n".join(f"  • {r}" for r in signal.reasons)

    message = f"""
⭐ *XAU/USD SIGNAL* ⭐

{emoji.get(signal.direction, '')} *Direction:* {signal.direction}
\U0001f4aa *Strength:* {strength_bar} ({signal.strength}/5)
\U0001f4b0 *Price:* ${signal.price:.2f}
\U0001f6d1 *Stop Loss:* ${signal.stop_loss:.2f}
\U0001f3af *Take Profit:* ${signal.take_profit:.2f}

\U0001f4ca *Indicators:*
  RSI: {signal.indicator_values.get('rsi', 'N/A')}
  MACD: {signal.indicator_values.get('macd', 'N/A')}
  Stoch K/D: {signal.indicator_values.get('stochastic_k', 'N/A')}/{signal.indicator_values.get('stochastic_d', 'N/A')}

\U0001f4dd *Reasons:*
{reasons_text}

⏰ {signal.timestamp}
"""

    url = f"https://api.telegram.org/bot{config.TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": config.TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
    }

    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        print("Telegram signal sent successfully")
        return True
    except Exception as e:
        print(f"Failed to send Telegram message: {e}")
        return False
