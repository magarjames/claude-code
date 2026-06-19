import sys
import threading
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler

import config
import data_fetcher
import signal_engine
import telegram_bot
from web_dashboard import create_app


def run_signal_check():
    print(f"\n[{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')}] Running signal analysis...")
    try:
        df = data_fetcher.fetch_intraday(interval="15min")
        sig = signal_engine.generate_signal(df)

        print(f"  Direction: {sig.direction} | Strength: {sig.strength}/5 | Price: ${sig.price:.2f}")
        print(f"  Stop Loss: ${sig.stop_loss:.2f} | Take Profit: ${sig.take_profit:.2f}")
        print(f"  Reasons:")
        for r in sig.reasons:
            print(f"    - {r}")

        if sig.direction != "NEUTRAL" and sig.strength >= 3:
            telegram_bot.send_signal(sig)
        else:
            print("  Signal too weak or neutral - skipping Telegram notification")

    except Exception as e:
        print(f"  Error during signal check: {e}")


def main():
    print("=" * 60)
    print("  XAU/USD Trading Signal Bot")
    print("=" * 60)

    if not config.ALPHA_VANTAGE_API_KEY:
        print("\nWARNING: ALPHA_VANTAGE_API_KEY not set in .env file")
        print("Get a free key at: https://www.alphavantage.co/support/#api-key")
        print("Then add it to your .env file")
        sys.exit(1)

    print(f"\nConfig:")
    print(f"  Signal check interval: {config.SIGNAL_INTERVAL_MINUTES} minutes")
    print(f"  Telegram: {'Configured' if config.TELEGRAM_BOT_TOKEN else 'Not configured'}")
    print(f"  Web dashboard: http://localhost:{config.FLASK_PORT}")

    run_signal_check()

    scheduler = BackgroundScheduler()
    scheduler.add_job(run_signal_check, "interval", minutes=config.SIGNAL_INTERVAL_MINUTES)
    scheduler.start()

    print(f"\nStarting web dashboard on port {config.FLASK_PORT}...")
    app = create_app()
    app.run(host="0.0.0.0", port=config.FLASK_PORT, debug=False)


if __name__ == "__main__":
    main()
