from flask import Flask, render_template, jsonify
import data_fetcher
import signal_engine
import config

app = Flask(__name__)

last_signal = None


@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/signal")
def api_signal():
    global last_signal
    try:
        df = data_fetcher.fetch_intraday(interval="15min")
        sig = signal_engine.generate_signal(df)
        last_signal = sig.to_dict()
        return jsonify(last_signal)
    except Exception as e:
        if last_signal:
            last_signal["error_note"] = f"Using cached signal. Refresh failed: {e}"
            return jsonify(last_signal)
        return jsonify({"error": f"Failed to fetch data: {e}"}), 500


@app.route("/api/price")
def api_price():
    try:
        price = data_fetcher.get_current_price()
        return jsonify(price)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/indicators")
def api_indicators():
    try:
        df = data_fetcher.fetch_intraday(interval="15min")
        from indicators import compute_all
        ind = compute_all(df)
        last = len(df) - 1
        result = {}
        for key, val in ind.items():
            if isinstance(val, list):
                result[key] = val
            else:
                v = val.iloc[last]
                result[key] = round(float(v), 4) if not __import__("pandas").isna(v) else None
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def create_app():
    return app
