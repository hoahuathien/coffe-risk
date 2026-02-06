from flask import Flask, render_template, request, jsonify
import json
import numpy as np
import pandas as pd
from logic.data import get_historical_prices
from logic.simulation import calculate_stats, monte_carlo_sim
from logic.optimization import optimize_portfolio
import requests
from datetime import datetime
import sqlite3

from flask.json.provider import DefaultJSONProvider

app = Flask(__name__)

# Custom JSON Provider for Flask 3.x
class NumpyProvider(DefaultJSONProvider):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

app.json = NumpyProvider(app)

@app.route('/')
def index():
    # Fetch initial data for the chart
    try:
        df = get_historical_prices(years=4)
        print(f"Loaded {len(df)} rows of data.")
        
        # Prepare chart data
        if not df.empty:
            dates = df.index.strftime('%Y-%m-%d').tolist()
            prices = df['close'].tolist()
            latest_price = prices[-1]
        else:
            dates = []
            prices = []
            latest_price = 100.0
        
        return render_template('index.html', 
                               dates=json.dumps(dates), 
                               prices=json.dumps(prices),
                               latest_price=latest_price)
    except Exception as e:
        print(f"Error loading initial data: {e}")
        return render_template('index.html', dates=[], prices=[], latest_price=100.0, error=str(e))

@app.route('/api/history')
def get_history():
    from logic.data import get_filtered_prices
    try:
        start = request.args.get('start')
        end = request.args.get('end')
        limit = request.args.get('limit', 10, type=int)
        
        # If filtering is applied, we might want to increase/remove limit unless specified
        # But per requirements: "by default we show nearest 10 records"
        # If user picks dates, they probably want all records in that range. 
        # So if start/end is provided, and limit isn't explicitly set by user (defaulted to 10 in args?), 
        # we might want to override.
        # However, let's trust the frontend params.
        
        data = get_filtered_prices(start_date=start, end_date=end, limit=limit)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/update')
def update_data():
    try:
        LB_TO_KG = 0.45359237
        with open('data.json', 'r') as f:
            raw_data = json.load(f)
            
            data = raw_data["chart"]["result"][0]

            timestamps = data["timestamp"]
            quote = data["indicators"]["quote"][0]
            adjclose = data["indicators"]["adjclose"][0]["adjclose"]

            conn = sqlite3.connect("coffee.db")
            cur = conn.cursor()

            for i, ts in enumerate(timestamps):
                if quote["close"][i] is None:
                    continue  # skip non-trading days

                date = datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")

                cur.execute("""
                    INSERT INTO raw_prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    "KC=F",
                    date,
                    ts,
                    quote["open"][i],
                    quote["high"][i],
                    quote["low"][i],
                    quote["close"][i],
                    adjclose[i],
                    quote["volume"][i],
                    "yahoo_finance",
                    "USX"
                ))

                cur.execute("""
                    SELECT date, close, volume
                    FROM raw_prices
                    WHERE close IS NOT NULL
                    ORDER BY date
                """)

                rows = cur.fetchall()

                for date, close_usx, volume in rows:
                    # Convert USX (cents/lb) → USD/kg
                    close_usd_per_kg = (close_usx / 100) / LB_TO_KG

                    cur.execute("""
                        INSERT OR REPLACE INTO daily_prices (date, close, volume)
                        VALUES (?, ?, ?)
                    """, (
                        date,
                        round(close_usd_per_kg, 6),
                        volume
                    ))
            conn.commit()
            conn.close()
        
        return jsonify({'status': 'success', 'message': 'Data updated successfully'}), 200  
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.json

        current_price = float(data["current_price"])
        storage_cost = float(data["storage_cost"])
        storage_duration = int(data["storage_duration"])
        interest_rate = float(data["interest_rate"]) / 100
        loss_tolerance_pct = float(data["loss_tolerance"]) / 100
        risk_tolerance = data["risk_tolerance"]

        # Load processed USD/kg data
        df = get_historical_prices(years=1)
        mu, sigma = calculate_stats(df)

        # Monte Carlo
        n_scenarios = 10000
        sim_prices = monte_carlo_sim(
            current_price,
            mu,
            sigma,
            storage_duration,
            n_scenarios
        )

        # Optimization
        result = optimize_portfolio(
            current_price=current_price,
            future_prices=sim_prices,
            storage_cost_per_day=storage_cost,
            days=storage_duration,
            interest_rate_annual=interest_rate,
            loss_tolerance_pct=loss_tolerance_pct,
            risk_level=risk_tolerance
        )

        # Chart data
        terminal_prices = sim_prices[:, -1]
        hist_counts, hist_bins = np.histogram(terminal_prices, bins=50)

        return jsonify({
            "success": True,
            "recommendation": {
                "recommended_sell_percentage": result["recommended_sell_percentage"],
                "hold_percentage": result["hold_percentage"],
                "expected_total_wealth": result["expected_total_wealth"],
                "expected_excess_vs_sell_all": result["expected_excess_vs_sell_all"],
                
                # Soft Penalty Metrics
                "recommended_range": result["recommended_range"],
                "optimal_score": result["optimal_score"],
                "lambda_risk": result["lambda_risk"],
                
                # THREE DISTINCT RISK METRICS (clearly labeled)
                "market_var": result["market_var"],              # Risk of holding 100%
                "residual_var": result["residual_var"],          # Risk after optimization
                
                "confidence": result["confidence"],
                "max_allowed_loss": result["max_allowed_loss"],
                
                # Wealth breakdown
                "wealth_breakdown": result["wealth_breakdown"],
                
                # Market metrics
                "market_metrics": result["market_metrics"],
                
                # Decision rationale
                "decision_rationale": result["decision_rationale"]
            },
            "simulation_stats": {
                "mu_daily": float(mu),
                "sigma_daily": float(sigma),
                "mean_terminal_price": float(np.mean(terminal_prices)),
                "median_terminal_price": float(np.median(terminal_prices)),
                "min_terminal_price": float(np.min(terminal_prices)),
                "max_terminal_price": float(np.max(terminal_prices))
            },
            "charts": {
                "histogram": {
                    "bins": hist_bins.tolist(),
                    "counts": hist_counts.tolist()
                },
                "optimization_curve": {
                    "x": [d["x"] * 100 for d in result["debug_grid"]],
                    "expected_wealth": [d["expected_wealth"] for d in result["debug_grid"]],
                    "strategy_var": [d["strategy_var"] for d in result["debug_grid"]],  # Changed from var
                    "feasible": [d["feasible"] for d in result["debug_grid"]],
                    # Wealth breakdown components for each x
                    "cash_component": [d["cash_component"] for d in result["debug_grid"]],
                    "inventory_component": [d["inventory_component"] for d in result["debug_grid"]],
                    "storage_cost": [d["storage_cost"] for d in result["debug_grid"]]
                }
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=3000)
