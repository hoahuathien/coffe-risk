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
        df = get_historical_prices(years=8)
        print(f"Loaded {len(df)} rows of data.")
        
        # Prepare chart data
        if not df.empty:
            dates = df.index.strftime('%Y-%m-%d').tolist()
            prices = df['close'].tolist()
            latest_price = prices[-1]
            min_date = dates[0]
            max_date = dates[-1]
        else:
            dates = []
            prices = []
            latest_price = 100.0
            min_date = ""
            max_date = ""
        
        return render_template('index.html', 
                               dates=json.dumps(dates), 
                               prices=json.dumps(prices),
                               latest_price=latest_price,
                               min_date=min_date,
                               max_date=max_date)
    except Exception as e:
        print(f"Error loading initial data: {e}")
        return render_template('index.html', dates=[], prices=[], latest_price=100.0, min_date="", max_date="", error=str(e))

@app.route('/api/history')
def get_history():
    from logic.data import get_filtered_prices
    try:
        start = request.args.get('start')
        end = request.args.get('end')
        
        # If dates are provided, we want the whole range, not just 10.
        if start or end:
            limit = request.args.get('limit', type=int) # defaults to None
        else:
            limit = request.args.get('limit', 10, type=int)
            
        data = get_filtered_prices(start_date=start, end_date=end, limit=limit)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/update')
def update_data():
    try:
        from bs4 import BeautifulSoup
        LB_TO_KG = 0.45359237
        
        with open('data.html', 'r', encoding='utf-8') as f:
            html_content = f.read()
            
        soup = BeautifulSoup(html_content, 'html.parser')
        table = soup.find('table', class_='yf-1m2i7s2')
        if not table:
            table = soup.find('table')
            
        if not table:
            raise ValueError("No data table found in data.html")
            
        rows = table.find('tbody').find_all('tr')
        
        conn = sqlite3.connect("coffee.db")
        cur = conn.cursor()
        
        # Clear raw_prices so we don't accumulate duplicates indefinitely, 
        # or we could just insert them. We'll use DELETE.
        cur.execute("DELETE FROM raw_prices")

        for row in rows:
            cols = row.find_all('td')
            if len(cols) < 5:
                continue
            
            date_text = cols[0].get_text(strip=True)
            open_text = cols[1].get_text(strip=True)
            high_text = cols[2].get_text(strip=True)
            low_text = cols[3].get_text(strip=True)
            close_text = cols[4].get_text(strip=True)
            adjclose_text = cols[5].get_text(strip=True) if len(cols) > 5 else close_text
            volume_text = cols[6].get_text(strip=True) if len(cols) > 6 else "0"
            
            try:
                dt = datetime.strptime(date_text, '%b %d, %Y')
                date_str = dt.strftime('%Y-%m-%d')
                ts = int(dt.timestamp())
                
                open_price = float(open_text.replace(',', '')) if open_text != '-' else None
                high_price = float(high_text.replace(',', '')) if high_text != '-' else None
                low_price = float(low_text.replace(',', '')) if low_text != '-' else None
                close_price = float(close_text.replace(',', '')) if close_text != '-' else None
                adjclose_price = float(adjclose_text.replace(',', '')) if adjclose_text != '-' else None

                volume_text = volume_text.replace(',', '')
                volume = int(volume_text) if volume_text != '-' else 0
                
                if close_price is None:
                    continue

                cur.execute("""
                    INSERT INTO raw_prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    "KC=F",
                    date_str,
                    ts,
                    open_price,
                    high_price,
                    low_price,
                    close_price,
                    adjclose_price,
                    volume,
                    "yahoo_finance",
                    "USX"
                ))
            except ValueError:
                continue

        cur.execute("""
            SELECT date, close, volume
            FROM raw_prices
            WHERE close IS NOT NULL
            ORDER BY date
        """)

        db_rows = cur.fetchall()

        for date_str, close_usx, volume in db_rows:
            # Convert USX (cents/lb) → USD/kg
            close_usd_per_kg = (close_usx / 100) / LB_TO_KG

            cur.execute("""
                INSERT OR REPLACE INTO daily_prices (date, close, volume)
                VALUES (?, ?, ?)
            """, (
                date_str,
                round(close_usd_per_kg, 6),
                volume
            ))
            
        conn.commit()
        conn.close()
        
        return jsonify({'status': 'success', 'message': 'Data updated successfully from HTML'}), 200  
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
        use_lp = data.get("use_lp", False)

        start_date = data.get("date_from")
        end_date = data.get("date_to")
        if not start_date: start_date = None
        if not end_date: end_date = None
        print(start_date, end_date)

        # Load processed USD/kg data
        df = get_historical_prices(years=4, start_date=start_date, end_date=end_date)
        
        if df.empty:
            raise ValueError("No historical price data available for the given date range.")

        latest_record_date = df.index[-1].strftime('%Y-%m-%d')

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
            risk_level=risk_tolerance,
            use_lp=use_lp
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
                    "cvar": [d["cvar"] for d in result["debug_grid"]],
                    "score": [d["score"] for d in result["debug_grid"]],
                    "feasible": [d["feasible"] for d in result["debug_grid"]],
                    # Wealth breakdown components for each x
                    "cash_component": [d["cash_component"] for d in result["debug_grid"]],
                    "inventory_component": [d["inventory_component"] for d in result["debug_grid"]],
                    "storage_cost": [d["storage_cost"] for d in result["debug_grid"]]
                }
            },
            "latest_record_date": latest_record_date
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/back-test')
def back_test():
    return render_template('back_test.html')

@app.route('/api/run-backtest', methods=['POST'])
def api_run_backtest():
    from logic.backtest import run_backtest
    try:
        data = request.json
        num_cases = int(data.get("num_cases", 100))
        storage_cost = float(data.get("storage_cost", 0.001))
        storage_duration = int(data.get("storage_duration", 30))
        interest_rate = float(data.get("interest_rate", 5)) / 100
        loss_tolerance_pct = float(data.get("loss_tolerance", 10)) / 100
        risk_tolerance = data.get("risk_tolerance", "medium")
        use_lp = data.get("use_lp", False)
        
        result = run_backtest(
            num_cases=num_cases,
            storage_cost=storage_cost,
            storage_duration=storage_duration,
            interest_rate=interest_rate,
            loss_tolerance_pct=loss_tolerance_pct,
            risk_tolerance=risk_tolerance,
            use_lp=use_lp
        )
        return jsonify({"success": True, "data": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=3000)
