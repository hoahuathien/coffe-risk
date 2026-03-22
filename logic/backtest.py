import numpy as np
import pandas as pd
import random
from datetime import timedelta
from logic.data import get_historical_prices
from logic.simulation import calculate_stats, monte_carlo_sim
from logic.optimization import optimize_portfolio
import time

def run_backtest(
    num_cases=100,
    storage_cost=0.001,
    storage_duration=30,
    interest_rate=0.05,
    loss_tolerance_pct=0.10,
    risk_tolerance="medium",
    use_lp=False,
    history_years=4
):
    """
    Runs a backtest of the recommendation model.
    Picks `num_cases` historical dates where we have enough past data and enough future data.
    """
    # Grab a lot of data, say 10 years, to have enough room
    df = get_historical_prices(years=10)
    
    if df.empty:
        raise ValueError("No historical price data available.")

    # Sort descending index is already the case from data.py, wait, data.py returned ascending or descending?
    # get_historical_prices: 'ORDER BY date ASC'. df.set_index('date') makes it chronological.
    df = df.sort_index()

    dates = df.index.tolist()
    closes = df['close'].values
    
    # Needs history_years of data before the anchor date. Approx 252 * history_years trading days.
    min_required_history_days = int(252 * history_years * 0.9)
    # Needs at least storage_duration calendar days of future data. Let's use trading days approx.
    # storage_duration calendar days is roughly `storage_duration * (252/365)` trading days.
    # Or we can just find the exact date using df index.

    valid_anchors = []
    
    # We will compute the time shift in calendar days. It's safer to use dates.
    for i in range(len(dates)):
        anchor_date = dates[i].to_pydatetime()
        
        start_date = anchor_date - timedelta(days=365 * history_years)
        end_date = anchor_date + timedelta(days=storage_duration)
        
        # Check if we have data around start_date and end_date
        past_slice = df.loc[start_date:anchor_date]
        future_slice = df.loc[anchor_date:end_date]
        
        # We need at least 500 points in past for 4 years, and at least 1 point at or after end_date?
        # Actually the exact future price we want is closest to anchor_date + storage_duration
        if len(past_slice) > min_required_history_days and len(future_slice) >= 1:
            # We want an actual future price
            future_date_series = df.loc[end_date:]
            if not future_date_series.empty:
                # Valid because we can read the price at T + storage_duration
                valid_anchors.append((i, anchor_date, start_date, end_date))

    if not valid_anchors:
        raise ValueError("Not enough historical data to construct backtest cases.")
    
    # Sample linearly or randomly? For a complete backtest, uniform spaces are nice.
    if len(valid_anchors) > num_cases:
        step = len(valid_anchors) / float(num_cases)
        selected_anchors = [valid_anchors[int(i * step)] for i in range(num_cases)]
    else:
        selected_anchors = valid_anchors

    results = []
    
    # Speed up parameters
    n_scenarios = 1000 # Use 1000 for backtests to be fast

    wins_vs_hold = 0
    wins_vs_sell = 0
    total_algo_wealth = 0
    total_hold_wealth = 0
    total_sell_wealth = 0

    # For interest
    r_period = (interest_rate) * (storage_duration / 365.0)

    for idx, anchor_date, start_date, end_date in selected_anchors:
        # 1. Historical Data (anchor slice)
        # Slices up to anchor_date (inclusive)
        history_df = df.loc[start_date:anchor_date].copy()
        
        if history_df.empty: continue
        
        current_price = history_df['close'].iloc[-1]
        
        # 2. Compute stats
        mu, sigma = calculate_stats(history_df)
        if mu is None or pd.isna(mu):
            continue

        # 3. Simulate
        sim_prices = monte_carlo_sim(
            current_price,
            mu,
            sigma,
            storage_duration,
            n_scenarios
        )

        # 4. Optimize
        opt_res = optimize_portfolio(
            current_price=current_price,
            future_prices=sim_prices,
            storage_cost_per_day=storage_cost,
            days=storage_duration,
            interest_rate_annual=interest_rate,
            loss_tolerance_pct=loss_tolerance_pct,
            risk_level=risk_tolerance,
            use_lp=use_lp
        )

        recommendation = opt_res["recommended_sell_percentage"] / 100.0

        # 5. Get actual reality at T + storage_duration
        # The price AT or exactly AFTER 'end_date'
        actual_future_slice = df.loc[end_date:]
        if actual_future_slice.empty:
            continue
        
        actual_final_price = actual_future_slice['close'].iloc[0]
        actual_final_date = actual_future_slice.index[0].strftime('%Y-%m-%d')

        # 6. Calculate actual wealth
        # Algo Wealth
        revenue_now = recommendation * current_price
        revenue_later = (1 - recommendation) * actual_final_price
        cost_later = (1 - recommendation) * (storage_cost * storage_duration)
        
        algo_wealth = revenue_now * (1 + r_period) + (revenue_later - cost_later)

        # Hold 100% Wealth
        hold_wealth = actual_final_price - (storage_cost * storage_duration)

        # Sell 100% Wealth
        sell_wealth = current_price * (1 + r_period)
        
        if algo_wealth >= hold_wealth: wins_vs_hold += 1
        if algo_wealth >= sell_wealth: wins_vs_sell += 1
        
        total_algo_wealth += algo_wealth
        total_hold_wealth += hold_wealth
        total_sell_wealth += sell_wealth

        results.append({
            "anchor_date": anchor_date.strftime('%Y-%m-%d'),
            "actual_final_date": actual_final_date,
            "current_price": float(current_price),
            "actual_final_price": float(actual_final_price),
            "recommended_sell_pct": float(recommendation * 100),
            "algo_wealth": float(algo_wealth),
            "hold_wealth": float(hold_wealth),
            "sell_wealth": float(sell_wealth),
            "algo_profit_pct": float((algo_wealth - current_price) / current_price * 100),
            "hold_profit_pct": float((hold_wealth - current_price) / current_price * 100),
            "sell_profit_pct": float((sell_wealth - current_price) / current_price * 100)
        })

    num_valid = len(results)
    if num_valid == 0:
        raise ValueError("Could not successfully compute backtest for any case.")

    summary = {
        "cases_run": num_valid,
        "win_rate_vs_hold_pct": round((wins_vs_hold / num_valid) * 100, 2),
        "win_rate_vs_sell_pct": round((wins_vs_sell / num_valid) * 100, 2),
        "avg_algo_profit_pct": round(np.mean([r["algo_profit_pct"] for r in results]), 2),
        "avg_hold_profit_pct": round(np.mean([r["hold_profit_pct"] for r in results]), 2),
        "avg_sell_profit_pct": round(np.mean([r["sell_profit_pct"] for r in results]), 2)
    }

    return {
        "summary": summary,
        "cases": results
    }
