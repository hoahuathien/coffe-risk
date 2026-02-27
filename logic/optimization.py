import numpy as np

def calculate_var(final_profits, confidence_level=0.95):
    """
    Calculates Value at Risk (VaR) for a given confidence level.
    """
    # Sort profits
    sorted_profits = np.sort(final_profits)
    
    # Index for the cutoff
    # If confidence is 95%, we look at the bottom 5% tail
    alpha = 1.0 - confidence_level
    index = int(alpha * len(sorted_profits))
    
    # The value at this index is the VaR (maximum loss threshold at this confidence)
    # Actually VaR is usually expressed as a positive loss number, but here we return the periodic profit/loss value
    return sorted_profits[index]


def optimize_portfolio(
    current_price,
    future_prices,
    storage_cost_per_day,
    days,
    interest_rate_annual,
    loss_tolerance_pct,
    risk_level
):
    """
    Optimize fraction x to sell now (0 ≤ x ≤ 1) using SOFT RISK PENALTY approach.
    
    NEW DESIGN (Mean-Risk Trade-off):
    - Score(x) = Expected_Wealth(x) - λ × Risk_Penalty(x)
    - No hard VaR constraints (encourages partial sell decisions)
    - Returns recommended RANGE, not single point
    
    Returns three distinct risk metrics:
    1. Market VaR: Unconditional risk of holding 100%
    2. Strategy VaR: Risk for each decision x (optimization curve)
    3. Residual VaR: Risk after optimization (at optimal x)
    """

    # -----------------------------
    # 1. Parameters
    # -----------------------------
    r_period = interest_rate_annual * (days / 365.0)
    total_storage_cost = storage_cost_per_day * days

    # Risk aversion parameter λ (lambda)
    # Applied dynamically to weigh Expected Incremental Wealth against the CVaR Penalty
    if risk_level == "low":
        confidence = 0.99
        lambda_risk = 1.0  # Highly risk-averse
    elif risk_level == "medium":
        confidence = 0.95
        lambda_risk = 0.3  # Balanced tradeoff
    else:  # high
        confidence = 0.90
        lambda_risk = 0.05 # Aggressive (mostly cares about expectation)

    # Terminal prices
    if future_prices.ndim > 1:
        P_T = future_prices[:, -1]
    else:
        P_T = future_prices

    # -----------------------------
    # 2. Market VaR (Unconditional Risk)
    # -----------------------------
    market_wealth = P_T - total_storage_cost
    market_var = np.percentile(market_wealth, (1 - confidence) * 100)
    expected_market_wealth = np.mean(market_wealth)

    # -----------------------------
    # 3. Safe baseline (Sell 100%)
    # -----------------------------
    safe_wealth_T = current_price * (1 + r_period)
    max_loss_allowed = loss_tolerance_pct * current_price

    x_grid = np.linspace(0, 1, 101)

    best_score = -1e9
    best_x = None
    best_expected_wealth = None
    best_strategy_var = None
    best_cvar = None

    debug = []

    # -----------------------------
    # 4. SOFT PENALTY OPTIMIZATION LOOP
    # -----------------------------
    # -----------------------------
    # 4. SOFT PENALTY OPTIMIZATION LOOP
    # -----------------------------
    for x in x_grid:
        # Calculate terminal wealth for this strategy
        wealth_T = (
            x * current_price * (1 + r_period)
            + (1 - x) * (P_T - total_storage_cost)
        )

        # ---------------------------------------------------------
        # NEW OBJECTIVE: INCREMENTAL WEALTH vs SELL 100% BASELINE
        # ---------------------------------------------------------
        # Baseline: Sell 100% now (Safe Wealth)
        # Incremental Profit = Strategy Wealth - Safe Wealth
        incremental_profit = wealth_T - safe_wealth_T
        
        # Expected Incremental Wealth (The "Return" component)
        expected_incremental_wealth = np.mean(incremental_profit)

        # Original Expected Wealth
        expected_wealth = np.mean(wealth_T)
        
        # CVaR (Conditional VaR / Expected Shortfall)
        percentile_threshold = (1 - confidence) * 100
        threshold_value = np.percentile(wealth_T, percentile_threshold)
        cvar = np.mean(wealth_T[wealth_T <= threshold_value])

        # Check if within user's absolute risk tolerance (hard rule)
        # cvar gives the expected wealth in the worst-case tail.
        # current_price - max_loss_allowed gives the minimum wealth we are willing to accept
        exceeds_tolerance = cvar < (current_price - max_loss_allowed)

        # ---------------------------------------------------------
        # NEW OBJECTIVE: MAXIMIZE EXPECTED VALUE (Mean-CVaR)
        # ---------------------------------------------------------
        # Score = Expected Wealth - (Lambda * CVaR Penalty)
        # CVaR Penalty = How much CVaR falls below the safe baseline.
        
        cvar_penalty = max(0, safe_wealth_T - cvar)
        
        score = expected_wealth - (lambda_risk * cvar_penalty)
        
        # We heavily penalize the score if the strategy exceeds the user's hard loss tolerance rule
        if exceeds_tolerance:
            score -= 1e6  # Massive penalty to reject this x but still graph it accurately
            
        # Wealth breakdown components
        cash_component = x * current_price * (1 + r_period)
        inventory_component = (1 - x) * np.mean(P_T)
        storage_cost_component = (1 - x) * total_storage_cost

        debug.append({
            "x": x,
            "expected_wealth": float(expected_wealth),
            "expected_incremental_wealth": float(expected_incremental_wealth),
            "cvar": float(cvar),
            "cvar_penalty": float(cvar_penalty),
            "score": float(score),
            "exceeds_tolerance": exceeds_tolerance,
            "feasible": not exceeds_tolerance, 
            # Wealth breakdown
            "cash_component": float(cash_component),
            "inventory_component": float(inventory_component),
            "storage_cost": float(storage_cost_component)
        })

        # Track best valid score
        if score > best_score:
            best_score = score
            best_x = x
            best_expected_wealth = expected_wealth
            best_cvar = cvar
            best_cvar_penalty = cvar_penalty
            best_expected_incremental_wealth = expected_incremental_wealth

    # -----------------------------
    # 5. Recommended Range (not single point!)
    # -----------------------------
    # Find all strategies within 95% of optimal score
    score_threshold = best_score * 0.95
    recommended_strategies = [d for d in debug if d["score"] >= score_threshold]
    
    if recommended_strategies:
        min_sell = min(d["x"] for d in recommended_strategies) * 100
        max_sell = max(d["x"] for d in recommended_strategies) * 100
    else:
        min_sell = max_sell = best_x * 100

    # -----------------------------
    # 6. Final wealth and breakdown
    # -----------------------------
    optimal_cash = best_x * current_price * (1 + r_period)
    optimal_inventory = (1 - best_x) * np.mean(P_T)
    optimal_storage_cost = (1 - best_x) * total_storage_cost

    # Calculate excess vs safe baseline
    best_expected_excess = best_expected_wealth - safe_wealth_T

    # Residual risk = Strategy CVaR evaluated at x_optimal
    residual_var = best_cvar

    # -----------------------------
    # 7. Decision Rationale
    # -----------------------------
    mean_terminal_price = np.mean(P_T)
    expected_price_change = mean_terminal_price - current_price
    expected_price_change_pct = (expected_price_change / current_price) * 100
    
    risk_free_return = current_price * r_period
    risk_free_return_pct = r_period * 100
    
    net_benefit_per_unit = expected_price_change - total_storage_cost
    net_benefit_pct = (net_benefit_per_unit / current_price) * 100
    
    # Top 3 strategies by score for comparison
    top_strategies = sorted(debug, key=lambda d: d["score"], reverse=True)[:5]
    top_strategies_summary = [{
        "sell_pct": round(d["x"] * 100, 1),
        "expected_wealth": d["expected_wealth"],
        "cvar": d["cvar"],
        "cvar_penalty": d["cvar_penalty"],
        "feasible": d["feasible"],
        "score": d["score"],
        "exceeds_tolerance": d["exceeds_tolerance"]
    } for d in top_strategies]

    return {
        # RECOMMENDED RANGE (not single point!)
        "recommended_sell_percentage": round(best_x * 100, 1),
        "recommended_range": {
            "min_sell": round(min_sell, 1),
            "max_sell": round(max_sell, 1),
            "optimal_sell": round(best_x * 100, 1)
        },
        "hold_percentage": round((1 - best_x) * 100, 1),
        "expected_total_wealth": round(best_expected_wealth, 4),
        "expected_excess_vs_sell_all": round(best_expected_excess, 4),
        "optimal_score": round(best_score, 4),
        
        # THREE DISTINCT RISK METRICS
        "market_var": round(market_var, 4),
        "residual_var": round(residual_var, 4),
        "cvar": round(best_cvar, 4),
        
        # Risk aversion parameter
        "lambda_risk": lambda_risk,
        "confidence": int(confidence * 100),
        "max_allowed_loss": round(max_loss_allowed, 4),
        
        # Wealth breakdown at optimal x
        "wealth_breakdown": {
            "cash_from_sale": round(optimal_cash, 4),
            "inventory_value": round(optimal_inventory, 4),
            "storage_cost": round(optimal_storage_cost, 4)
        },
        
        # Market risk metrics
        "market_metrics": {
            "expected_wealth_hold_100": round(expected_market_wealth, 4),
            "market_var": round(market_var, 4)
        },
        
        # Decision rationale
        "decision_rationale": {
            "current_price": round(current_price, 4),
            "mean_terminal_price": round(mean_terminal_price, 4),
            "expected_price_change": round(expected_price_change, 4),
            "expected_price_change_pct": round(expected_price_change_pct, 2),
            "total_storage_cost": round(total_storage_cost, 4),
            "risk_free_return": round(risk_free_return, 4),
            "risk_free_return_pct": round(risk_free_return_pct, 2),
            "net_benefit_holding": round(net_benefit_per_unit, 4),
            "net_benefit_holding_pct": round(net_benefit_pct, 2),
            "days": days,
            "top_strategies": top_strategies_summary,
            "optimal_strategy": {
                "expected_terminal_price": round(np.mean(P_T), 4),
                "expected_wealth": round(best_expected_wealth, 4),
                "expected_incremental_wealth": round(best_expected_incremental_wealth, 4),
                "cvar": round(best_cvar, 4),
                "cvar_penalty": round(best_cvar_penalty, 4),
                "score": round(best_score, 4),
                "baseline": round(safe_wealth_T, 4)
            }
        },
        
        "debug_grid": debug
    }