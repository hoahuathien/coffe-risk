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
    risk_level,
    use_lp=False
):
    """
    Optimize fraction x to sell now (0 ≤ x ≤ 1).
    Can use SOFT RISK PENALTY approach (grid-search) OR LP CVaR constraint approach.
    """

    # 1. Parameters
    r_period = interest_rate_annual * (days / 365.0)
    total_storage_cost = storage_cost_per_day * days

    if risk_level == "low":
        confidence = 0.99
        lambda_risk = 0.8  
    elif risk_level == "medium":
        confidence = 0.95
        lambda_risk = 0.25  
    else:  # high
        confidence = 0.90
        lambda_risk = 0.05 

    if future_prices.ndim > 1:
        P_T = future_prices[:, -1]
    else:
        P_T = future_prices

    N = len(P_T)

    # 2. Market VaR
    market_wealth = P_T - total_storage_cost
    market_var = np.percentile(market_wealth, (1 - confidence) * 100)
    expected_market_wealth = np.mean(market_wealth)

    # 3. Safe baseline
    safe_wealth_T = current_price * (1 + r_period)
    max_loss_allowed = loss_tolerance_pct * current_price

    # 4. Vectorized Evaluation for UI (Grid Search substitute)
    x_grid = np.linspace(0, 1, 101)
    
    # Evaluating over grid using vectorization
    x_grid_2d = x_grid[:, None]
    wealth_T_grid = x_grid_2d * current_price * (1 + r_period) + (1 - x_grid_2d) * (P_T - total_storage_cost)
    incremental_profit_grid = wealth_T_grid - safe_wealth_T
    
    expected_incremental_wealth_grid = np.mean(incremental_profit_grid, axis=1)
    expected_wealth_grid = np.mean(wealth_T_grid, axis=1)
    
    percentile_threshold = (1 - confidence) * 100
    threshold_values = np.percentile(wealth_T_grid, percentile_threshold, axis=1)
    
    cvar_grid = np.zeros_like(x_grid)
    for i in range(len(x_grid)):
        cvar_grid[i] = np.mean(wealth_T_grid[i, wealth_T_grid[i] <= threshold_values[i]])
        
    exceeds_tolerance_grid = cvar_grid < (current_price - max_loss_allowed)
    cvar_penalty_grid = np.maximum(0, safe_wealth_T - cvar_grid)
    score_grid = expected_wealth_grid - (lambda_risk * cvar_penalty_grid)
    
    ranking_score_grid = np.where(exceeds_tolerance_grid, score_grid - 1e6, score_grid)
    
    debug = []
    for i, x in enumerate(x_grid):
        cash_component = x * current_price * (1 + r_period)
        inventory_component = (1 - x) * np.mean(P_T)
        storage_cost_component = (1 - x) * total_storage_cost
        
        debug.append({
            "x": x,
            "expected_wealth": float(expected_wealth_grid[i]),
            "expected_incremental_wealth": float(expected_incremental_wealth_grid[i]),
            "cvar": float(cvar_grid[i]),
            "cvar_penalty": float(cvar_penalty_grid[i]),
            "score": float(score_grid[i]),
            "exceeds_tolerance": bool(exceeds_tolerance_grid[i]),
            "feasible": not bool(exceeds_tolerance_grid[i]), 
            "cash_component": float(cash_component),
            "inventory_component": float(inventory_component),
            "storage_cost": float(storage_cost_component)
        })

    # Pick best from grid
    best_idx = np.argmax(ranking_score_grid)
    best_score = ranking_score_grid[best_idx]
    best_real_score = score_grid[best_idx]
    best_x = float(x_grid[best_idx])
    best_expected_wealth = float(expected_wealth_grid[best_idx])
    best_cvar = float(cvar_grid[best_idx])
    best_cvar_penalty = float(cvar_penalty_grid[best_idx])
    best_expected_incremental_wealth = float(expected_incremental_wealth_grid[best_idx])

    # 4b. Sub in Linear Programming (LP)
    if use_lp:
        try:
            import cvxpy as cp
            x_var = cp.Variable(bounds=[0, 1])
            eta = cp.Variable()
            u = cp.Variable(N, nonneg=True)
            
            wealth_i = x_var * current_price * (1 + r_period) + (1 - x_var) * (P_T - total_storage_cost)
            loss_i = current_price - wealth_i
            
            cvar_loss_expr = eta + (1 / ((1 - confidence) * N)) * cp.sum(u)
            
            objective = cp.Maximize((1 / N) * cp.sum(wealth_i))
            constraints = [
                u >= loss_i - eta,
                cvar_loss_expr <= max_loss_allowed
            ]
            
            problem = cp.Problem(objective, constraints)
            problem.solve()
            
            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                best_x = float(x_var.value)
                # Cap float errors
                best_x = max(0.0, min(1.0, best_x))
                
                wealth_T = best_x * current_price * (1 + r_period) + (1 - best_x) * (P_T - total_storage_cost)
                best_expected_wealth = np.mean(wealth_T)
                best_expected_incremental_wealth = best_expected_wealth - safe_wealth_T
                
                threshold_value = np.percentile(wealth_T, percentile_threshold)
                best_cvar = np.mean(wealth_T[wealth_T <= threshold_value])
                best_cvar_penalty = max(0, safe_wealth_T - best_cvar)
                best_real_score = best_expected_wealth - (lambda_risk * best_cvar_penalty)
                best_score = best_real_score
            else:
                print(f"LP Solve Failed with status {problem.status}. Valid constraint space may be empty. Using Grid Search fallback.")
        except ImportError:
            print("cvxpy is not installed! Using Grid Search fallback.")

    # 5. Recommended Range (Using nearby grid points)
    score_threshold = best_score * 0.95
    recommended_strategies = [d for d in debug if d["score"] >= score_threshold and not d["exceeds_tolerance"]]
    
    if recommended_strategies:
        min_sell = min(d["x"] for d in recommended_strategies) * 100
        max_sell = max(d["x"] for d in recommended_strategies) * 100
        # Include LP best_x in the range bounds
        min_sell = min(min_sell, best_x * 100)
        max_sell = max(max_sell, best_x * 100)
    else:
        min_sell = max_sell = best_x * 100

    # 6. Final wealth and breakdown
    optimal_cash = best_x * current_price * (1 + r_period)
    optimal_inventory = (1 - best_x) * np.mean(P_T)
    optimal_storage_cost = (1 - best_x) * total_storage_cost

    best_expected_excess = best_expected_wealth - safe_wealth_T
    residual_var = best_cvar

    # 7. Decision Rationale
    mean_terminal_price = np.mean(P_T)
    expected_price_change = mean_terminal_price - current_price
    expected_price_change_pct = (expected_price_change / current_price) * 100
    
    risk_free_return = current_price * r_period
    risk_free_return_pct = r_period * 100
    
    net_benefit_per_unit = expected_price_change - total_storage_cost
    net_benefit_pct = (net_benefit_per_unit / current_price) * 100
    
    all_strategies = sorted(debug, key=lambda d: d["x"])
    top_strategies_summary = [{
        "sell_pct": round(d["x"] * 100, 1),
        "expected_wealth": d["expected_wealth"],
        "cvar": d["cvar"],
        "cvar_penalty": d["cvar_penalty"],
        "feasible": d["feasible"],
        "score": d["score"],
        "exceeds_tolerance": d["exceeds_tolerance"]
    } for d in all_strategies]

    return {
        "recommended_sell_percentage": round(best_x * 100, 1),
        "recommended_range": {
            "min_sell": round(min_sell, 1),
            "max_sell": round(max_sell, 1),
            "optimal_sell": round(best_x * 100, 1)
        },
        "hold_percentage": round((1 - best_x) * 100, 1),
        "expected_total_wealth": round(best_expected_wealth, 4),
        "expected_excess_vs_sell_all": round(best_expected_excess, 4),
        "optimal_score": round(best_real_score, 4),
        "market_var": round(market_var, 4),
        "residual_var": round(residual_var, 4),
        "cvar": round(best_cvar, 4),
        "lambda_risk": lambda_risk,
        "confidence": int(confidence * 100),
        "max_allowed_loss": round(max_loss_allowed, 4),
        "wealth_breakdown": {
            "cash_from_sale": round(optimal_cash, 4),
            "inventory_value": round(optimal_inventory, 4),
            "storage_cost": round(optimal_storage_cost, 4)
        },
        "market_metrics": {
            "expected_wealth_hold_100": round(expected_market_wealth, 4),
            "market_var": round(market_var, 4)
        },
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
                "score": round(best_real_score, 4),
                "baseline": round(safe_wealth_T, 4)
            }
        },
        "debug_grid": debug
    }