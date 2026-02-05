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
    Optimize fraction x to sell now (0 ≤ x ≤ 1)
    using Expected Excess Wealth maximization
    subject to VaR downside constraint.
    """

    # -----------------------------
    # 1. Parameters
    # -----------------------------
    r_period = interest_rate_annual * (days / 365.0)
    total_storage_cost = storage_cost_per_day * days

    if risk_level == "low":
        confidence = 0.99
    elif risk_level == "medium":
        confidence = 0.95
    else:
        confidence = 0.90

    # Terminal prices
    if future_prices.ndim > 1:
        P_T = future_prices[:, -1]
    else:
        P_T = future_prices

    # -----------------------------
    # 2. Safe baseline (Sell 100%)
    # -----------------------------
    safe_wealth_T = current_price * (1 + r_period)

    max_loss_allowed = loss_tolerance_pct * current_price

    x_grid = np.linspace(0, 1, 101)

    best_x = None
    best_expected_excess = -1e9
    best_var = None
    valid_found = False

    debug = []

    # -----------------------------
    # 3. Optimization loop
    # -----------------------------
    for x in x_grid:

        wealth_T = (
            x * current_price * (1 + r_period)
            + (1 - x) * (P_T - total_storage_cost)
        )

        # Excess wealth vs safe strategy
        excess_wealth = wealth_T - safe_wealth_T

        expected_excess = np.mean(excess_wealth)

        var_value = np.percentile(
            excess_wealth,
            (1 - confidence) * 100
        )

        feasible = var_value >= -max_loss_allowed

        debug.append({
            "x": x,
            "expected_wealth": float(np.mean(wealth_T)),
            "expected_excess": float(expected_excess),
            "var_value": float(var_value),
            "feasible": feasible
        })

        if feasible:
            valid_found = True
            if expected_excess > best_expected_excess:
                best_expected_excess = expected_excess
                best_x = x
                best_var = var_value

    # -----------------------------
    # 4. Fallback (always safe)
    # -----------------------------
    if not valid_found:
        best_x = 1.0
        best_expected_excess = 0.0
        best_var = 0.0

    # -----------------------------
    # 5. Final wealth
    # -----------------------------
    best_wealth = (
        best_x * current_price * (1 + r_period)
        + (1 - best_x) * (np.mean(P_T) - total_storage_cost)
    )

    return {
        "recommended_sell_percentage": round(best_x * 100, 1),
        "hold_percentage": round((1 - best_x) * 100, 1),
        "expected_total_wealth": round(best_wealth, 4),
        "expected_excess_vs_sell_all": round(best_expected_excess, 4),
        "var_value": round(best_var, 4),
        "confidence": int(confidence * 100),
        "max_allowed_loss": round(max_loss_allowed, 4),
        "debug_grid": debug
    }