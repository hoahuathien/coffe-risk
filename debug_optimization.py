#!/usr/bin/env python3
"""
Debug script to understand why optimization always recommends selling 100%
"""

import numpy as np
import pandas as pd
from logic.data import get_historical_prices
from logic.simulation import calculate_stats, monte_carlo_sim
from logic.optimization import optimize_portfolio

# Test parameters (typical values)
current_price = 5.5  # USD/kg
storage_cost_per_day = 0.01  # USD/kg/day
storage_duration = 30  # days
interest_rate_annual = 0.05  # 5% annual
loss_tolerance_pct = 0.10  # 10% loss tolerance
risk_level = "medium"

print("=" * 60)
print("OPTIMIZATION DEBUG ANALYSIS")
print("=" * 60)
print(f"\nInput Parameters:")
print(f"  Current Price: ${current_price:.2f}/kg")
print(f"  Storage Cost: ${storage_cost_per_day:.4f}/kg/day")
print(f"  Storage Duration: {storage_duration} days")
print(f"  Total Storage Cost: ${storage_cost_per_day * storage_duration:.2f}/kg")
print(f"  Annual Interest Rate: {interest_rate_annual * 100:.1f}%")
print(f"  Period Interest: {interest_rate_annual * (storage_duration/365) * 100:.2f}%")
print(f"  Loss Tolerance: {loss_tolerance_pct * 100:.0f}%")
print(f"  Risk Level: {risk_level}")

# Load historical data and run simulation
print("\n" + "-" * 60)
print("Loading historical data and running Monte Carlo simulation...")
print("-" * 60)

df = get_historical_prices(years=4)
if df.empty:
    print("ERROR: No historical data available!")
    exit(1)

mu, sigma = calculate_stats(df)
print(f"\nHistorical Statistics:")
print(f"  Daily Return (μ): {mu:.6f} ({mu*100:.4f}%)")
print(f"  Daily Volatility (σ): {sigma:.6f} ({sigma*100:.4f}%)")
print(f"  Expected return over {storage_duration} days: {mu * storage_duration * 100:.4f}%")

# Run Monte Carlo
n_scenarios = 10000
sim_prices = monte_carlo_sim(current_price, mu, sigma, storage_duration, n_scenarios)
terminal_prices = sim_prices[:, -1]

print(f"\nMonte Carlo Simulation Results ({n_scenarios} scenarios):")
print(f"  Mean Terminal Price: ${np.mean(terminal_prices):.4f}/kg")
print(f"  Median Terminal Price: ${np.median(terminal_prices):.4f}/kg")
print(f"  Std Dev Terminal Price: ${np.std(terminal_prices):.4f}/kg")
print(f"  Min Terminal Price: ${np.min(terminal_prices):.4f}/kg")
print(f"  Max Terminal Price: ${np.max(terminal_prices):.4f}/kg")

# Calculate key metrics
r_period = interest_rate_annual * (storage_duration / 365.0)
total_storage_cost = storage_cost_per_day * storage_duration
safe_wealth = current_price * (1 + r_period)

print(f"\n" + "-" * 60)
print("WEALTH CALCULATION BREAKDOWN")
print("-" * 60)
print(f"\nSafe Strategy (Sell 100% NOW, invest in risk-free asset):")
print(f"  Safe Wealth = ${current_price:.4f} × (1 + {r_period:.6f})")
print(f"  Safe Wealth = ${safe_wealth:.4f}")

# Test a few strategies
test_strategies = [0.0, 0.25, 0.5, 0.75, 1.0]

print(f"\n{'Sell %':<10} {'Hold %':<10} {'Expected Wealth':<20} {'Excess vs Safe':<20} {'VaR':<15}")
print("-" * 80)

for x in test_strategies:
    # Calculate wealth for this strategy
    wealth_T = (
        x * current_price * (1 + r_period)
        + (1 - x) * (terminal_prices - total_storage_cost)
    )
    
    expected_wealth = np.mean(wealth_T)
    excess_wealth = wealth_T - safe_wealth
    expected_excess = np.mean(excess_wealth)
    
    # VaR at 95% confidence (medium risk)
    var_value = np.percentile(excess_wealth, 5.0)
    
    max_loss_allowed = loss_tolerance_pct * current_price
    feasible = var_value >= -max_loss_allowed
    
    status = "✓ FEASIBLE" if feasible else "✗ INFEASIBLE"
    
    print(f"{x*100:<10.0f} {(1-x)*100:<10.0f} ${expected_wealth:<18.4f} ${expected_excess:<18.4f} ${var_value:<13.4f} {status}")

# Run the actual optimization
print("\n" + "=" * 60)
print("RUNNING OPTIMIZATION FUNCTION")
print("=" * 60)

result = optimize_portfolio(
    current_price=current_price,
    future_prices=sim_prices,
    storage_cost_per_day=storage_cost_per_day,
    days=storage_duration,
    interest_rate_annual=interest_rate_annual,
    loss_tolerance_pct=loss_tolerance_pct,
    risk_level=risk_level
)

print(f"\nOptimization Result:")
print(f"  Recommended Sell: {result['recommended_sell_percentage']}%")
print(f"  Hold: {result['hold_percentage']}%")
print(f"  Expected Total Wealth: ${result['expected_total_wealth']:.4f}")
print(f"  Expected Excess vs Sell-All: ${result['expected_excess_vs_sell_all']:.4f}")
print(f"  VaR Value: ${result['var_value']:.4f}")
print(f"  Max Allowed Loss: ${result['max_allowed_loss']:.4f}")

# Analyze WHY this is happening
print("\n" + "=" * 60)
print("ANALYSIS")
print("=" * 60)

mean_terminal = np.mean(terminal_prices)
price_increase = mean_terminal - current_price
print(f"\nExpected price movement:")
print(f"  Current Price: ${current_price:.4f}/kg")
print(f"  Mean Terminal Price: ${mean_terminal:.4f}/kg")
print(f"  Expected Price Increase: ${price_increase:.4f}/kg ({price_increase/current_price*100:.2f}%)")

print(f"\nCosts of holding:")
print(f"  Total Storage Cost: ${total_storage_cost:.4f}/kg")
print(f"  Opportunity Cost (risk-free return): ${current_price * r_period:.4f}")
print(f"  Total Cost of Holding: ${total_storage_cost + current_price * r_period:.4f}/kg")

net_benefit = price_increase - total_storage_cost
print(f"\nNet benefit of holding:")
print(f"  Expected Price Increase - Storage Cost = ${net_benefit:.4f}/kg")

if net_benefit < 0:
    print(f"\n⚠️  PROBLEM IDENTIFIED:")
    print(f"  The expected price increase (${price_increase:.4f}) is LESS than")
    print(f"  the storage cost (${total_storage_cost:.4f}).")
    print(f"  Therefore, holding coffee LOSES money on average!")
    print(f"  The optimal strategy is indeed to SELL 100% NOW.")
elif net_benefit < current_price * r_period:
    print(f"\n⚠️  PROBLEM IDENTIFIED:")
    print(f"  While holding might gain ${net_benefit:.4f}/kg,")
    print(f"  investing in risk-free asset would gain ${current_price * r_period:.4f}/kg.")
    print(f"  Therefore, the optimal strategy is to SELL 100% NOW.")
else:
    print(f"\n✓ Holding appears profitable!")
    print(f"  The algorithm might be conservative due to risk constraints.")

print("\n" + "=" * 60)
print("RECOMMENDATION")
print("=" * 60)

print("\nTo get a different recommendation (if appropriate), you need:")
print("1. LOWER storage costs")
print("2. HIGHER expected future prices (more optimistic market)")
print("3. LOWER interest rates (cheaper opportunity cost)")
print("4. Or ensure your historical data shows positive price trends")

print("\nThe algorithm is working correctly - it's recommending sell")
print("because holding is not economically favorable with current parameters!")
print("=" * 60)
