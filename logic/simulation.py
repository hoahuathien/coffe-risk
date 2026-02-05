import numpy as np
import pandas as pd

def calculate_stats(df):
    """
    Calculates logarithmic returns, mean daily return (mu), and daily volatility (sigma).
    """
    if df.empty or 'close' not in df.columns:
        return None, None
    
    # Calculate log returns
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    
    # Drop NaN
    clean_rets = df['log_ret'].dropna()
    
    # Mean and Std Dev
    mu = clean_rets.mean()
    sigma = clean_rets.std()
    
    return mu, sigma

def monte_carlo_sim(current_price, mu, sigma, days, n_scenarios=10000):
    """
    Runs Monte Carlo simulation using Geometric Brownian Motion.
    Returns an array of simulated scenarios (shape: n_scenarios x days).
    """
    dt = 1  # Daily step
    
    # Generating random component: Z ~ N(0, 1)
    # Shape: (n_scenarios, days)
    Z = np.random.normal(0, 1, (n_scenarios, days))
    
    # Drift and Diffusion
    # Price(t) = Price(t-1) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    
    # We can compute cumulative sum of exponents for efficiency
    drift_term = (mu - 0.5 * sigma**2) * dt
    diffusion_term = sigma * np.sqrt(dt) * Z
    
    daily_returns = np.exp(drift_term + diffusion_term)
    
    # Initialize price paths
    price_paths = np.zeros((n_scenarios, days + 1))
    price_paths[:, 0] = current_price
    
    # Accumulate returns
    # cumprod along the time axis
    price_paths[:, 1:] = current_price * np.cumprod(daily_returns, axis=1)
    
    return price_paths
