"""
Market Data Simulation.

Generates synthetic but realistic implied vol surfaces for training
and testing. In production, replace with real option chain data
(e.g. from Bloomberg, CBOE, or broker APIs).
"""

import numpy as np
from dataclasses import dataclass
from sabr_model import SABRParams, sabr_surface


@dataclass
class MarketConfig:
    spot: float = 100.0
    rate: float = 0.05
    div:  float = 0.01
    # SABR ground-truth params (what we pretend the market follows)
    alpha: float = 0.25
    beta:  float = 0.50
    rho:   float = -0.65
    nu:    float = 0.40


def simulate_market_surface(
    config: MarketConfig,
    strikes: np.ndarray,
    expiries: np.ndarray,
    noise_std: float = 0.003,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate a noisy market vol surface around a SABR backbone.

    Adds:
    - Gaussian bid/ask noise
    - A small persistent neural-style residual (what the network learns)

    Returns:
        vols: (len(expiries), len(strikes)) array
    """
    rng = np.random.default_rng(seed)
    F = config.spot * np.exp((config.rate - config.div) * expiries.mean())

    params = SABRParams(
        alpha=config.alpha, beta=config.beta,
        rho=config.rho,     nu=config.nu,
    )
    base = sabr_surface(F, strikes, expiries, params)

    # Add structured residual (smile wings, term-structure effect)
    residual = np.zeros_like(base)
    for i, T in enumerate(expiries):
        for j, K in enumerate(strikes):
            log_m = np.log(K / F)
            # Wing convexity residual
            residual[i, j] = (
                0.012 * log_m ** 2
                - 0.008 * log_m * np.sqrt(T)
                + 0.005 * np.exp(-2 * T)
            )

    noise = rng.normal(0, noise_std, base.shape)
    return np.maximum(base + residual + noise, 0.005)


def generate_standard_grid():
    """Standard option grid used throughout the project."""
    strikes  = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20])
    expiries = np.array([1/52, 1/12, 2/12, 3/12, 6/12, 9/12, 1.0, 1.5, 2.0])
    return strikes, expiries