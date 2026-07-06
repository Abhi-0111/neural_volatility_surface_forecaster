"""
SABR Model — Stochastic Alpha Beta Rho parametric backbone.

Hagan et al. (2002) analytic approximation for implied vol.
Used as the structural prior; neural network learns residuals on top.
"""

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import Optional


@dataclass
class SABRParams:
    alpha: float   # initial vol level σ₀
    beta: float    # CEV exponent (0=normal, 1=lognormal); fixed at 0.5
    rho: float     # correlation between asset and vol (-1 < ρ < 1)
    nu: float      # vol-of-vol ν > 0

    def __post_init__(self):
        assert 0 < self.alpha < 5,    f"alpha={self.alpha} out of range"
        assert 0 < self.beta <= 1,    f"beta={self.beta} out of range"
        assert -1 < self.rho < 1,     f"rho={self.rho} out of range"
        assert self.nu > 0,           f"nu={self.nu} must be positive"


def sabr_implied_vol(
    F: float,
    K: float,
    T: float,
    params: SABRParams,
) -> float:
    """
    Hagan et al. SABR implied vol approximation.
    
    Args:
        F:      Forward price
        K:      Strike
        T:      Time to expiry (years)
        params: SABRParams instance

    Returns:
        Implied Black-Scholes vol (annualised)
    """
    alpha, beta, rho, nu = params.alpha, params.beta, params.rho, params.nu

    if T <= 0:
        return alpha

    FK = F * K
    FK_mid = FK ** ((1 - beta) / 2)
    log_FK = np.log(F / K)

    # Near-the-money expansion
    if abs(log_FK) < 1e-6:
        vol = (alpha / FK_mid) * (
            1
            + ((1 - beta) ** 2 / 24 * alpha ** 2 / FK_mid ** 2
               + rho * beta * nu * alpha / (4 * FK_mid)
               + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
        )
        return max(1e-6, vol)

    # General case
    z = (nu / alpha) * FK_mid * log_FK
    x_z = np.log(
        (np.sqrt(1 - 2 * rho * z + z ** 2) + z - rho) / (1 - rho)
    )

    A = alpha / (
        FK_mid
        * (1 + (1 - beta) ** 2 / 24 * log_FK ** 2
           + (1 - beta) ** 4 / 1920 * log_FK ** 4)
    )
    B = z / (x_z + 1e-12)
    C = (
        1
        + ((1 - beta) ** 2 / 24 * alpha ** 2 / FK_mid ** 2
           + rho * beta * nu * alpha / (4 * FK_mid)
           + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    )

    vol = A * B * C
    return max(1e-6, vol)


def sabr_surface(
    F: float,
    strikes: np.ndarray,
    expiries: np.ndarray,
    params: SABRParams,
) -> np.ndarray:
    """
    Compute full SABR implied vol surface.

    Returns:
        surface: (len(expiries), len(strikes)) array of implied vols
    """
    surface = np.zeros((len(expiries), len(strikes)))
    for i, T in enumerate(expiries):
        for j, K in enumerate(strikes):
            surface[i, j] = sabr_implied_vol(F, K, T, params)
    return surface


def calibrate_sabr(
    F: float,
    market_strikes: np.ndarray,
    market_expiries: np.ndarray,
    market_vols: np.ndarray,
    beta: float = 0.5,
    initial_guess: Optional[np.ndarray] = None,
) -> SABRParams:
    """
    Calibrate SABR to market implied vols via least squares.

    Args:
        F:               Forward price
        market_strikes:  1-D array of strikes
        market_expiries: 1-D array of expiries (years)
        market_vols:     2-D array (expiries × strikes) of market IVs
        beta:            Fixed CEV exponent (default 0.5)
        initial_guess:   [alpha, rho, nu]; defaults to sensible start

    Returns:
        Calibrated SABRParams
    """
    if initial_guess is None:
        initial_guess = np.array([0.25, -0.5, 0.40])

    def objective(x):
        alpha, rho, nu = x
        # Bounds enforcement via penalty
        if alpha <= 0 or alpha > 3:
            return 1e8
        if not -0.999 < rho < 0.999:
            return 1e8
        if nu <= 0 or nu > 3:
            return 1e8
        p = SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)
        total_sq = 0.0
        for i, T in enumerate(market_expiries):
            for j, K in enumerate(market_strikes):
                model_v = sabr_implied_vol(F, K, T, p)
                total_sq += (model_v - market_vols[i, j]) ** 2
        return total_sq

    result = minimize(
        objective,
        initial_guess,
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 5000},
    )

    alpha, rho, nu = result.x
    # Clamp to valid domain after optimisation
    alpha = np.clip(alpha, 0.01, 2.99)
    rho   = np.clip(rho,  -0.999, 0.999)
    nu    = np.clip(nu,    0.01, 2.99)
    return SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)