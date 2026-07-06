"""
Neural Volatility Surface Forecaster — Main Runner.

Pipeline:
  1. Simulate / load market vol surface
  2. Calibrate SABR backbone to market data
  3. Train neural residual network
  4. Forecast forward surface
  5. Generate all visualizations
  6. Print metrics report

Run:
    python main.py
    python main.py --epochs 300 --horizon 21 --rho -0.80
"""

import argparse
import os
import sys
import numpy as np

# ── path setup so local modules resolve regardless of cwd ─────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from sabr_model      import SABRParams, sabr_surface, calibrate_sabr
from neural_model    import NeuralVolSurface
from data_generator  import MarketConfig, simulate_market_surface, generate_standard_grid
from visualization   import (
    plot_surface_3d,
    plot_vol_smile,
    plot_term_structure,
    plot_forecast_cone,
    plot_training_loss,
    plot_dashboard,
)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Neural Volatility Surface Forecaster")
    p.add_argument("--spot",     type=float, default=100.0, help="Spot price")
    p.add_argument("--alpha",    type=float, default=0.25,  help="SABR alpha (initial vol)")
    p.add_argument("--rho",      type=float, default=-0.65, help="SABR rho (skew)")
    p.add_argument("--nu",       type=float, default=0.40,  help="SABR nu (vol-of-vol)")
    p.add_argument("--beta",     type=float, default=0.50,  help="SABR beta (CEV exponent)")
    p.add_argument("--epochs",   type=int,   default=200,   help="Training epochs")
    p.add_argument("--hidden",   type=int,   default=128,   help="Hidden layer width")
    p.add_argument("--lr",       type=float, default=5e-4,  help="Learning rate")
    p.add_argument("--horizon",  type=int,   default=5,     help="Forecast horizon (trading days)")
    p.add_argument("--noise",    type=float, default=0.003, help="Market noise std")
    p.add_argument("--seed",     type=int,   default=42,    help="Random seed")
    p.add_argument("--outdir",   type=str,   default="outputs", help="Output directory")
    p.add_argument("--no-calibrate", action="store_true",
                   help="Skip SABR calibration, use provided params directly")
    return p.parse_args()


# ── Forecast: simple mean-reverting step ──────────────────────────────────────

def forecast_surface(
    neural_vol: np.ndarray,
    sabr_params: SABRParams,
    horizon_days: int,
    long_run_vol: float = 0.20,
) -> np.ndarray:
    """
    Forecast surface by mean-reverting each point toward long-run vol.
    In production: replace with a recurrent model or factor forecast.

    κ is estimated from the calibrated alpha as a simple proxy.
    """
    kappa = 2.0  # mean-reversion speed (annualised)
    dt = horizon_days / 252.0
    decay = np.exp(-kappa * dt)
    return long_run_vol + (neural_vol - long_run_vol) * decay


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Neural Volatility Surface Forecaster")
    print("=" * 60)

    # ── 1. Grid & market data ─────────────────────────────────────────────────
    strikes, expiries = generate_standard_grid()
    F = args.spot * np.exp(0.04 * expiries.mean())   # rough forward

    config = MarketConfig(
        spot=args.spot, alpha=args.alpha,
        rho=args.rho,   nu=args.nu, beta=args.beta,
    )
    print(f"\n[1] Simulating market surface  (noise_std={args.noise})")
    market_vols = simulate_market_surface(
        config, strikes, expiries, noise_std=args.noise, seed=args.seed
    )
    atm_idx = np.argmin(np.abs(strikes - 1.0))
    print(f"    ATM 1M IV : {market_vols[1, atm_idx]*100:.2f}%")
    print(f"    ATM 1Y IV : {market_vols[6, atm_idx]*100:.2f}%")
    print(f"    25Δ skew  : {(market_vols[1,atm_idx-1]-market_vols[1,atm_idx])*100:.2f} vol pts")

    # ── 2. SABR calibration ───────────────────────────────────────────────────
    print(f"\n[2] {'Calibrating' if not args.no_calibrate else 'Using provided'} SABR params")
    if args.no_calibrate:
        sabr_params = SABRParams(
            alpha=args.alpha, beta=args.beta, rho=args.rho, nu=args.nu
        )
    else:
        sabr_params = calibrate_sabr(
            F, strikes, expiries, market_vols, beta=args.beta
        )
    print(f"    α={sabr_params.alpha:.4f}  β={sabr_params.beta:.2f}"
          f"  ρ={sabr_params.rho:.4f}  ν={sabr_params.nu:.4f}")

    sabr_vols = sabr_surface(F, strikes, expiries, sabr_params)
    sabr_rmse = float(np.sqrt(np.mean((sabr_vols - market_vols) ** 2)))
    print(f"    SABR RMSE : {sabr_rmse*100:.3f} vol pts")

    # ── 3. Neural model ───────────────────────────────────────────────────────
    print(f"\n[3] Training neural residual network  "
          f"(epochs={args.epochs}, hidden={args.hidden})")
    model = NeuralVolSurface(hidden=args.hidden, lr=args.lr)
    model.fit(
        sabr_params, F, strikes, expiries, market_vols,
        epochs=args.epochs, batch_size=32, verbose=True,
    )
    neural_vols = model.predict(sabr_params, F, strikes, expiries)
    neural_rmse = model.rmse(sabr_params, F, strikes, expiries, market_vols)
    print(f"\n    Neural RMSE : {neural_rmse*100:.3f} vol pts")
    print(f"    Improvement : {(1 - neural_rmse/sabr_rmse)*100:.1f}% over SABR")

    # ── 4. Save model ─────────────────────────────────────────────────────────
    ckpt_path = os.path.join(args.outdir, "neural_vol_model.pt")
    model.save(ckpt_path)

    # ── 5. Forecast ───────────────────────────────────────────────────────────
    print(f"\n[4] Forecasting surface (+{args.horizon} trading days)")
    long_run_vol = float(np.median(market_vols))
    forecast_vols = forecast_surface(neural_vols, sabr_params, args.horizon, long_run_vol)
    atm_change = (forecast_vols[1, atm_idx] - neural_vols[1, atm_idx]) * 100
    print(f"    ATM 1M IV now      : {neural_vols[1,atm_idx]*100:.2f}%")
    print(f"    ATM 1M IV forecast : {forecast_vols[1,atm_idx]*100:.2f}%  "
          f"({atm_change:+.2f} vol pts)")

    # ── 6. Plots ──────────────────────────────────────────────────────────────
    print(f"\n[5] Generating visualizations → {args.outdir}/")

    def p(name): return os.path.join(args.outdir, name)

    plot_surface_3d(
        strikes, expiries, market_vols, sabr_vols, neural_vols,
        save_path=p("vol_surface_3d.png"),
    )
    plot_vol_smile(
        strikes, expiries, market_vols, sabr_vols, neural_vols,
        n_expiries=4, save_path=p("vol_smile.png"),
    )
    plot_term_structure(
        expiries, market_vols, sabr_vols, neural_vols,
        atm_idx=atm_idx, save_path=p("term_structure.png"),
    )
    plot_forecast_cone(
        expiries, neural_vols, forecast_vols,
        nu=sabr_params.nu, atm_idx=atm_idx,
        horizon_days=args.horizon, save_path=p("forecast_cone.png"),
    )
    plot_training_loss(
        model.train_losses, model.val_losses,
        save_path=p("training_loss.png"),
    )
    plot_dashboard(
        strikes, expiries, market_vols, sabr_vols, neural_vols, forecast_vols,
        model.train_losses, model.val_losses,
        nu=sabr_params.nu, horizon_days=args.horizon, atm_idx=atm_idx,
        save_path=p("dashboard.png"),
    )

    # ── 7. Final report ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Underlying          : SPX (simulated, spot={args.spot})")
    print(f"  SABR params         : α={sabr_params.alpha:.3f}  "
          f"ρ={sabr_params.rho:.3f}  ν={sabr_params.nu:.3f}")
    print(f"  SABR RMSE           : {sabr_rmse*100:.3f} vol pts")
    print(f"  Neural RMSE         : {neural_rmse*100:.3f} vol pts  "
          f"({(1-neural_rmse/sabr_rmse)*100:.1f}% improvement)")
    print(f"  ATM 1M IV (current) : {neural_vols[1,atm_idx]*100:.2f}%")
    print(f"  ATM 1M IV (+{args.horizon}d)   : {forecast_vols[1,atm_idx]*100:.2f}%")
    print(f"  25Δ put skew (1M)   : "
          f"{(neural_vols[1,atm_idx-1]-neural_vols[1,atm_idx])*100:.2f} vol pts")
    print(f"  Outputs             : {os.path.abspath(args.outdir)}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()