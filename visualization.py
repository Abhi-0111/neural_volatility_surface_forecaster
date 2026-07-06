"""
Visualization Module — Neural Volatility Surface Forecaster.

Produces:
  1. 3-D implied vol surface (matplotlib)
  2. Vol smile per expiry  (matplotlib)
  3. ATM term structure    (matplotlib)
  4. Forecast uncertainty cone
  5. Training loss curves
  6. Interactive Plotly surface (optional)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.gridspec import GridSpec
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 (registers 3-D projection)
from typing import Optional


# ── House style ───────────────────────────────────────────────────────────────

DARK  = "#0f1117"
PANEL = "#1a1d27"
GRID  = "#2a2d3a"
TEXT  = "#e2e4ef"
MUTED = "#7b7f9e"
BLUE  = "#4f8ef7"
RED   = "#f76b6b"
GREEN = "#4fcc9a"
AMBER = "#f7c04f"

EXPIRY_LABELS = {
    1/52:  "1W",
    1/12:  "1M",
    2/12:  "2M",
    3/12:  "3M",
    6/12:  "6M",
    9/12:  "9M",
    1.0:   "1Y",
    1.5:   "18M",
    2.0:   "2Y",
}

def _style():
    plt.rcParams.update({
        "figure.facecolor":  DARK,
        "axes.facecolor":    PANEL,
        "axes.edgecolor":    GRID,
        "axes.labelcolor":   TEXT,
        "axes.titlecolor":   TEXT,
        "xtick.color":       MUTED,
        "ytick.color":       MUTED,
        "text.color":        TEXT,
        "grid.color":        GRID,
        "grid.linewidth":    0.6,
        "legend.facecolor":  PANEL,
        "legend.edgecolor":  GRID,
        "font.family":       "sans-serif",
        "font.size":         9,
        "axes.titlesize":    11,
        "axes.labelsize":    9,
    })

_style()


# ── 1. 3-D Surface ────────────────────────────────────────────────────────────

def plot_surface_3d(
    strikes:    np.ndarray,
    expiries:   np.ndarray,
    market_vol: np.ndarray,
    sabr_vol:   np.ndarray,
    neural_vol: np.ndarray,
    save_path:  str = "vol_surface_3d.png",
):
    """
    Side-by-side 3-D plots: market surface vs. neural forecast surface.
    """
    fig = plt.figure(figsize=(16, 7), facecolor=DARK)
    fig.suptitle("Implied Volatility Surface — Market vs Neural Forecast",
                 color=TEXT, fontsize=13, y=0.97)

    K_grid, T_grid = np.meshgrid(strikes, expiries)
    T_labels = [EXPIRY_LABELS.get(t, f"{t:.2f}") for t in expiries]

    panels = [
        (market_vol,  "Market (simulated)",        BLUE,  131),
        (neural_vol,  "Neural Forecast",            RED,   132),
        (neural_vol - market_vol, "Residual (Neural − Market)", AMBER, 133),
    ]

    for surf, title, color, pos in panels:
        ax = fig.add_subplot(pos, projection="3d")
        ax.set_facecolor(PANEL)

        vmin, vmax = surf.min(), surf.max()
        norm = plt.Normalize(vmin, vmax)
        cmap = cm.coolwarm if "Residual" in title else cm.plasma

        ax.plot_surface(
            K_grid, T_grid, surf,
            facecolors=cmap(norm(surf)),
            alpha=0.88, edgecolor=GRID, linewidth=0.2,
        )

        ax.set_xlabel("Moneyness K/F", labelpad=6, color=MUTED)
        ax.set_ylabel("Expiry (yr)",   labelpad=6, color=MUTED)
        ax.set_zlabel("IV",            labelpad=6, color=MUTED)
        ax.set_title(title, color=TEXT, pad=10)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor(GRID)
        ax.yaxis.pane.set_edgecolor(GRID)
        ax.zaxis.pane.set_edgecolor(GRID)
        ax.zaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
        ax.view_init(elev=28, azim=-55)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  [plot] 3-D surface → {save_path}")


# ── 2. Vol Smile ─────────────────────────────────────────────────────────────

def plot_vol_smile(
    strikes:    np.ndarray,
    expiries:   np.ndarray,
    market_vol: np.ndarray,
    sabr_vol:   np.ndarray,
    neural_vol: np.ndarray,
    n_expiries: int = 4,
    save_path:  str = "vol_smile.png",
):
    """
    Vol smile (IV vs. moneyness) for selected expiries.
    Shows: market dots, SABR dashed line, neural solid line.
    """
    idxs  = np.linspace(0, len(expiries) - 1, n_expiries, dtype=int)
    ncols = 2
    nrows = (n_expiries + 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows), facecolor=DARK)
    fig.suptitle("Implied Vol Smile — SABR vs Neural vs Market",
                 color=TEXT, fontsize=13, y=0.98)
    axes = axes.flatten()

    for ax_i, i in enumerate(idxs):
        ax = axes[ax_i]
        T  = expiries[i]
        label = EXPIRY_LABELS.get(T, f"{T:.2f}Y")

        ax.plot(strikes, market_vol[i] * 100, "o", color=BLUE,
                markersize=5, label="Market", zorder=4)
        ax.plot(strikes, sabr_vol[i]   * 100, "--", color=GREEN,
                linewidth=1.6, label="SABR", alpha=0.85)
        ax.plot(strikes, neural_vol[i] * 100, "-",  color=RED,
                linewidth=2.0, label="Neural")

        # Residual band
        ax.fill_between(
            strikes,
            sabr_vol[i]   * 100,
            neural_vol[i] * 100,
            alpha=0.12, color=AMBER, label="Residual"
        )

        ax.set_title(f"Expiry: {label}", color=TEXT)
        ax.set_xlabel("Moneyness K/F")
        ax.set_ylabel("Implied Vol (%)")
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8)

    # Hide unused axes
    for ax in axes[n_expiries:]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  [plot] Vol smile → {save_path}")


# ── 3. ATM Term Structure ─────────────────────────────────────────────────────

def plot_term_structure(
    expiries:   np.ndarray,
    market_vol: np.ndarray,
    sabr_vol:   np.ndarray,
    neural_vol: np.ndarray,
    atm_idx:    int = 4,
    save_path:  str = "term_structure.png",
):
    """
    ATM implied vol term structure across expiries.
    """
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK)
    ax.set_facecolor(PANEL)

    t_labels = [EXPIRY_LABELS.get(t, f"{t:.2f}") for t in expiries]
    x = np.arange(len(expiries))

    mkt  = market_vol[:, atm_idx] * 100
    sabr = sabr_vol[:,   atm_idx] * 100
    neu  = neural_vol[:, atm_idx] * 100

    ax.fill_between(x, sabr, neu, alpha=0.15, color=AMBER, label="SABR→Neural correction")
    ax.plot(x, mkt,  "o-",  color=BLUE,  linewidth=2.0, markersize=6, label="Market ATM IV")
    ax.plot(x, sabr, "s--", color=GREEN, linewidth=1.6, markersize=5, label="SABR")
    ax.plot(x, neu,  "D-",  color=RED,   linewidth=2.0, markersize=5, label="Neural")

    ax.set_xticks(x)
    ax.set_xticklabels(t_labels)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax.set_xlabel("Expiry")
    ax.set_ylabel("ATM Implied Vol (%)")
    ax.set_title("ATM Implied Volatility Term Structure", color=TEXT)
    ax.grid(True, alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  [plot] Term structure → {save_path}")


# ── 4. Forecast Uncertainty Cone ─────────────────────────────────────────────

def plot_forecast_cone(
    expiries:     np.ndarray,
    neural_vol:   np.ndarray,
    forecast_vol: np.ndarray,
    nu:           float = 0.40,
    atm_idx:      int   = 4,
    horizon_days: int   = 5,
    save_path:    str   = "forecast_cone.png",
):
    """
    ATM vol forecast with 68% and 95% confidence bands.
    Uncertainty scales with vol-of-vol (ν) and sqrt(horizon).
    """
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK)
    ax.set_facecolor(PANEL)

    t_labels = [EXPIRY_LABELS.get(t, f"{t:.2f}") for t in expiries]
    x = np.arange(len(expiries))

    base    = neural_vol[:,   atm_idx] * 100
    fwd     = forecast_vol[:, atm_idx] * 100

    # Uncertainty: ν × √(horizon/252) × base_vol × scaling
    unc_scale = nu * np.sqrt(horizon_days / 252)
    unc_68 = base * unc_scale * 100
    unc_95 = base * unc_scale * 100 * 1.96

    ax.fill_between(x, fwd - unc_95, fwd + unc_95,
                    alpha=0.10, color=RED, label="95% CI")
    ax.fill_between(x, fwd - unc_68, fwd + unc_68,
                    alpha=0.20, color=RED, label="68% CI")
    ax.plot(x, base, "o--", color=BLUE,  linewidth=1.8, markersize=5, label="Current")
    ax.plot(x, fwd,  "D-",  color=RED,   linewidth=2.2, markersize=5, label=f"Forecast +{horizon_days}d")

    ax.set_xticks(x)
    ax.set_xticklabels(t_labels)
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax.set_xlabel("Expiry")
    ax.set_ylabel("ATM Implied Vol (%)")
    ax.set_title(f"Vol Forecast Uncertainty Cone (ν={nu:.2f}, horizon={horizon_days}d)",
                 color=TEXT)
    ax.grid(True, alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  [plot] Forecast cone → {save_path}")


# ── 5. Training Loss Curves ───────────────────────────────────────────────────

def plot_training_loss(
    train_losses: list,
    val_losses:   list,
    save_path:    str = "training_loss.png",
):
    """
    Training vs. validation Huber loss across epochs.
    """
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=DARK)
    ax.set_facecolor(PANEL)

    epochs = np.arange(1, len(train_losses) + 1)
    ax.semilogy(epochs, [l * 100 for l in train_losses],
                color=BLUE, linewidth=1.8, label="Train loss")
    ax.semilogy(epochs, [l * 100 for l in val_losses],
                color=RED,  linewidth=1.8, label="Val loss",  linestyle="--")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss (vol pts, log scale)")
    ax.set_title("Neural Network Training — Loss Curves", color=TEXT)
    ax.grid(True, alpha=0.4, which="both")
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  [plot] Training loss → {save_path}")


# ── 6. Dashboard (all panels in one figure) ───────────────────────────────────

def plot_dashboard(
    strikes:      np.ndarray,
    expiries:     np.ndarray,
    market_vol:   np.ndarray,
    sabr_vol:     np.ndarray,
    neural_vol:   np.ndarray,
    forecast_vol: np.ndarray,
    train_losses: list,
    val_losses:   list,
    nu:           float = 0.40,
    horizon_days: int   = 5,
    atm_idx:      int   = 4,
    save_path:    str   = "dashboard.png",
):
    """
    Full 6-panel dashboard combining all key visualizations.
    """
    fig = plt.figure(figsize=(18, 14), facecolor=DARK)
    fig.suptitle(
        "Neural Volatility Surface Forecaster — Full Dashboard",
        color=TEXT, fontsize=15, fontweight="bold", y=0.98
    )
    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    t_labels = [EXPIRY_LABELS.get(t, f"{t:.2f}") for t in expiries]
    x = np.arange(len(expiries))

    # ── Panel A: 3-D surface (neural) ─────────────────────────────────────────
    ax3d = fig.add_subplot(gs[0, :2], projection="3d")
    ax3d.set_facecolor(PANEL)
    K_g, T_g = np.meshgrid(strikes, expiries)
    norm = plt.Normalize(neural_vol.min(), neural_vol.max())
    ax3d.plot_surface(K_g, T_g, neural_vol,
                      facecolors=cm.plasma(norm(neural_vol)),
                      alpha=0.88, edgecolor=GRID, linewidth=0.2)
    ax3d.set_xlabel("Moneyness",  color=MUTED, labelpad=5)
    ax3d.set_ylabel("Expiry (yr)", color=MUTED, labelpad=5)
    ax3d.set_zlabel("IV",          color=MUTED, labelpad=5)
    ax3d.set_title("Neural Implied Vol Surface", color=TEXT, pad=8)
    ax3d.zaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax3d.view_init(elev=28, azim=-50)
    ax3d.tick_params(colors=MUTED, labelsize=7)
    ax3d.xaxis.pane.fill = ax3d.yaxis.pane.fill = ax3d.zaxis.pane.fill = False

    # ── Panel B: Training loss ─────────────────────────────────────────────────
    ax_loss = fig.add_subplot(gs[0, 2])
    ax_loss.set_facecolor(PANEL)
    ep = np.arange(1, len(train_losses) + 1)
    ax_loss.semilogy(ep, [l * 100 for l in train_losses], color=BLUE, lw=1.6, label="Train")
    ax_loss.semilogy(ep, [l * 100 for l in val_losses],   color=RED,  lw=1.6, label="Val", ls="--")
    ax_loss.set_title("Training Loss", color=TEXT)
    ax_loss.set_xlabel("Epoch"); ax_loss.set_ylabel("Huber Loss (log)")
    ax_loss.grid(True, alpha=0.4, which="both"); ax_loss.legend(fontsize=8)

    # ── Panel C: Smile (1M) ────────────────────────────────────────────────────
    ax_sm1 = fig.add_subplot(gs[1, 0])
    ax_sm1.set_facecolor(PANEL)
    i1m = np.argmin(np.abs(expiries - 1/12))
    ax_sm1.plot(strikes, market_vol[i1m] * 100, "o", color=BLUE,  ms=5, label="Market")
    ax_sm1.plot(strikes, sabr_vol[i1m]   * 100, "--", color=GREEN, lw=1.6, label="SABR")
    ax_sm1.plot(strikes, neural_vol[i1m] * 100, "-",  color=RED,   lw=2.0, label="Neural")
    ax_sm1.set_title("Vol Smile — 1M", color=TEXT)
    ax_sm1.set_xlabel("Moneyness"); ax_sm1.set_ylabel("IV (%)")
    ax_sm1.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax_sm1.grid(True, alpha=0.4); ax_sm1.legend(fontsize=8)

    # ── Panel D: Smile (3M) ────────────────────────────────────────────────────
    ax_sm3 = fig.add_subplot(gs[1, 1])
    ax_sm3.set_facecolor(PANEL)
    i3m = np.argmin(np.abs(expiries - 3/12))
    ax_sm3.plot(strikes, market_vol[i3m] * 100, "o", color=BLUE,  ms=5, label="Market")
    ax_sm3.plot(strikes, sabr_vol[i3m]   * 100, "--", color=GREEN, lw=1.6, label="SABR")
    ax_sm3.plot(strikes, neural_vol[i3m] * 100, "-",  color=RED,   lw=2.0, label="Neural")
    ax_sm3.set_title("Vol Smile — 3M", color=TEXT)
    ax_sm3.set_xlabel("Moneyness"); ax_sm3.set_ylabel("IV (%)")
    ax_sm3.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax_sm3.grid(True, alpha=0.4); ax_sm3.legend(fontsize=8)

    # ── Panel E: Residual heatmap ──────────────────────────────────────────────
    ax_res = fig.add_subplot(gs[1, 2])
    ax_res.set_facecolor(PANEL)
    residual = (neural_vol - market_vol) * 100
    im = ax_res.imshow(residual, aspect="auto", cmap="RdYlGn_r",
                       vmin=-residual.std() * 2, vmax=residual.std() * 2)
    ax_res.set_xticks(np.arange(len(strikes)))
    ax_res.set_xticklabels([f"{k:.2f}" for k in strikes], rotation=45, fontsize=7)
    ax_res.set_yticks(np.arange(len(expiries)))
    ax_res.set_yticklabels(t_labels, fontsize=7)
    ax_res.set_title("Residual Heatmap (Neural − Market, %%)", color=TEXT)
    cbar = plt.colorbar(im, ax=ax_res, shrink=0.85)
    cbar.ax.tick_params(colors=MUTED, labelsize=7)

    # ── Panel F: ATM term structure ────────────────────────────────────────────
    ax_ts = fig.add_subplot(gs[2, 0:2])
    ax_ts.set_facecolor(PANEL)
    mkt  = market_vol[:, atm_idx] * 100
    sabr = sabr_vol[:,   atm_idx] * 100
    neu  = neural_vol[:, atm_idx] * 100
    fwd  = forecast_vol[:, atm_idx] * 100
    ax_ts.fill_between(x, sabr, neu, alpha=0.15, color=AMBER, label="SABR→Neural correction")
    ax_ts.plot(x, mkt,  "o-",  color=BLUE,  lw=2.0, ms=6, label="Market ATM")
    ax_ts.plot(x, sabr, "s--", color=GREEN, lw=1.6, ms=5, label="SABR")
    ax_ts.plot(x, neu,  "D-",  color=RED,   lw=2.0, ms=5, label="Neural")
    ax_ts.plot(x, fwd,  "^:",  color=AMBER, lw=1.8, ms=5, label=f"Forecast +{horizon_days}d")
    ax_ts.set_xticks(x); ax_ts.set_xticklabels(t_labels)
    ax_ts.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax_ts.set_title("ATM Implied Vol — Term Structure & Forecast", color=TEXT)
    ax_ts.set_xlabel("Expiry"); ax_ts.set_ylabel("ATM IV (%)")
    ax_ts.grid(True, alpha=0.4); ax_ts.legend(fontsize=8)

    # ── Panel G: Forecast cone ─────────────────────────────────────────────────
    ax_cone = fig.add_subplot(gs[2, 2])
    ax_cone.set_facecolor(PANEL)
    unc_scale = nu * np.sqrt(horizon_days / 252)
    unc_68 = neu * unc_scale
    unc_95 = neu * unc_scale * 1.96
    ax_cone.fill_between(x, fwd - unc_95, fwd + unc_95, alpha=0.10, color=RED, label="95% CI")
    ax_cone.fill_between(x, fwd - unc_68, fwd + unc_68, alpha=0.22, color=RED, label="68% CI")
    ax_cone.plot(x, neu, "o--", color=BLUE, lw=1.8, ms=5, label="Current")
    ax_cone.plot(x, fwd, "D-",  color=RED,  lw=2.2, ms=5, label=f"+{horizon_days}d forecast")
    ax_cone.set_xticks(x); ax_cone.set_xticklabels(t_labels, rotation=45, fontsize=7)
    ax_cone.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f%%"))
    ax_cone.set_title("Forecast Uncertainty Cone", color=TEXT)
    ax_cone.set_xlabel("Expiry"); ax_cone.set_ylabel("ATM IV (%)")
    ax_cone.grid(True, alpha=0.4); ax_cone.legend(fontsize=8)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"  [plot] Dashboard → {save_path}")