"""
Neural Volatility Surface Model.

Architecture: 4-layer feedforward network that learns the residual
between SABR and true market vols.

  Input  → [moneyness, log(T), ATM_IV, skew, curvature]   (5 features)
  Hidden → 128 → 128 → 128 → 64   (ReLU activations)
  Output → scalar IV residual

The full model predicts:
    IV(K, T) = SABR(K, T; θ) + NeuralResidual(K, T; φ)

This hybrid keeps the SABR structure (no-arbitrage backbone) while
letting the network capture smile dynamics SABR misses.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Optional
from sabr_model import SABRParams, sabr_implied_vol, sabr_surface


# ─── Feature Engineering ──────────────────────────────────────────────────────

def build_features(
    strikes: np.ndarray,
    expiries: np.ndarray,
    F: float,
    atm_iv: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build (N, 5) feature matrix from a grid of (strike, expiry) pairs.

    Features:
        0: log-moneyness  log(K / F)
        1: log-expiry     log(T)
        2: sqrt-expiry    √T          (vol-time scaling)
        3: moneyness²     log(K/F)²   (curvature proxy)
        4: ATM IV level   (if provided, else 0)
    """
    features = []
    for T in expiries:
        for K in strikes:
            log_m = np.log(K / F)
            log_T = np.log(T)
            sqrt_T = np.sqrt(T)
            log_m2 = log_m ** 2
            atm = atm_iv[np.argmin(np.abs(expiries - T))] if atm_iv is not None else 0.0
            features.append([log_m, log_T, sqrt_T, log_m2, atm])
    return np.array(features, dtype=np.float32)


# ─── Network Architecture ─────────────────────────────────────────────────────

class VolResidualNet(nn.Module):
    """
    4-layer MLP learning IV surface residuals on top of SABR.

    The network is intentionally modest in size — large enough to
    capture smile/skew dynamics, small enough to avoid overfitting
    on limited option chain data.
    """

    def __init__(self, input_dim: int = 5, hidden: int = 128, dropout: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(),

            nn.Linear(hidden // 2, 64),
            nn.ReLU(),

            nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ─── Full Hybrid Model ────────────────────────────────────────────────────────

class NeuralVolSurface:
    """
    Hybrid SABR + Neural residual volatility surface model.

    Usage:
        model = NeuralVolSurface()
        model.fit(sabr_params, F, strikes, expiries, market_vols)
        surface = model.predict(sabr_params, F, strikes, expiries)
    """

    def __init__(self, hidden: int = 128, lr: float = 5e-4):
        self.hidden = hidden
        self.lr = lr
        self.net = VolResidualNet(input_dim=5, hidden=hidden)
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std:  Optional[np.ndarray] = None
        self.train_losses: list = []
        self.val_losses:   list = []

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _normalise(self, X: np.ndarray) -> np.ndarray:
        if self.scaler_mean is None:
            self.scaler_mean = X.mean(axis=0)
            self.scaler_std  = X.std(axis=0) + 1e-8
        return (X - self.scaler_mean) / self.scaler_std

    def _sabr_surface_flat(
        self,
        params: SABRParams,
        F: float,
        strikes: np.ndarray,
        expiries: np.ndarray,
    ) -> np.ndarray:
        """Return flattened SABR predictions matching feature order."""
        preds = []
        for T in expiries:
            for K in strikes:
                preds.append(sabr_implied_vol(F, K, T, params))
        return np.array(preds, dtype=np.float32)

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        sabr_params: SABRParams,
        F: float,
        strikes: np.ndarray,
        expiries: np.ndarray,
        market_vols: np.ndarray,    # shape (len(expiries), len(strikes))
        epochs: int = 200,
        batch_size: int = 64,
        val_split: float = 0.15,
        verbose: bool = True,
    ) -> "NeuralVolSurface":
        """
        Train the residual network.

        The target is  y = market_IV - SABR_IV  (the error the network
        must learn to correct).
        """
        # Build features and compute SABR baseline
        X = build_features(strikes, expiries, F)
        sabr_flat = self._sabr_surface_flat(sabr_params, F, strikes, expiries)
        y = market_vols.flatten().astype(np.float32) - sabr_flat   # residuals

        # Normalise features
        X_norm = self._normalise(X).astype(np.float32)

        # Train / val split
        n = len(X_norm)
        n_val = max(1, int(n * val_split))
        idx = np.random.permutation(n)
        val_idx, train_idx = idx[:n_val], idx[n_val:]

        X_tr, y_tr = X_norm[train_idx], y[train_idx]
        X_va, y_va = X_norm[val_idx],   y[val_idx]

        ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        ds_va = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
        dl_va = DataLoader(ds_va, batch_size=len(ds_va))

        optimiser = optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
        loss_fn   = nn.HuberLoss(delta=0.005)   # robust to outlier strikes

        self.net.train()
        for epoch in range(1, epochs + 1):
            ep_loss = 0.0
            for Xb, yb in dl_tr:
                optimiser.zero_grad()
                pred = self.net(Xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
                ep_loss += loss.item() * len(Xb)
            scheduler.step()
            ep_loss /= len(dl_tr.dataset)

            # Validation
            self.net.eval()
            with torch.no_grad():
                Xv, yv = next(iter(dl_va))
                val_loss = loss_fn(self.net(Xv), yv).item()
            self.net.train()

            self.train_losses.append(ep_loss)
            self.val_losses.append(val_loss)

            if verbose and (epoch % 50 == 0 or epoch == 1):
                print(f"  Epoch {epoch:>3d}/{epochs}  "
                      f"train={ep_loss*100:.3f}%  val={val_loss*100:.3f}%")

        return self

    def predict(
        self,
        sabr_params: SABRParams,
        F: float,
        strikes: np.ndarray,
        expiries: np.ndarray,
    ) -> np.ndarray:
        """
        Predict full implied vol surface.

        Returns:
            surface: (len(expiries), len(strikes)) array of implied vols
        """
        X = build_features(strikes, expiries, F)
        X_norm = ((X - self.scaler_mean) / self.scaler_std).astype(np.float32)

        self.net.eval()
        with torch.no_grad():
            residuals = self.net(torch.from_numpy(X_norm)).numpy()

        sabr_flat = self._sabr_surface_flat(sabr_params, F, strikes, expiries)
        hybrid = sabr_flat + residuals
        # Hard floor at 0.5% IV
        hybrid = np.maximum(hybrid, 0.005)
        return hybrid.reshape(len(expiries), len(strikes))

    def rmse(
        self,
        sabr_params: SABRParams,
        F: float,
        strikes: np.ndarray,
        expiries: np.ndarray,
        market_vols: np.ndarray,
    ) -> float:
        """Root mean squared error vs. market vols (in vol points)."""
        pred = self.predict(sabr_params, F, strikes, expiries)
        return float(np.sqrt(np.mean((pred - market_vols) ** 2)))

    def save(self, path: str):
        torch.save({
            "state_dict":   self.net.state_dict(),
            "scaler_mean":  self.scaler_mean,
            "scaler_std":   self.scaler_std,
            "train_losses": self.train_losses,
            "val_losses":   self.val_losses,
        }, path)
        print(f"Model saved → {path}")

    def load(self, path: str) -> "NeuralVolSurface":
        ckpt = torch.load(path, map_location="cpu")
        self.net.load_state_dict(ckpt["state_dict"])
        self.scaler_mean  = ckpt["scaler_mean"]
        self.scaler_std   = ckpt["scaler_std"]
        self.train_losses = ckpt.get("train_losses", [])
        self.val_losses   = ckpt.get("val_losses",   [])
        self.net.eval()
        return self