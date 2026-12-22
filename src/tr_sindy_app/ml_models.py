"""Machine-learning model integrations for scientific flow analysis.

All torch-dependent models are imported lazily so the rest of the
application runs without PyTorch installed. Each public function probes
for torch and raises a clear, actionable error if it is missing.

Included:
    * PINN for Navier-Stokes residuals
    * Autoencoder-SINDy (latent-space sparse identification)
    * Fourier Neural Operator (FNO) - minimal 2D implementation
    * DeepONet - branch/trunk operator network
    * ConvLSTM spatiotemporal sequence model
    * Variational Autoencoder (VAE / beta-VAE) for flow manifolds
    * Ensemble uncertainty estimation
    * Monte-Carlo dropout uncertainty
    * GAN for flow-field synthesis (diffusion remains a stub)
    * GNN placeholder for mesh-structured data
    * Causal SINDy / Granger causality helpers
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import numpy as np

from ._logging import get_logger

log = get_logger(__name__)


_TORCH_THREADS_CONFIGURED = False


def _require_torch():
    global _TORCH_THREADS_CONFIGURED
    try:
        import torch
        import torch.nn as nn

        if not _TORCH_THREADS_CONFIGURED:
            _TORCH_THREADS_CONFIGURED = True
            # On many-core CPUs (16–32+ threads), PyTorch's default OpenMP
            # thread pool causes severe spinlock contention on small-batch
            # scientific MLPs/CNNs (up to 75x slowdown). Cap to <= 4 threads
            # unless the user explicitly configured OMP/TORCH_NUM_THREADS.
            if not os.environ.get("OMP_NUM_THREADS") and not os.environ.get("TORCH_NUM_THREADS"):
                try:
                    cur = torch.get_num_threads()
                    if cur > 4:
                        torch.set_num_threads(4)
                except Exception:
                    pass
        return torch, nn
    except Exception as exc:
        raise RuntimeError(
            "PyTorch is required for this feature. Install it with: pip install torch torchvision"
        ) from exc


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def gpu_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if available) PyTorch RNGs for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def set_reproducible(seed: int = 0, deterministic: bool = True) -> None:
    """Enable full reproducibility mode.

    Seeds all RNGs (Python, NumPy, PyTorch) and optionally enables
    deterministic algorithms in PyTorch (at the cost of performance).

    Parameters
    ----------
    seed : the random seed to use.
    deterministic : if True, enable ``torch.use_deterministic_algorithms``
        and set ``CUBLAS_WORKSPACE_CONFIG`` so CUDA ops are deterministic.
    """
    set_seed(seed)
    if not deterministic:
        return
    try:
        import torch

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:
        log.warning("could not enable deterministic mode: %s", e)


# =====================================================================
#  Physics-Informed Neural Network (Navier-Stokes residual)
# =====================================================================
def navier_stokes_residual(u, v, p, x, y, t, nu=1e-3, rho=1.0):
    """Compute the 2D incompressible Navier-Stokes residual using torch autograd.

    u, v, p must be torch tensors requiring grad. Returns dict of residuals:
        momentum_x, momentum_y, continuity.
    """
    torch, _nn = _require_torch()
    ones = torch.ones_like(u)
    u_x, u_y, u_t = torch.autograd.grad(u, (x, y, t), grad_outputs=ones, create_graph=True)
    v_x, v_y, v_t = torch.autograd.grad(v, (x, y, t), grad_outputs=ones, create_graph=True)
    p_x, p_y = torch.autograd.grad(p, (x, y), grad_outputs=ones, create_graph=True)
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=ones, create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=ones, create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, grad_outputs=ones, create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, grad_outputs=ones, create_graph=True)[0]
    adv_x, adv_y = u * u_x + v * u_y, u * v_x + v * v_y
    visc_x, visc_y = nu * (u_xx + u_yy), nu * (v_xx + v_yy)
    momentum_x = u_t + adv_x + p_x / rho - visc_x
    momentum_y = v_t + adv_y + p_y / rho - visc_y
    continuity = u_x + v_y

    def _rms(a):
        return torch.sqrt(torch.mean(a.detach() ** 2) + 1e-12)

    # Characteristic size of the terms each equation balances (detached), so
    # residuals can be expressed relative to them: 0 = balanced, ~1 = the
    # terms do not cancel at all. This keeps the physics weight meaningful
    # for any Reynolds number or time scale.
    scale_x = _rms(u_t) + _rms(adv_x) + _rms(p_x / rho) + _rms(visc_x)
    scale_y = _rms(v_t) + _rms(adv_y) + _rms(p_y / rho) + _rms(visc_y)
    scale_c = _rms(u_x) + _rms(v_y)
    return {
        "momentum_x": momentum_x,
        "momentum_y": momentum_y,
        "continuity": continuity,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "scale_c": scale_c,
    }


def _build_pinn_mlp(nn, torch, hidden, layers, n_fourier, sigma, seed=0):
    """MLP (x*, y*, t*) -> (u*, v*, p*) with a fixed Gaussian Fourier-feature
    input embedding (Tancik et al. 2020). The embedding lets a small tanh
    network represent the fine structure of real flow fields while staying
    infinitely differentiable for the Navier-Stokes residual."""

    class _PINNMLP(nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(int(seed))
            self.register_buffer("B", torch.randn(3, max(int(n_fourier), 0), generator=g) * float(sigma))
            in_dim = 3 + 2 * max(int(n_fourier), 0)
            mods = [nn.Linear(in_dim, hidden), nn.Tanh()]
            for _ in range(max(int(layers), 1) - 1):
                mods += [nn.Linear(hidden, hidden), nn.Tanh()]
            mods += [nn.Linear(hidden, 3)]
            self.mlp = nn.Sequential(*mods)
            for m in self.mlp:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, z):
            if self.B.shape[1] > 0:
                proj = 2.0 * math.pi * (z @ self.B)
                z = torch.cat([z, torch.sin(proj), torch.cos(proj)], dim=-1)
            return self.mlp(z)

    return _PINNMLP()


class PINNFlowNet:
    """Physics-informed neural network for 2D incompressible Navier-Stokes.

    Maps (x, y, t) -> (u, v, p) and is trained on optical-flow velocity data
    plus the Navier-Stokes momentum and continuity residuals.

    The problem is solved in non-dimensional form so the data and physics
    terms are balanced and the viscous term carries the correct weight:

        x* = x / L,  t* = t U / L,  u* = u / U,  p* = p / (rho U^2),
        Re = U L / nu,
        du*/dt* + (u*.grad) u* + grad p* - (1/Re) lap u* = 0,   div u* = 0.

    ``L`` is the larger physical side of the field of view, ``U`` the RMS
    measured speed. Public inputs stay normalised to [0, 1] (x / width,
    y / height, t / duration) and :meth:`predict` returns velocities in m/s
    and gauge pressure in Pa (for ``rho`` in kg/m^3), so callers never deal
    with the scaling. Collocation points for the PDE are re-sampled every
    step, independently of the data points.
    """

    def __init__(
        self,
        hidden=64,
        layers=4,
        nu=1.5e-5,
        lr=2e-3,
        device: Optional[str] = None,
        Lx=1.0,
        Ly=1.0,
        T_total=1.0,
        U_ref=0.0,
        rho=1.2,
        n_fourier=32,
        sigma=1.0,
        seed=0,
    ):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.nu = float(nu)
        self.lr = float(lr)
        self.rho = float(rho)
        self.n_fourier = int(n_fourier)
        self.sigma = float(sigma)
        self.seed = int(seed)
        self.Lx = float(Lx)
        self.Ly = float(Ly)
        self.T_total = float(T_total)
        self.U_ref = float(U_ref)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.seed)
        self.net = _build_pinn_mlp(nn, torch, self.hidden, self.layers, self.n_fourier, self.sigma, self.seed).to(
            self.device
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.last_losses: dict = {}

    # ---- scaling --------------------------------------------------------
    def set_scales(self, Lx: float, Ly: float, T_total: float, U_ref: Optional[float] = None) -> None:
        """Physical width/height of the field (m), duration (s), reference speed (m/s)."""
        self.Lx = max(float(Lx), 1e-9)
        self.Ly = max(float(Ly), 1e-9)
        self.T_total = max(float(T_total), 1e-9)
        if U_ref is not None:
            self.U_ref = float(U_ref)

    @property
    def L_ref(self) -> float:
        return max(self.Lx, self.Ly, 1e-9)

    @property
    def U(self) -> float:
        return self.U_ref if self.U_ref > 0 else 1.0

    @property
    def reynolds(self) -> float:
        return self.U * self.L_ref / max(self.nu, 1e-12)

    def _extent(self):
        """Non-dimensional extent of the domain along x*, y*, t*."""
        L = self.L_ref
        return self.Lx / L, self.Ly / L, max(self.T_total * self.U / L, 1e-6)

    def _to_nd(self, x, y, t):
        ex, ey, et = self._extent()
        return x * ex, y * ey, t * et

    def _net(self, xs, ys, ts):
        torch = self.torch
        ex, ey, et = self._extent()
        z = torch.cat([2.0 * xs / ex - 1.0, 2.0 * ys / ey - 1.0, 2.0 * ts / et - 1.0], dim=-1)
        out = self.net(z)
        return out[..., 0:1], out[..., 1:2], out[..., 2:3]

    def forward(self, x, y, t):
        """Normalised inputs (N, 1) in [0, 1] -> non-dimensional (u*, v*, p*)."""
        xs, ys, ts = self._to_nd(x, y, t)
        return self._net(xs, ys, ts)

    # ---- training -------------------------------------------------------
    def _loss(self, xd, yd, td, ud, vd, xc, yc, tc, lambda_data, lambda_pde):
        torch = self.torch
        terms = {}
        loss = torch.zeros((), device=self.device)
        if ud is not None and lambda_data > 0:
            u, v, _ = self.forward(xd, yd, td)
            l_data = torch.mean((u - ud / self.U) ** 2) + torch.mean((v - vd / self.U) ** 2)
            loss = loss + lambda_data * l_data
            terms["data"] = float(l_data.detach())
        if lambda_pde > 0:
            xs, ys, ts = self._to_nd(xc, yc, tc)
            xs = xs.detach().requires_grad_(True)
            ys = ys.detach().requires_grad_(True)
            ts = ts.detach().requires_grad_(True)
            u, v, p = self._net(xs, ys, ts)
            res = navier_stokes_residual(u, v, p, xs, ys, ts, nu=1.0 / self.reynolds, rho=1.0)
            # Relative residuals (see navier_stokes_residual).
            l_mom = torch.mean((res["momentum_x"] / res["scale_x"]) ** 2) + torch.mean(
                (res["momentum_y"] / res["scale_y"]) ** 2
            )
            l_div = torch.mean((res["continuity"] / res["scale_c"]) ** 2)
            loss = loss + lambda_pde * (l_mom + l_div)
            terms["momentum"] = float(l_mom.detach())
            terms["continuity"] = float(l_div.detach())
        terms["total"] = float(loss.detach())
        return loss, terms

    def train_step(self, x, y, t, u_data=None, v_data=None, lambda_data=1.0, lambda_pde=0.1, n_colloc=512):
        """One optimiser step on the given data batch plus fresh collocation points."""
        torch = self.torch
        g = torch.rand(int(n_colloc), 3, device=self.device)
        loss, terms = self._loss(
            x, y, t, u_data, v_data, g[:, 0:1], g[:, 1:2], g[:, 2:3], lambda_data, lambda_pde
        )
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        self.last_losses = terms
        return terms["total"]

    def fit(
        self,
        x,
        y,
        t,
        u_data,
        v_data,
        steps=1500,
        lambda_data=1.0,
        lambda_pde=0.1,
        log_every=None,
        callback=None,
        batch_size=1024,
        n_colloc=512,
    ):
        """Train with mini-batched data, re-sampled collocation points and a
        cosine-decayed learning rate. ``x, y, t`` are (N, 1) tensors in [0, 1];
        ``u_data, v_data`` are velocities in m/s. Returns the loss history."""
        torch = self.torch
        dev = self.device
        x, y, t = (a.to(dev).reshape(-1, 1).float() for a in (x, y, t))
        u_data = u_data.to(dev).reshape(-1, 1).float()
        v_data = v_data.to(dev).reshape(-1, 1).float()
        if self.U_ref <= 0:
            self.U_ref = float(torch.sqrt(torch.mean(u_data ** 2 + v_data ** 2)).clamp_min(1e-6))
        n = x.shape[0]
        steps = max(int(steps), 1)
        bs = int(min(max(batch_size, 1), n))
        for gparam in self.opt.param_groups:
            gparam["lr"] = self.lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=steps, eta_min=self.lr * 0.05)
        every = int(log_every) if log_every else max(1, steps // 200)
        history = []
        components = []
        # Curriculum: fit the data first, then ramp the physics in. With the
        # PDE term active from step 0 the randomly initialised network has
        # residuals orders of magnitude above the data loss, and training
        # falls into the trivial constant solution (which satisfies N-S).
        warm, ramp = int(0.2 * steps), max(1, int(0.3 * steps))
        for step in range(steps):
            idx = torch.randint(0, n, (bs,), device=dev)
            lam = lambda_pde * min(1.0, max(0.0, (step - warm) / ramp))
            loss = self.train_step(
                x[idx], y[idx], t[idx], u_data[idx], v_data[idx],
                lambda_data=lambda_data, lambda_pde=lam, n_colloc=n_colloc,
            )
            sched.step()
            if not math.isfinite(loss):
                raise RuntimeError("PINN training diverged (non-finite loss); lower the learning rate.")
            if step % every == 0 or step == steps - 1:
                history.append(loss)
                components.append(dict(self.last_losses))
                if callback is not None:
                    callback(step + 1, steps, loss)
        return {
            "final_loss": history[-1] if history else 0.0,
            "loss_history": history,
            "components": components,
            "reynolds": self.reynolds,
        }

    # ---- inference ------------------------------------------------------
    def predict(self, x, y, t):
        """Normalised inputs -> (u [m/s], v [m/s], p [Pa]) as numpy arrays."""
        torch = self.torch
        dev = self.device
        with torch.no_grad():
            u, v, p = self.forward(
                x.to(dev).reshape(-1, 1).float(), y.to(dev).reshape(-1, 1).float(), t.to(dev).reshape(-1, 1).float()
            )
        U = self.U
        return (
            (u * U).cpu().numpy(),
            (v * U).cpu().numpy(),
            (p * self.rho * U * U).cpu().numpy(),
        )

    def pde_residual_rms(self, n_points=4096):
        """Relative RMS momentum and continuity residuals at random points
        (residual / size of the balanced terms: 0 = exact, ~1 = no balance)."""
        torch = self.torch
        g = torch.rand(int(n_points), 3, device=self.device)
        _, terms = self._loss(None, None, None, None, None, g[:, 0:1], g[:, 1:2], g[:, 2:3], 0.0, 1.0)
        return {
            "momentum_rms": math.sqrt(max(terms.get("momentum", 0.0), 0.0) / 2.0),
            "continuity_rms": math.sqrt(max(terms.get("continuity", 0.0), 0.0)),
        }

    def export_examples(self):
        t = self.torch
        return {"net": t.rand(1, 3, device=self.device) * 2.0 - 1.0}


# =====================================================================
#  Autoencoder-SINDy (latent sparse identification)
# =====================================================================
class AutoencoderSINDy:
    """Encoder -> SINDy in latent space -> decoder (Champion et al. style).

    Trains a dense autoencoder on velocity-field snapshots jointly with a
    learnable sparse dynamics model ``z_dot = Theta(z) @ Xi`` over a
    polynomial candidate library. After training, STLSQ produces the final
    sparse coefficients, which drive ``predict_trajectory``.
    """

    def __init__(
        self,
        latent_dim=4,
        hidden=32,
        lr=1e-3,
        epochs=50,
        threshold=0.05,
        poly_order=2,
        device: Optional[str] = None,
    ):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.threshold = threshold
        self.poly_order = poly_order
        self.dt = 1.0
        self.frame_stride = 1
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.enc = None
        self.dec = None
        self.sindy_coef = None  # (n_library, latent_dim) after fit()
        self._dim = None
        self._x_mean = None
        self._x_std = None

    def n_library(self) -> int:
        d = self.latent_dim
        n = 1 + d
        if self.poly_order >= 2:
            n += d * (d + 1) // 2
        return n

    def library_names(self) -> list[str]:
        d = self.latent_dim
        names = ["1"] + [f"z{i}" for i in range(d)]
        if self.poly_order >= 2:
            names += [f"z{i}*z{j}" for i in range(d) for j in range(i, d)]
        return names

    def _theta_torch(self, z):
        t = self.torch
        cols = [t.ones_like(z[..., :1]), z]
        if self.poly_order >= 2:
            d = self.latent_dim
            cols += [z[..., i : i + 1] * z[..., j : j + 1] for i in range(d) for j in range(i, d)]
        return t.cat(cols, dim=-1)

    def _theta_np(self, z: np.ndarray) -> np.ndarray:
        cols = [np.ones((z.shape[0], 1), z.dtype), z]
        if self.poly_order >= 2:
            d = self.latent_dim
            cols += [z[:, i : i + 1] * z[:, j : j + 1] for i in range(d) for j in range(i, d)]
        return np.concatenate(cols, axis=1)

    def _build(self, h, w):
        nn = self.nn
        t = self.torch
        self._dim = h * w * 2
        self.enc = nn.Sequential(
            nn.Linear(h * w * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, self.latent_dim),
        ).to(self.device)
        self.dec = nn.Sequential(
            nn.Linear(self.latent_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, h * w * 2),
        ).to(self.device)
        self.xi = t.nn.Parameter(
            0.01 * t.randn(self.n_library(), self.latent_dim, device=self.device)
        )
        self.opt = t.optim.Adam(
            list(self.enc.parameters()) + list(self.dec.parameters()) + [self.xi], lr=self.lr
        )

    def export_examples(self):
        t = self.torch
        ex = {"dec": t.randn(1, self.latent_dim, device=self.device)}
        if self._dim:
            ex["enc"] = t.randn(1, self._dim, device=self.device)
        return ex

    def fit(self, snapshots, dt=1.0, callback=None):
        """snapshots: (T, H, W, 2) velocity field stack."""
        t = self.torch
        T, h, w, _ = snapshots.shape
        self.dt = float(dt)
        self._build(h, w)
        flat = np.asarray(snapshots, np.float32).reshape(T, -1)
        self._x_mean = flat.mean(axis=0)
        self._x_std = float(flat.std()) + 1e-8
        X = t.tensor((flat - self._x_mean) / self._x_std, dtype=t.float32, device=self.device)
        loss_history = []
        # ``epochs`` counts full-batch optimiser steps (the snapshot stack is
        # small); a cosine schedule settles the decoder so it does not leave
        # pixel noise in the reconstructions.
        sched = t.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=max(int(self.epochs), 1), eta_min=self.lr * 0.05)
        every = max(1, int(self.epochs) // 200)
        for ep in range(self.epochs):
            z = self.enc(X)
            x_hat = self.dec(z)
            recon_loss = t.mean((x_hat - X) ** 2)
            # latent time derivative (finite differences) vs SINDy model
            z_dot_fd = (z[1:] - z[:-1]) / self.dt
            z_dot_model = self._theta_torch(z[:-1]) @ self.xi
            sindy_loss = t.mean((z_dot_model - z_dot_fd) ** 2)
            # decode a forward Euler step of the *learned* dynamics
            x_pred = self.dec(z[:-1] + self.dt * z_dot_model)
            pred_loss = t.mean((x_pred - X[1:]) ** 2)
            l1 = t.mean(t.abs(self.xi))
            # Latent derivatives are scaled by dt so the SINDy and prediction
            # terms stay O(1) whatever the frame rate.
            loss = recon_loss + 0.05 * sindy_loss * self.dt**2 + 0.1 * pred_loss + 1e-4 * l1
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            sched.step()
            if ep % every == 0 or ep == self.epochs - 1:
                loss_history.append(float(loss.detach().cpu()))
                if callback is not None:
                    callback(ep + 1, self.epochs, loss_history[-1])
        # final sparse identification on the learned latent trajectory
        with t.no_grad():
            z = self.enc(X).cpu().numpy()
        z_dot = (z[1:] - z[:-1]) / self.dt
        self.sindy_coef = self._stlsq(self._theta_np(z[:-1]), z_dot, threshold=self.threshold)
        return {"recon_loss": float(recon_loss.detach().cpu()), "loss_history": loss_history}

    def _stlsq(self, Theta, Zdot, threshold=0.05):
        """Simple thresholded least squares (STLSQ) on numpy arrays."""
        coef, _ = np.linalg.lstsq(Theta, Zdot, rcond=None)[:2]
        for _ in range(10):
            small = np.abs(coef) < threshold
            coef[small] = 0
            for j in range(coef.shape[1]):
                big = ~small[:, j]
                if np.any(big):
                    coef[big, j], _ = np.linalg.lstsq(Theta[:, big], Zdot[:, j], rcond=None)[:2]
        return coef

    def predict_trajectory(self, n_steps, x0: Optional[np.ndarray] = None):
        """Integrate the identified latent dynamics and decode each step.

        x0 : optional (H, W, 2) starting snapshot; it is encoded to seed the
            latent state. Without it the trajectory starts at the origin.
        Returns (n_steps, H*W*2) denormalised snapshots.
        """
        if self.sindy_coef is None:
            raise RuntimeError("Call fit() before predict_trajectory().")
        t = self.torch
        with t.no_grad():
            if x0 is not None:
                xn = (np.asarray(x0, np.float32).reshape(1, -1) - self._x_mean) / self._x_std
                z = self.enc(t.tensor(xn, dtype=t.float32, device=self.device)).cpu().numpy()[0]
            else:
                z = np.zeros(self.latent_dim, np.float32)
            traj = []
            z = z.astype(np.float64)

            def _rhs(zv: np.ndarray) -> np.ndarray:
                th = self._theta_np(zv[None].astype(np.float64))
                return np.asarray((th @ self.sindy_coef)[0], dtype=np.float64)

            for _ in range(n_steps):
                z_clamped = np.clip(np.nan_to_num(z, nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
                xr = (
                    self.dec(t.tensor(z_clamped[None], dtype=t.float32, device=self.device))
                    .cpu()
                    .numpy()[0]
                )
                traj.append(xr * self._x_std + self._x_mean)
                # 4th-order Runge-Kutta step with safe latent clamping
                k1 = _rhs(z_clamped)
                k2 = _rhs(np.clip(z_clamped + 0.5 * self.dt * k1, -50.0, 50.0))
                k3 = _rhs(np.clip(z_clamped + 0.5 * self.dt * k2, -50.0, 50.0))
                k4 = _rhs(np.clip(z_clamped + self.dt * k3, -50.0, 50.0))
                z = np.clip(z_clamped + (self.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), -50.0, 50.0)
        return np.stack(traj)


# =====================================================================
#  Fourier Neural Operator (minimal 2D)
# =====================================================================
class FNO2D:
    """Minimal 2D Fourier Neural Operator for learning solution operators.

    Lifts the input channels, applies several spectral-conv blocks (FFT ->
    linear weight on low modes -> inverse FFT), then projects back.
    """

    def __init__(self, modes=12, width=32, n_layers=4, lr=1e-3, device: Optional[str] = None):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.modes = modes
        self.width = width
        self.n_layers = n_layers
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = None
        self._in_ch = self._h = self._w = None
        self._scale = 1.0
        self.frame_stride = 1

    def _build(self, in_ch, out_ch):
        t, nn = self.torch, self.nn

        class SpectralConv2d(nn.Module):
            def __init__(self, in_ch, out_ch, modes):
                super().__init__()
                self.modes = modes
                scale = 1 / (in_ch * out_ch)
                # separate weights for the positive- and negative-frequency
                # blocks along the (full-FFT) height axis
                self.w_pos = nn.Parameter(
                    scale * t.rand(in_ch, out_ch, modes, modes, dtype=t.cfloat)
                )
                self.w_neg = nn.Parameter(
                    scale * t.rand(in_ch, out_ch, modes, modes, dtype=t.cfloat)
                )

            def forward(self, x):
                b, c, h, w = x.shape
                ft = t.fft.rfft2(x)
                mw = min(self.modes, ft.shape[-1])
                mh_pos = min(self.modes, (h + 1) // 2)
                mh_neg = min(self.modes, h - mh_pos)
                out_ft = t.zeros(
                    b, self.w_pos.shape[1], h, ft.shape[-1], dtype=t.cfloat, device=x.device
                )
                out_ft[:, :, :mh_pos, :mw] = t.einsum(
                    "bixy,ioxy->boxy", ft[:, :, :mh_pos, :mw], self.w_pos[:, :, :mh_pos, :mw]
                )
                if mh_neg > 0:
                    out_ft[:, :, -mh_neg:, :mw] = t.einsum(
                        "bixy,ioxy->boxy", ft[:, :, -mh_neg:, :mw], self.w_neg[:, :, :mh_neg, :mw]
                    )
                return t.fft.irfft2(out_ft, s=(h, w))

        modes, width, n_layers = self.modes, self.width, self.n_layers

        class FNONet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lift = nn.Conv2d(in_ch, width, 1)
                self.spectral = nn.ModuleList(
                    [SpectralConv2d(width, width, modes) for _ in range(n_layers)]
                )
                self.pointwise = nn.ModuleList(
                    [nn.Conv2d(width, width, 1) for _ in range(n_layers)]
                )
                self.act = nn.GELU()
                self.proj = nn.Conv2d(width, out_ch, 1)

            def forward(self, x):
                x = self.lift(x)
                last = len(self.spectral) - 1
                for i, (sp, pw) in enumerate(zip(self.spectral, self.pointwise)):
                    y = sp(x) + pw(x)
                    x = self.act(y) if i < last else y
                return self.proj(x)

        self.net = FNONet().to(self.device)
        self.opt = t.optim.Adam(self.net.parameters(), lr=self.lr)

    def export_examples(self):
        t = self.torch
        if self._in_ch:
            return {"net": t.randn(1, self._in_ch, self._h, self._w, device=self.device)}
        return {}

    def fit(self, X, Y, epochs=20, batch_size=8, val_frac=0.2, callback=None):
        t = self.torch
        X = np.asarray(X, np.float32)
        Y = np.asarray(Y, np.float32)
        self._scale = float(X.std()) + 1e-8
        self._in_ch, self._h, self._w = X.shape[1], X.shape[2], X.shape[3]
        if self.net is None:
            self._build(X.shape[1], Y.shape[1])
        n = X.shape[0]
        n_val = int(n * val_frac) if n >= 5 else 0
        perm = np.random.permutation(n)
        tr_idx, va_idx = perm[n_val:], perm[:n_val]
        Xt = t.tensor(X / self._scale, dtype=t.float32, device=self.device)
        Yt = t.tensor(Y / self._scale, dtype=t.float32, device=self.device)
        loss_history, val_history = [], []
        val_loss = None
        for ep in range(epochs):
            ep_perm = tr_idx[np.random.permutation(len(tr_idx))]
            ep_losses = []
            for b0 in range(0, len(ep_perm), batch_size):
                sel = ep_perm[b0 : b0 + batch_size]
                pred = self.net(Xt[sel])
                loss = t.mean((pred - Yt[sel]) ** 2)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                ep_losses.append(float(loss.detach().cpu()))
            loss_history.append(float(np.mean(ep_losses)))
            if n_val:
                with t.no_grad():
                    val_loss = float(t.mean((self.net(Xt[va_idx]) - Yt[va_idx]) ** 2).cpu())
                val_history.append(val_loss)
            if callback is not None:
                callback(ep, epochs, loss_history[-1])
        return {
            "loss": loss_history[-1],
            "loss_history": loss_history,
            "val_loss": val_loss,
            "val_history": val_history,
        }

    def predict(self, X, batch_size=8):
        t = self.torch
        X = np.asarray(X, np.float32) / self._scale
        outs = []
        with t.no_grad():
            for b0 in range(0, X.shape[0], batch_size):
                xb = t.tensor(X[b0 : b0 + batch_size], dtype=t.float32, device=self.device)
                outs.append(self.net(xb).cpu().numpy())
        return np.concatenate(outs, axis=0) * self._scale


# =====================================================================
#  DeepONet (branch + trunk)
# =====================================================================
class DeepONet:
    """Branch-trunk operator network. Branch encodes the input function
    evaluated at sensors; trunk encodes the query coordinates. Supports
    ``out_dim`` outputs (e.g. 2 for a (u, v) velocity field)."""

    def __init__(
        self,
        n_sensors=100,
        trunk_in=2,
        hidden=64,
        out_dim=1,
        lr=1e-3,
        device: Optional[str] = None,
        n_fourier=0,
        sigma=1.0,
        sensor_components=1,
    ):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_sensors = n_sensors
        self.out_dim = out_dim
        self.trunk_in = trunk_in
        self.n_fourier = int(n_fourier)
        self.sigma = float(sigma)
        # Sensor values per location in the branch input (1 = u only, 2 = u and v).
        self.sensor_components = int(sensor_components)
        self._trunk_in = trunk_in
        self._hidden = hidden
        self.branch = nn.Sequential(
            nn.Linear(n_sensors, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden * out_dim),
        ).to(self.device)
        trunk_mods = []
        t_in = trunk_in
        if self.n_fourier > 0:
            # Fourier features on the query coordinates let the trunk resolve
            # fine flow structure instead of only a smooth mean field.
            class _Fourier(nn.Module):
                def __init__(self, d, m, sig):
                    super().__init__()
                    g = torch.Generator().manual_seed(0)
                    self.register_buffer("B", torch.randn(d, m, generator=g) * sig)

                def forward(self, y):
                    proj = 2.0 * math.pi * (y @ self.B)
                    return torch.cat([y, torch.sin(proj), torch.cos(proj)], dim=-1)

            trunk_mods.append(_Fourier(trunk_in, self.n_fourier, self.sigma))
            t_in = trunk_in + 2 * self.n_fourier
        self.trunk = nn.Sequential(
            *trunk_mods,
            nn.Linear(t_in, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
        ).to(self.device)
        self.bias = torch.nn.Parameter(torch.zeros(out_dim, device=self.device))
        self.opt = torch.optim.Adam(
            list(self.branch.parameters()) + list(self.trunk.parameters()) + [self.bias], lr=lr
        )
        self._u_scale = 1.0
        self._s_scale = 1.0

    def export_examples(self):
        t = self.torch
        return {
            "branch": t.randn(1, self.n_sensors, device=self.device),
            "trunk": t.randn(1, self._trunk_in, device=self.device),
        }

    def _combine(self, b, k):
        # b: (N, hidden*out_dim) -> (N, out_dim, hidden); k: (N, hidden)
        t = self.torch
        b = b.reshape(b.shape[0], self.out_dim, self._hidden)
        return t.einsum("noh,nh->no", b, k) + self.bias

    def fit(self, U_sensors, Y_query, S_target, epochs=50, batch_size=4096, callback=None):
        t = self.torch
        U_sensors = np.asarray(U_sensors, np.float32)
        S_target = np.asarray(S_target, np.float32)
        self._u_scale = float(np.abs(U_sensors).std()) + 1e-8
        self._s_scale = float(np.abs(S_target).std()) + 1e-8
        U = t.tensor(U_sensors / self._u_scale, dtype=t.float32, device=self.device)
        Y = t.tensor(Y_query, dtype=t.float32, device=self.device)
        S = t.tensor(S_target / self._s_scale, dtype=t.float32, device=self.device)
        n = U.shape[0]
        loss_history = []
        n_batches = max(1, int(np.ceil(n / max(batch_size, 1))))
        sched = t.optim.lr_scheduler.CosineAnnealingLR(
            self.opt, T_max=max(1, epochs * n_batches), eta_min=self.opt.param_groups[0]["lr"] * 0.05
        )
        for ep in range(epochs):
            perm = np.random.permutation(n)
            ep_losses = []
            for b0 in range(0, n, batch_size):
                sel = perm[b0 : b0 + batch_size]
                pred = self._combine(self.branch(U[sel]), self.trunk(Y[sel]))
                loss = t.mean((pred - S[sel]) ** 2)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                sched.step()
                ep_losses.append(float(loss.detach().cpu()))
            loss_history.append(float(np.mean(ep_losses)))
            if callback is not None:
                callback(ep, epochs, loss_history[-1])
        return {"loss": loss_history[-1], "loss_history": loss_history}

    def predict(self, U_sensors, Y_query, batch_size=8192):
        t = self.torch
        U_sensors = np.asarray(U_sensors, np.float32) / self._u_scale
        Y_query = np.asarray(Y_query, np.float32)
        outs = []
        with t.no_grad():
            for b0 in range(0, U_sensors.shape[0], batch_size):
                b = self.branch(
                    t.tensor(U_sensors[b0 : b0 + batch_size], dtype=t.float32, device=self.device)
                )
                k = self.trunk(
                    t.tensor(Y_query[b0 : b0 + batch_size], dtype=t.float32, device=self.device)
                )
                outs.append(self._combine(b, k).cpu().numpy())
        return np.concatenate(outs, axis=0) * self._s_scale


# =====================================================================
#  ConvLSTM spatiotemporal model
# =====================================================================
class ConvLSTMSeq:
    """A single-layer ConvLSTM for spatiotemporal velocity-field prediction.

    The cell is unrolled over the time axis (truncated BPTT) so the hidden
    state genuinely carries temporal context; after feeding frame ``t`` the
    output head predicts frame ``t + horizon``.
    """

    def __init__(
        self, in_ch=2, hidden=16, kernel=5, lr=1e-3, epochs=20, device: Optional[str] = None
    ):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.in_ch = in_ch
        self.hidden = hidden
        self.kernel = kernel
        self.lr = lr
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cell = None
        self.conv_out = None
        self._h = self._w = None
        self._scale = 1.0
        # Predict the change from the current frame (x_{t+h} = x_t + delta):
        # the model starts from persistence and learns the evolution.
        self.residual = True
        self.frame_stride = 1

    def _build(self, h, w):
        t, nn = self.torch, self.nn

        class ConvLSTMCell(nn.Module):
            def __init__(self, in_ch, hid, k):
                super().__init__()
                pad = k // 2
                self.conv = nn.Conv2d(in_ch + hid, 4 * hid, k, padding=pad)

            def forward(self, x, h, c):
                combined = t.cat([x, h], dim=1)
                cc = self.conv(combined)
                i, f, o, g = t.chunk(cc, 4, dim=1)
                i = t.sigmoid(i)
                f = t.sigmoid(f)
                o = t.sigmoid(o)
                g = t.tanh(g)
                c_new = f * c + i * g
                h_new = o * t.tanh(c_new)
                return h_new, c_new

        self.cell = ConvLSTMCell(self.in_ch, self.hidden, self.kernel).to(self.device)
        self.conv_out = nn.Conv2d(self.hidden, 2, 1).to(self.device)
        self.opt = t.optim.Adam(
            list(self.cell.parameters()) + list(self.conv_out.parameters()), lr=self.lr
        )

    def export_examples(self):
        t = self.torch
        if not self._h:
            return {}
        return {
            "cell": (
                t.randn(1, self.in_ch, self._h, self._w, device=self.device),
                t.randn(1, self.hidden, self._h, self._w, device=self.device),
                t.randn(1, self.hidden, self._h, self._w, device=self.device),
            ),
            "conv_out": t.randn(1, self.hidden, self._h, self._w, device=self.device),
        }

    def _step_out(self, x_in, hst):
        out = self.conv_out(hst)
        return x_in + out if self.residual else out

    def fit(self, seq, horizon=1, tbptt=4, callback=None):
        """seq: (T, H, W, 2). Unrolls the cell over time; after seeing frame
        ``t`` the model is trained to predict frame ``t + horizon``.
        Gradients are truncated every ``tbptt`` steps."""
        t = self.torch
        seq = np.asarray(seq, np.float32)
        T, h, w, _ = seq.shape
        if T <= horizon:
            raise ValueError("sequence too short for the requested horizon")
        self._h, self._w = h, w
        self._scale = float(seq.std()) + 1e-8
        if self.cell is None:
            self._build(h, w)
        X = t.tensor(seq / self._scale, dtype=t.float32, device=self.device).permute(0, 3, 1, 2)
        n_steps = T - horizon
        loss_history = []
        for ep in range(self.epochs):
            hst = t.zeros(1, self.hidden, h, w, device=self.device)
            cst = t.zeros(1, self.hidden, h, w, device=self.device)
            self.opt.zero_grad()
            chunk_losses = []
            step_losses = []
            for i in range(n_steps):
                hst, cst = self.cell(X[i : i + 1], hst, cst)
                pred = self._step_out(X[i : i + 1], hst)
                loss_i = t.mean((pred - X[i + horizon : i + horizon + 1]) ** 2)
                chunk_losses.append(loss_i)
                step_losses.append(float(loss_i.detach().cpu()))
                if len(chunk_losses) == tbptt or i == n_steps - 1:
                    (t.stack(chunk_losses).mean()).backward()
                    self.opt.step()
                    self.opt.zero_grad()
                    hst = hst.detach()
                    cst = cst.detach()
                    chunk_losses = []
            loss_history.append(float(np.mean(step_losses)))
            if callback is not None:
                callback(ep, self.epochs, loss_history[-1])
        return {"loss": loss_history[-1], "loss_history": loss_history}

    def predict_sequence(self, seq, horizon=1):
        """Teacher-forced one-step-ahead predictions.

        Feeds the true frames of ``seq`` (T, H, W, 2) through the cell and
        returns (T - horizon, H, W, 2) where output ``i`` is the model's
        prediction of ``seq[i + horizon]``.
        """
        t = self.torch
        seq = np.asarray(seq, np.float32)
        T, h, w, _ = seq.shape
        X = t.tensor(seq / self._scale, dtype=t.float32, device=self.device).permute(0, 3, 1, 2)
        preds = []
        with t.no_grad():
            hst = t.zeros(1, self.hidden, h, w, device=self.device)
            cst = t.zeros(1, self.hidden, h, w, device=self.device)
            for i in range(T - horizon):
                hst, cst = self.cell(X[i : i + 1], hst, cst)
                preds.append(self._step_out(X[i : i + 1], hst)[0].permute(1, 2, 0).cpu().numpy())
        return np.stack(preds) * self._scale

    def predict(self, seq, n_steps=1):
        """Warm up on ``seq`` (T, H, W, 2) then forecast autoregressively.

        Each iteration advances ``horizon`` frames (the horizon used in
        ``fit``). Returns (n_steps, H, W, 2).
        """
        t = self.torch
        seq = np.asarray(seq, np.float32)
        T, h, w, _ = seq.shape
        X = t.tensor(seq / self._scale, dtype=t.float32, device=self.device).permute(0, 3, 1, 2)
        preds = []
        with t.no_grad():
            hst = t.zeros(1, self.hidden, h, w, device=self.device)
            cst = t.zeros(1, self.hidden, h, w, device=self.device)
            for i in range(T):
                hst, cst = self.cell(X[i : i + 1], hst, cst)
            x = self._step_out(X[T - 1 : T], hst)
            for _ in range(n_steps):
                preds.append(x[0].permute(1, 2, 0).cpu().numpy())
                hst, cst = self.cell(x, hst, cst)
                x = self._step_out(x, hst)
        return np.stack(preds) * self._scale


# =====================================================================
#  Variational Autoencoder (beta-VAE) for flow manifolds
# =====================================================================
class FlowVAE:
    """A dense VAE / beta-VAE for learning disentangled latent flow representations."""

    def __init__(
        self, latent_dim=8, hidden=128, beta=1.0, lr=1e-3, epochs=50, device: Optional[str] = None
    ):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.beta = beta
        self.lr = lr
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.enc = self.dec = self.opt = None
        self._dim = None
        self._x_mean = None
        self._x_std = 1.0

    def _build(self, dim):
        t, nn = self.torch, self.nn
        h = self.hidden
        self._dim = dim
        self.enc = nn.Sequential(
            nn.Linear(dim, h), nn.Tanh(), nn.Linear(h, 2 * self.latent_dim)
        ).to(self.device)
        self.dec = nn.Sequential(nn.Linear(self.latent_dim, h), nn.Tanh(), nn.Linear(h, dim)).to(
            self.device
        )
        self.opt = t.optim.Adam(
            list(self.enc.parameters()) + list(self.dec.parameters()), lr=self.lr
        )

    def export_examples(self):
        t = self.torch
        ex = {"dec": t.randn(1, self.latent_dim, device=self.device)}
        if self._dim:
            ex["enc"] = t.randn(1, self._dim, device=self.device)
        return ex

    def fit(self, snapshots, batch_size=32, callback=None):
        t = self.torch
        snapshots = np.asarray(snapshots, np.float32)
        n, dim = snapshots.shape
        self._build(dim)
        self._x_mean = snapshots.mean(axis=0)
        self._x_std = float(snapshots.std()) + 1e-8
        X = t.tensor((snapshots - self._x_mean) / self._x_std, dtype=t.float32, device=self.device)
        loss_history = []
        recon = kld = None
        warm = max(1, int(0.3 * self.epochs))
        for ep in range(self.epochs):
            perm = np.random.permutation(n)
            ep_losses = []
            # KL warm-up avoids posterior collapse early in training.
            beta_eff = self.beta * min(1.0, (ep + 1) / warm)
            for b0 in range(0, n, batch_size):
                xb = X[perm[b0 : b0 + batch_size]]
                pq = self.enc(xb)
                mu, logvar = pq[..., : self.latent_dim], pq[..., self.latent_dim :]
                logvar = logvar.clamp(-10.0, 10.0)
                std = t.exp(0.5 * logvar)
                z = mu + std * t.randn_like(std)
                xhat = self.dec(z)
                # Proper ELBO balance: the Gaussian log-likelihood sums over all
                # pixels and the KL sums over latent dims (per sample). The old
                # per-element means weighted the KL ~dim/latent times too
                # strongly, so the decoder collapsed to the mean field.
                recon = t.sum((xhat - xb) ** 2, dim=1).mean() / dim
                kld = (-0.5 * t.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean() / dim
                loss = recon + beta_eff * kld
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                ep_losses.append(float(loss.detach().cpu()))
            loss_history.append(float(np.mean(ep_losses)))
            if callback is not None:
                callback(ep, self.epochs, loss_history[-1])
        return {
            "recon": float(recon.detach().cpu()),
            "kld": float(kld.detach().cpu()),
            "loss_history": loss_history,
        }

    def reconstruct(self, snapshots) -> np.ndarray:
        """Deterministic reconstruction (decode the posterior mean)."""
        t = self.torch
        snapshots = np.asarray(snapshots, np.float32)
        xn = (snapshots - self._x_mean) / self._x_std
        with t.no_grad():
            pq = self.enc(t.tensor(xn, dtype=t.float32, device=self.device))
            mu = pq[..., : self.latent_dim]
            xhat = self.dec(mu).cpu().numpy()
        return xhat * self._x_std + self._x_mean

    def sample(self, n: int) -> np.ndarray:
        """Draw ``n`` samples from the prior and decode them."""
        t = self.torch
        with t.no_grad():
            z = t.randn(n, self.latent_dim, device=self.device)
            xhat = self.dec(z).cpu().numpy()
        return xhat * self._x_std + self._x_mean


# =====================================================================
#  Uncertainty quantification
# =====================================================================
def ensemble_uncertainty(predict_fns, X, n_models: int):
    """Mean & epistemic std across an ensemble of predictors.

    `predict_fns` is a list of callables f(X)->(N,2). Returns mean, std.
    """
    preds = np.stack([f(X) for f in predict_fns[:n_models]], axis=0)
    return preds.mean(axis=0), preds.std(axis=0)


def mc_dropout_uncertainty(model, X, n_passes: int = 20):
    """Monte-Carlo dropout uncertainty for a torch model with dropout layers.

    Only dropout modules are switched to train mode (BatchNorm etc. keep
    their eval behaviour), and the input is moved to the model's device.
    The model must contain ``nn.Dropout``-family layers for the returned
    std to be non-zero.
    """
    torch, nn = _require_torch()
    device = next(model.parameters()).device
    X = torch.tensor(np.asarray(X, np.float32), dtype=torch.float32, device=device)
    was_training = model.training
    model.eval()
    dropouts = [
        m
        for m in model.modules()
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d))
    ]
    if not dropouts:
        log.warning(
            "mc_dropout_uncertainty: model has no dropout layers; the returned std will be zero."
        )
    for m in dropouts:
        m.train()
    preds = []
    with torch.no_grad():
        for _ in range(n_passes):
            preds.append(model(X).cpu().numpy())
    model.train(was_training)
    preds = np.stack(preds, axis=0)
    return preds.mean(axis=0), preds.std(axis=0)


# =====================================================================
#  Generative stubs (GAN / diffusion)
# =====================================================================
class FlowGAN:
    """Minimal dense GAN for flow-field synthesis.

    The generator maps noise to a full flattened flow snapshot; the networks
    are built lazily from the data dimension on the first ``fit`` call.
    """

    def __init__(self, noise_dim=32, hidden=128, lr=2e-4, device: Optional[str] = None):
        torch, nn = _require_torch()
        self.torch = torch
        self.nn = nn
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.noise_dim = noise_dim
        self.data_dim = None
        self._hidden = hidden
        self._lr = lr
        self.G = self.D = self.optG = self.optD = None
        self._x_mean = None
        self._x_std = 1.0

    def _build(self, data_dim):
        t, nn = self.torch, self.nn
        hidden = self._hidden
        self.data_dim = data_dim
        self.G = nn.Sequential(
            nn.Linear(self.noise_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, data_dim),
        ).to(self.device)
        self.D = nn.Sequential(
            nn.Linear(data_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
        ).to(self.device)
        self.optG = t.optim.Adam(self.G.parameters(), lr=self._lr, betas=(0.5, 0.999))
        self.optD = t.optim.Adam(self.D.parameters(), lr=self._lr, betas=(0.5, 0.999))
        self.bce = nn.BCEWithLogitsLoss()

    def export_examples(self):
        t = self.torch
        ex = {"G": t.randn(1, self.noise_dim, device=self.device)}
        if self.data_dim:
            ex["D"] = t.randn(1, self.data_dim, device=self.device)
        return ex

    def fit(self, real_samples, epochs=100, batch_size=32, callback=None):
        t = self.torch
        real_samples = np.asarray(real_samples, np.float32)
        n, dim = real_samples.shape
        if self.G is None:
            self._build(dim)
        self._x_mean = real_samples.mean(axis=0)
        self._x_std = float(real_samples.std()) + 1e-8
        real = t.tensor(
            (real_samples - self._x_mean) / self._x_std, dtype=t.float32, device=self.device
        )
        loss_history = []
        lossD = lossG = None
        for ep in range(epochs):
            perm = np.random.permutation(n)
            g_losses = []
            for b0 in range(0, n, batch_size):
                rb = real[perm[b0 : b0 + batch_size]]
                bsz = rb.shape[0]
                # discriminator
                z = t.randn(bsz, self.noise_dim, device=self.device)
                fake = self.G(z)
                d_real = self.D(rb)
                d_fake = self.D(fake.detach())
                lossD = self.bce(d_real, t.ones_like(d_real)) + self.bce(
                    d_fake, t.zeros_like(d_fake)
                )
                self.optD.zero_grad()
                lossD.backward()
                self.optD.step()
                # generator
                d_fake = self.D(fake)
                lossG = self.bce(d_fake, t.ones_like(d_fake))
                self.optG.zero_grad()
                lossG.backward()
                self.optG.step()
                g_losses.append(float(lossG.detach().cpu()))
            loss_history.append(float(np.mean(g_losses)))
            if callback is not None:
                callback(ep, epochs, loss_history[-1])
        return {
            "lossD": float(lossD.detach().cpu()),
            "lossG": float(lossG.detach().cpu()),
            "loss_history": loss_history,
        }

    def sample(self, n):
        """Generate ``n`` flow snapshots of shape (n, data_dim), denormalised."""
        if self.G is None:
            raise RuntimeError("Call fit() before sample().")
        t = self.torch
        with t.no_grad():
            z = t.randn(n, self.noise_dim, device=self.device)
            out = self.G(z).cpu().numpy()
        return out * self._x_std + self._x_mean


class DiffusionFlowStub:
    """Placeholder for a diffusion-model flow generator.

    A full score-based diffusion model is beyond a stub; this object
    documents the intended API and raises NotImplementedError on use.
    """

    def __init__(self, *args, **kwargs):
        _require_torch()

    def fit(self, *args, **kwargs):
        raise NotImplementedError(
            "Diffusion-model training is a stub; integrate a library such as "
            "`diffusers` or implement a score network."
        )

    def sample(self, *args, **kwargs):
        raise NotImplementedError("Diffusion sampling not implemented.")


# =====================================================================
#  Graph Neural Network placeholder
# =====================================================================
class GNNFlowStub:
    """Placeholder for graph-network flow learning on unstructured meshes.

    Real implementations should use `torch_geometric` or `dgl`. This stub
    documents the intended interface.
    """

    def __init__(self, *args, **kwargs):
        _require_torch()

    def fit(self, *args, **kwargs):
        raise NotImplementedError(
            "GNN training requires torch_geometric/dgl; integrate one of them."
        )


# =====================================================================
#  Causal discovery helpers
# =====================================================================
def granger_causality(x: np.ndarray, y: np.ndarray, max_lag: int = 5, return_pvalue: bool = False):
    """Granger-causality F-statistic of x -> y (univariate).

    Compares AR(max_lag) on y alone vs AR(max_lag) on y + x, both with an
    intercept. Returns the F statistic (larger = stronger causality), or a
    ``(F, p_value)`` tuple when ``return_pvalue`` is True.
    """
    # Remove linear trends first: Granger tests assume stationary series, and a
    # start-up transient (e.g. a plume accelerating) makes any two trending
    # series look causally linked.
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(y) >= 3:
        tt = np.arange(len(y), dtype=np.float64)
        x = x - np.polyval(np.polyfit(tt, x, 1), tt)
        y = y - np.polyval(np.polyfit(tt, y, 1), tt)
    n = len(y)
    n_obs = n - max_lag
    df_num = max_lag
    df_den = n_obs - (2 * max_lag + 1)
    if df_den <= 0:
        return (0.0, 1.0) if return_pvalue else 0.0
    # restricted model: y ~ 1 + y lags
    Y = y[max_lag:]
    ones = np.ones(n_obs)
    R = np.column_stack([ones] + [y[max_lag - k - 1 : n - k - 1] for k in range(max_lag)])
    b_r, *_ = np.linalg.lstsq(R, Y, rcond=None)
    resid_r = Y - R @ b_r
    rss_r = np.sum(resid_r**2)
    # unrestricted model: y ~ 1 + y lags + x lags
    U = np.column_stack([R] + [x[max_lag - k - 1 : n - k - 1] for k in range(max_lag)])
    b_u, *_ = np.linalg.lstsq(U, Y, rcond=None)
    resid_u = Y - U @ b_u
    rss_u = np.sum(resid_u**2)
    if rss_u <= 0:
        return (0.0, 1.0) if return_pvalue else 0.0
    f = float(((rss_r - rss_u) / df_num) / (rss_u / df_den))
    if not return_pvalue:
        return f
    try:
        from scipy import stats

        p = float(stats.f.sf(f, df_num, df_den))
    except Exception:
        p = float("nan")
    return f, p


def causal_sindy_summary(coef: np.ndarray, names: list[str]) -> dict:
    """Summarise which input terms causally drive each output from a
    SINDy coefficient matrix (outputs x terms)."""
    summary = {}
    for i in range(coef.shape[0]):
        drivers = [names[j] for j in range(coef.shape[1]) if abs(coef[i, j]) > 1e-6]
        summary[f"output_{i}"] = drivers
    return summary


# =====================================================================
#  Trained-model export (PyTorch checkpoint / TorchScript / ONNX)
# =====================================================================
EXPORT_FORMATS = ("pt", "torchscript", "onnx")


def _torch_submodules(model):
    """Return {attr_name: nn.Module} for every trainable torch sub-module held
    by a wrapper model (e.g. PINNFlowNet.net, DeepONet.branch/trunk).

    Loss criterions (e.g. nn.BCELoss) are excluded -- they carry no learned
    parameters and are not part of the exported model.
    """
    try:
        import torch.nn as nn
        from torch.nn.modules.loss import _Loss
    except Exception:
        return {}
    out = {}
    for name, val in vars(model).items():
        if isinstance(val, nn.Module) and not isinstance(val, _Loss):
            out[name] = val
    return out


def _model_config(model) -> dict:
    """Capture plain-scalar hyper-parameters that describe the model."""
    cfg = {}
    for name, val in vars(model).items():
        if name.startswith("_"):
            continue
        if isinstance(val, (bool, int, float, str)):
            cfg[name] = val
    return cfg


def export_model(model, path: str, formats=("pt",), metadata: Optional[dict] = None) -> dict:
    """Export a trained ML wrapper model to one or more formats.

    Parameters
    ----------
    model : a trained wrapper instance (PINNFlowNet, FNO2D, ...).
    path : base output path. The ``.pt`` checkpoint is written here; per-module
        TorchScript/ONNX files use sibling names like ``<base>.<module>.ts.pt``.
    formats : subset of {"pt", "torchscript", "onnx"}.
    metadata : optional dict embedded into the checkpoint.

    Returns a report dict mapping each requested format to its status.
    The ``.pt`` checkpoint always succeeds for torch models; TorchScript and
    ONNX are best-effort per sub-module and never raise (failures are recorded
    in the report). Models with no torch sub-modules fall back to a pickle.
    """
    formats = tuple(f for f in formats if f in EXPORT_FORMATS)
    if not formats:
        formats = ("pt",)
    report: dict = {}
    base, _ext = os.path.splitext(path)
    submods = _torch_submodules(model)

    # ---- models without torch modules: pickle fallback ----------------
    if not submods:
        import pickle

        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model_class": type(model).__name__,
                    "config": _model_config(model),
                    "object": model,
                    "metadata": metadata,
                },
                f,
            )
        report["pt"] = {"status": "pickled (no torch sub-modules)", "file": path}
        if "torchscript" in formats or "onnx" in formats:
            report["note"] = "TorchScript/ONNX unavailable: model has no torch modules."
        return report

    import torch

    for m in submods.values():
        try:
            m.eval()
        except Exception as e:
            log.debug("could not set eval mode on submodule: %s", e)

    examples = {}
    if hasattr(model, "export_examples"):
        try:
            examples = model.export_examples() or {}
        except Exception as e:
            log.warning("export_examples() failed: %s", e)
            report["examples_error"] = str(e)

    # ---- 1. native PyTorch checkpoint --------------------------------
    if "pt" in formats:
        ckpt = {
            "model_class": type(model).__name__,
            "config": _model_config(model),
            "state_dicts": {k: v.state_dict() for k, v in submods.items()},
            "module_reprs": {k: repr(v) for k, v in submods.items()},
        }
        for nm, val in vars(model).items():
            if isinstance(val, np.ndarray):
                ckpt.setdefault("arrays", {})[nm] = val
        # Every private scalar (normalisation scales such as _u_scale,
        # _s_scale, _scale, _x_std) so reloaded models reproduce the
        # trained model's output magnitudes exactly.
        ckpt["private"] = {
            k: v for k, v in vars(model).items() if k.startswith("_") and isinstance(v, (bool, int, float, str))
        }
        # Loose tensors / parameters held directly by the wrapper (e.g. the
        # DeepONet output bias, the AE-SINDy latent coefficients).
        ckpt["tensors"] = {
            k: v.detach().cpu().clone() for k, v in vars(model).items() if isinstance(v, torch.Tensor)
        }
        # Preserve private scalar hyperparams needed by lazy builders & normalizers
        for pkey in ("_hidden", "_dim", "_in_ch", "_out_ch", "_dt", "_x_mean", "_x_std"):
            if hasattr(model, pkey):
                pval = getattr(model, pkey)
                if isinstance(pval, (bool, int, float, str)):
                    ckpt["config"].setdefault(pkey.lstrip("_"), pval)
        if metadata:
            ckpt["metadata"] = metadata
        torch.save(ckpt, path)
        report["pt"] = {"status": "ok", "file": path}

    # ---- 2. TorchScript (script, then trace) -------------------------
    if "torchscript" in formats:
        ts = {}
        for name, mod in submods.items():
            out_path = f"{base}.{name}.ts.pt"
            try:
                scripted = torch.jit.script(mod)
                scripted.save(out_path)
                ts[name] = {"status": "scripted", "file": out_path}
                continue
            except Exception as e_script:
                ex = examples.get(name)
                if ex is not None:
                    try:
                        args = ex if isinstance(ex, tuple) else (ex,)
                        traced = torch.jit.trace(mod, args, check_trace=False)
                        traced.save(out_path)
                        ts[name] = {"status": "traced", "file": out_path}
                        continue
                    except Exception as e_trace:
                        ts[name] = {"status": f"failed: {e_trace}"}
                        continue
                ts[name] = {"status": f"failed: {e_script}"}
        report["torchscript"] = ts

    # ---- 3. ONNX -----------------------------------------------------
    if "onnx" in formats:
        onnx_rep = {}
        for name, mod in submods.items():
            ex = examples.get(name)
            if ex is None:
                onnx_rep[name] = {"status": "skipped: no example input"}
                continue
            out_path = f"{base}.{name}.onnx"
            args = ex if isinstance(ex, tuple) else (ex,)
            in_names = [f"input_{i}" for i in range(len(args))]
            try:
                # Prefer the legacy TorchScript-based exporter: it only needs the
                # `onnx` package (not `onnxscript`) and handles these simple,
                # scriptable modules reliably.
                try:
                    torch.onnx.export(
                        mod,
                        args,
                        out_path,
                        input_names=in_names,
                        output_names=["output"],
                        opset_version=17,
                        dynamo=False,
                    )
                except TypeError:
                    # Older torch without the `dynamo` kwarg.
                    torch.onnx.export(
                        mod,
                        args,
                        out_path,
                        input_names=in_names,
                        output_names=["output"],
                        opset_version=17,
                    )
                onnx_rep[name] = {"status": "ok", "file": out_path}
            except Exception as e:
                onnx_rep[name] = {"status": f"failed: {e}"}
        report["onnx"] = onnx_rep

    return report


_CLASS_TO_KEY = {
    "PINNFlowNet": "pinn",
    "AutoencoderSINDy": "ae_sindy",
    "FNO2D": "fno",
    "DeepONet": "deeponet",
    "ConvLSTMSeq": "convlstm",
    "FlowVAE": "vae",
    "FlowGAN": "gan",
}


def load_exported_model(path: str, device: Optional[str] = None) -> tuple[Any, dict]:
    """Reload a trained ML wrapper model from a ``.pt`` checkpoint created by
    :func:`export_model`.

    Returns ``(model, info)`` where ``info`` contains ``model_class``,
    ``model_key``, ``config``, ``metadata``, and ``grid_shape``.
    """
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found: {path!r}")
    torch, _ = _require_torch()
    dev = device or ("cuda" if gpu_available() else "cpu")
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    if not isinstance(ckpt, dict) or "model_class" not in ckpt:
        raise ValueError("Invalid TR-SINDy checkpoint file (missing 'model_class').")

    cls_name = str(ckpt["model_class"])
    cfg = dict(ckpt.get("config") or {})
    sds = dict(ckpt.get("state_dicts") or {})
    arrays = dict(ckpt.get("arrays") or {})
    meta = dict(ckpt.get("metadata") or {})

    # Fallback for pickled non-torch wrappers
    if "object" in ckpt and not sds:
        obj = ckpt["object"]
        return obj, {
            "model_class": cls_name,
            "model_key": meta.get("model_key", _CLASS_TO_KEY.get(cls_name, cls_name.lower())),
            "config": cfg,
            "metadata": meta,
            "grid_shape": meta.get("grid_shape"),
            "path": path,
            "filename": os.path.basename(path),
        }

    grid_shape = meta.get("grid_shape")
    if cls_name == "PINNFlowNet":
        net_sd = sds.get("net", {})
        if net_sd and "B" not in net_sd:
            raise ValueError(
                "This PINN checkpoint was made by an earlier Drishti Vision release whose "
                "Navier-Stokes PINN was not scaled correctly. Retrain the PINN on the ML Models "
                "tab and export it again."
            )
        model = PINNFlowNet(
            hidden=int(cfg.get("hidden", 64)),
            layers=int(cfg.get("layers", 4)),
            nu=float(cfg.get("nu", 1.5e-5)),
            lr=float(cfg.get("lr", 2e-3)),
            device=dev,
            Lx=float(cfg.get("Lx", 1.0)),
            Ly=float(cfg.get("Ly", 1.0)),
            T_total=float(cfg.get("T_total", 1.0)),
            U_ref=float(cfg.get("U_ref", 1.0)),
            rho=float(cfg.get("rho", 1.2)),
            n_fourier=int(net_sd["B"].shape[1]) if "B" in net_sd else int(cfg.get("n_fourier", 32)),
            sigma=float(cfg.get("sigma", 1.0)),
            seed=int(cfg.get("seed", 0)),
        )
    elif cls_name == "AutoencoderSINDy":
        enc_sd = sds.get("enc", {})
        hid = int(cfg.get("hidden", 0))
        if hid <= 0 and "0.weight" in enc_sd:
            hid = int(enc_sd["0.weight"].shape[0])
        model = AutoencoderSINDy(
            latent_dim=int(cfg.get("latent_dim", 4)),
            hidden=hid or 64,
            lr=float(cfg.get("lr", 0.001)),
            epochs=int(cfg.get("epochs", 40)),
            threshold=float(cfg.get("threshold", 0.05)),
            poly_order=int(cfg.get("poly_order", 2)),
            device=dev,
        )
        if grid_shape and len(grid_shape) == 2:
            model._build(int(grid_shape[0]), int(grid_shape[1]))
        elif "0.weight" in enc_sd:
            dim = int(enc_sd["0.weight"].shape[1])
            model._build(1, max(1, dim // 2))
    elif cls_name == "FNO2D":
        model = FNO2D(
            modes=int(cfg.get("modes", 6)),
            width=int(cfg.get("width", 16)),
            n_layers=int(cfg.get("n_layers", 2)),
            lr=float(cfg.get("lr", 0.002)),
            device=dev,
        )
        model._build(int(cfg.get("in_ch", 2)), int(cfg.get("out_ch", 2)))
    elif cls_name == "DeepONet":
        br_sd = sds.get("branch", {})
        tr_sd = sds.get("trunk", {})
        n_sens = int(cfg.get("n_sensors", 0)) or (int(br_sd["0.weight"].shape[1]) if "0.weight" in br_sd else 32)
        hid = int(cfg.get("hidden", 0)) or (int(br_sd["0.weight"].shape[0]) if "0.weight" in br_sd else 32)
        tr_in = int(cfg.get("trunk_in", 0)) or (int(tr_sd["0.weight"].shape[1]) if "0.weight" in tr_sd else 2)
        out_d = int(cfg.get("out_dim", 2))
        if "out_dim" not in cfg and "4.weight" in br_sd and hid > 0:
            out_d = max(1, int(br_sd["4.weight"].shape[0]) // hid)
        n_four = int(tr_sd["0.B"].shape[1]) if "0.B" in tr_sd else 0
        if "0.B" in tr_sd:
            tr_in = int(tr_sd["0.B"].shape[0])
        model = DeepONet(
            n_sensors=n_sens,
            trunk_in=tr_in,
            hidden=hid,
            out_dim=out_d,
            lr=float(cfg.get("lr", 0.001)),
            device=dev,
            n_fourier=n_four,
            sigma=float(cfg.get("sigma", 1.0)),
            sensor_components=int(cfg.get("sensor_components", 1)),
        )
    elif cls_name == "ConvLSTMSeq":
        model = ConvLSTMSeq(
            in_ch=int(cfg.get("in_ch", 2)),
            hidden=int(cfg.get("hidden", 12)),
            kernel=int(cfg.get("kernel", 3)),
            lr=float(cfg.get("lr", 0.002)),
            epochs=int(cfg.get("epochs", 15)),
            device=dev,
        )
        gh, gw = (int(grid_shape[0]), int(grid_shape[1])) if (grid_shape and len(grid_shape) == 2) else (4, 4)
        model._build(gh, gw)
    elif cls_name == "FlowVAE":
        model = FlowVAE(
            latent_dim=int(cfg.get("latent_dim", 8)),
            hidden=int(cfg.get("hidden", 64)),
            beta=float(cfg.get("beta", 1.0)),
            lr=float(cfg.get("lr", 0.001)),
            epochs=int(cfg.get("epochs", 40)),
            device=dev,
        )
        dim = int(cfg.get("dim", 0))
        if dim <= 0 and "enc" in sds and "0.weight" in sds["enc"]:
            dim = int(sds["enc"]["0.weight"].shape[1])
        model._build(max(2, dim))
    elif cls_name == "FlowGAN":
        hid = int(cfg.get("hidden", 0))
        if hid <= 0 and "G" in sds and "0.weight" in sds["G"]:
            hid = int(sds["G"]["0.weight"].shape[0])
        model = FlowGAN(
            noise_dim=int(cfg.get("noise_dim", 16)),
            hidden=max(4, hid or 64),
            lr=float(cfg.get("lr", 0.0005)),
            device=dev,
        )
        dim = int(cfg.get("data_dim", 0))
        if dim <= 0 and "D" in sds and "0.weight" in sds["D"]:
            dim = int(sds["D"]["0.weight"].shape[1])
        model._build(max(2, dim))
    else:
        raise ValueError(f"Unsupported exported model class: {cls_name!r}")

    for sub_name, sd in sds.items():
        mod = getattr(model, sub_name, None)
        if mod is not None:
            mod.load_state_dict(sd)
            mod.eval()
    for arr_name, arr_val in arrays.items():
        setattr(model, arr_name, arr_val)
    # Restore public scalar state (dt, frame_stride, residual, scales, ...)
    # and the private scalars saved by export_model().
    for k_cfg, v_cfg in cfg.items():
        if k_cfg.startswith("_") or k_cfg == "device":
            continue
        cur = getattr(model, k_cfg, None)
        if isinstance(cur, (bool, int, float, str)) and isinstance(v_cfg, (bool, int, float, str)):
            setattr(model, k_cfg, type(cur)(v_cfg) if not isinstance(cur, bool) else bool(v_cfg))
    for k_priv, v_priv in dict(ckpt.get("private") or {}).items():
        if hasattr(model, k_priv):
            setattr(model, k_priv, v_priv)
    for k_t, v_t in dict(ckpt.get("tensors") or {}).items():
        cur_t = getattr(model, k_t, None)
        if isinstance(cur_t, torch.Tensor) and tuple(cur_t.shape) == tuple(v_t.shape):
            with torch.no_grad():
                cur_t.copy_(v_t.to(cur_t.device))
    if cls_name == "ConvLSTMSeq" and "residual" not in cfg:
        model.residual = False  # checkpoints from before residual prediction
    for k_pub, k_priv in (("dt", "_dt"), ("x_mean", "_x_mean"), ("x_std", "_x_std")):
        if k_pub in cfg and hasattr(model, k_priv) and getattr(model, k_priv) is None:
            setattr(model, k_priv, float(cfg[k_pub]))
    if "dt" in cfg and hasattr(model, "_dt"):
        model._dt = float(cfg["dt"])

    mkey = str(meta.get("model_key", _CLASS_TO_KEY.get(cls_name, cls_name.lower())))
    return model, {
        "model_class": cls_name,
        "model_key": mkey,
        "config": cfg,
        "metadata": meta,
        "grid_shape": grid_shape,
        "requires_flow": mkey not in ("pinn", "gan"),
        "path": path,
        "filename": os.path.basename(path),
    }
