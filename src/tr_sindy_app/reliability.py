"""Uncertainty quantification (UQ) and out-of-distribution (OOD) checks.

Two questions a user should be able to answer before trusting a model:

1. **How sure is the prediction?**  An ensemble of SINDy models is fitted on
   bootstrap resamples of whole *frames* (pixels of one frame are strongly
   correlated, so resampling single pixels would make every member nearly
   identical).  The spread of the members' 1-step velocity predictions is the
   epistemic uncertainty.  Spread alone under-covers, so the band is
   calibrated with *normalised split-conformal prediction* on frames that no
   member was fitted on: the 95 % band radius is ``q · (σ_ens + σ₀)`` where
   ``q`` is the conformal quantile of ``|error| / (σ_ens + σ₀)``.  Coverage is
   then checked on held-out test frames, which the calibration never saw.

2. **Is this input like the training data?**  Every pixel is described by the
   same 8 features SINDy uses ``[u, v, u_x, u_y, v_x, v_y, u_xy, v_xy]``.
   The training pixels define a reference distribution; a pixel's robust,
   shrinkage-regularised Mahalanobis distance to it is its OOD score and the
   99th percentile of training scores is the threshold (so ~1 % of
   in-distribution pixels exceed it by design).  A frame is flagged when the
   share of pixels above the threshold is more than 5x the expected 1 %.

The same feature-distribution test is offered for neural surrogates
(:func:`flow_input_stats` / :func:`input_shift`): it compares the velocity
field fed to a trained network with the one it was trained on, including
the calibration (m/px) and frame rate, which silently change the units.

Pure numpy apart from the SINDy fits; usable headless (CLI) and from the UI.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import replace
from typing import Any, Callable, Optional

import numpy as np

from . import sindy_core

log = logging.getLogger(__name__)

FEATURE_NAMES = ["u", "v", "u_x", "u_y", "v_x", "v_y", "u_xy", "v_xy"]
EXPECTED_OOD_RATE = 0.01  # by construction of the 99th-percentile threshold
FLAG_FACTOR = 5.0  # a frame is OOD when its rate exceeds 5x the expected rate
COVERAGE_TARGET = 0.95


# ---------------------------------------------------------------------
#  Feature-space reference distribution (OOD)
# ---------------------------------------------------------------------
class FeatureReference:
    """Robust Gaussian reference of training features for Mahalanobis OOD."""

    def __init__(self, X: np.ndarray, quantile: float = 0.99, shrink: float = 0.05):
        X = np.asarray(X, dtype=np.float64)
        X = X[np.isfinite(X).all(axis=1)]
        if X.shape[0] < X.shape[1] + 2:
            raise ValueError("Too few training samples for an OOD reference.")
        self.center = np.median(X, axis=0)
        # Robust per-feature scale (IQR → σ for a normal), never zero.
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        scale = (q75 - q25) / 1.349
        fallback = np.std(X, axis=0)
        scale = np.where(scale > 1e-12, scale, np.where(fallback > 1e-12, fallback, 1.0))
        self.scale = scale
        Z = (X - self.center) / self.scale
        # Trim the 2 % most extreme rows before estimating the covariance so
        # heavy tails (derivative spikes at plume edges) do not inflate it.
        r = np.sqrt(np.sum(Z**2, axis=1))
        keep = r <= np.percentile(r, 98)
        C = np.cov(Z[keep], rowvar=False)
        d = C.shape[0]
        C = (1.0 - shrink) * C + shrink * (np.trace(C) / d) * np.eye(d)
        self.precision = np.linalg.inv(C)
        self.lo, self.hi = np.percentile(X, [0.1, 99.9], axis=0)
        self.threshold = float(np.quantile(self.distance(X), quantile))
        self.quantile = quantile
        self.n_samples = int(X.shape[0])

    def distance(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.center) / self.scale
        Z = np.nan_to_num(Z, nan=0.0, posinf=1e6, neginf=-1e6)
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Z, self.precision, Z), 0.0))

    def out_of_range(self, X: np.ndarray) -> np.ndarray:
        """Boolean per row: any feature outside the training 0.1–99.9 % range."""
        X = np.asarray(X, dtype=np.float64)
        return ((X < self.lo) | (X > self.hi)).any(axis=1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "quantile": self.quantile,
            "n_samples": self.n_samples,
            "feature_lo": self.lo.tolist(),
            "feature_hi": self.hi.tolist(),
        }


# ---------------------------------------------------------------------
#  SINDy ensemble UQ + OOD
# ---------------------------------------------------------------------
def _conformal_quantile(scores: np.ndarray, level: float) -> float:
    s = np.sort(np.asarray(scores, dtype=np.float64)[np.isfinite(scores)])
    if s.size == 0:
        return float("nan")
    k = int(np.ceil((s.size + 1) * level)) - 1
    return float(s[min(max(k, 0), s.size - 1)])


def _model_terms(model) -> tuple[np.ndarray, list[str]]:
    coefs = np.asarray(model.coefficients(), dtype=np.float64)
    try:
        names = [str(n) for n in model.get_feature_names()]
    except Exception:
        names = [f"θ{i}" for i in range(coefs.shape[1])]
    return coefs, names


# Embedded Python on Android (Chaquopy) sets ANDROID_DATA; desktop never does.
ON_ANDROID = bool(os.environ.get("ANDROID_DATA")) or hasattr(sys, "getandroidapilevel")
ANDROID_MEMBER_ROWS = 100_000


def sindy_reliability(
    u,
    v,
    dt: float,
    dx: float,
    cfg: sindy_core.SINDyConfig,
    frame_features: Callable[..., tuple[np.ndarray, np.ndarray]],
    n_models: int = 8,
    train_fraction: float = 0.7,
    pixels_per_frame: int = 2500,
    flip: bool = False,
    seed: int = 0,
    map_frame: Optional[int] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """Bootstrap-ensemble UQ with conformal calibration, plus feature OOD.

    ``frame_features(u, v, f, dt, dx=, dy=)`` must return the per-frame
    ``(X, Xdot)`` used for SINDy, so the ensemble sees exactly the features
    of the main fit.  Frames ``[0, n_train)`` are the training window
    (every 4th of them is held back for conformal calibration); frames from
    ``n_train`` on are test frames that check generalisation and OOD.
    """
    n, h, w = u.shape
    if n < 6:
        raise ValueError("Uncertainty analysis needs at least 6 optical-flow frames.")
    n_models = int(np.clip(n_models, 3, 40))
    train_fraction = float(np.clip(train_fraction, 0.3, 1.0))
    n_train = int(np.clip(round(n * train_fraction), 5, n))
    rng = np.random.default_rng(seed)

    def _prog(frac: float, stage: str) -> None:
        if cancelled is not None and cancelled():
            raise RuntimeError("Uncertainty analysis cancelled.")
        if progress is not None:
            progress(float(np.clip(frac, 0.0, 1.0)), stage)

    # One fixed set of pixels across all frames, so the 1-step velocity
    # update V[f] = V[f-1] + dt/2 (a[f-1] + a[f]) can be evaluated pointwise.
    P = int(min(pixels_per_frame, h * w))
    pix = np.sort(rng.choice(h * w, size=P, replace=False))
    Xs = np.empty((n, P, 8), dtype=np.float32)
    Xds = np.empty((n, P, 2), dtype=np.float32)
    for f in range(n):
        Xf, Xdf = frame_features(u, v, f, dt, dx=dx, dy=dx)
        Xs[f] = Xf[pix]
        Xds[f] = Xdf[pix]
        _prog(0.15 * (f + 1) / n, "sampling features")
    V = np.stack([Xs[..., 0], Xs[..., 1]], axis=-1).astype(np.float64)  # (n, P, 2)

    train_frames = np.arange(n_train)
    calib_mask = (train_frames % 4) == 3
    calib_frames = train_frames[calib_mask]
    if calib_frames.size == 0:
        calib_frames = train_frames[-1:]
    fit_frames = np.setdiff1d(train_frames, calib_frames)
    test_frames = np.arange(n_train, n)

    # ---- ensemble fits (frame bootstrap) ----
    member_rows = max(int(cfg.batch_size), fit_frames.size * P + 1)
    if ON_ANDROID:
        # Phones cannot hold every member's full design matrix (about 2 GB for
        # 250k rows); fit each member on a random subsample of the size the
        # main SINDy fit uses.
        member_rows = min(fit_frames.size * P + 1, ANDROID_MEMBER_ROWS)
    member_cfg = replace(cfg, batch_size=member_rows)
    A = np.empty((n_models, n, P, 2), dtype=np.float64)
    coef_list: list[np.ndarray] = []
    models: list[Any] = []
    term_names: list[str] = []
    for k in range(n_models):
        boot = rng.choice(fit_frames, size=fit_frames.size, replace=True)
        Xb = Xs[boot].reshape(-1, 8)
        Xdb = Xds[boot].reshape(-1, 2)
        res = sindy_core.fit_sindy(Xb, Xdb, dt, member_cfg, feature_names=FEATURE_NAMES, random_state=seed + k)
        model = res["model"]
        models.append(model)
        coefs, names = _model_terms(model)
        if not term_names:
            term_names = names
        coef_list.append(coefs)
        A[k] = sindy_core.predict_sindy(model, Xs.reshape(-1, 8), flip=flip).reshape(n, P, 2)
        _prog(0.15 + 0.6 * (k + 1) / n_models, f"fitting ensemble member {k + 1}/{n_models}")
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)

    # ---- 1-step velocity predictions per member ----
    Vp = np.empty((n_models, n, P, 2), dtype=np.float64)
    Vp[:, 0] = V[0]
    Vp[:, 1:] = V[None, :-1] + 0.5 * dt * (A[:, :-1] + A[:, 1:])
    v_mean = Vp.mean(axis=0)
    sigma = np.sqrt(np.sum(Vp.var(axis=0), axis=-1))  # (n, P) vector σ
    err = np.sqrt(np.sum((V - v_mean) ** 2, axis=-1))  # (n, P)

    # Frame 0 is the initial condition (no prediction): exclude everywhere.
    calib_use = calib_frames[calib_frames >= 1]
    if calib_use.size == 0:
        calib_use = fit_frames[fit_frames >= 1][-1:]
    sigma0 = float(np.median(sigma[calib_use])) + 1e-9
    scores = err[calib_use] / (sigma[calib_use] + sigma0)
    q = _conformal_quantile(scores.ravel(), COVERAGE_TARGET)
    band = q * (sigma + sigma0)  # 95 % radius of the velocity error vector
    covered = err <= band

    def _cov(frames: np.ndarray) -> Optional[float]:
        fr = frames[frames >= 1]
        return float(covered[fr].mean()) if fr.size else None

    rmse_f = np.sqrt(np.mean(err**2, axis=1))
    band_f = np.mean(band, axis=1)
    sigma_f = np.mean(sigma, axis=1)
    cov_f = covered.mean(axis=1)

    # ---- coefficient statistics ----
    C = np.stack(coef_list)  # (K, 2, n_terms)
    active = np.abs(C) > 1e-12
    incl = active.mean(axis=0)
    c_mean = C.mean(axis=0)
    c_std = C.std(axis=0)
    c_lo, c_hi = np.percentile(C, [2.5, 97.5], axis=0)
    coef_rows = []
    for eq_i, eq in enumerate(["u_t", "v_t"]):
        for t_i, tn in enumerate(term_names):
            if incl[eq_i, t_i] <= 0:
                continue
            coef_rows.append(
                {
                    "equation": eq,
                    "term": tn,
                    "mean": float(c_mean[eq_i, t_i]),
                    "std": float(c_std[eq_i, t_i]),
                    "ci_low": float(c_lo[eq_i, t_i]),
                    "ci_high": float(c_hi[eq_i, t_i]),
                    "inclusion": float(incl[eq_i, t_i]),
                    "sign_stable": bool(np.all(C[:, eq_i, t_i] >= 0) or np.all(C[:, eq_i, t_i] <= 0)),
                }
            )
    coef_rows.sort(key=lambda r: (-r["inclusion"], -abs(r["mean"])))
    n_robust = sum(1 for r in coef_rows if r["inclusion"] >= 0.8)

    # ---- OOD on the same pixels ----
    _prog(0.8, "out-of-distribution scoring")
    ref = FeatureReference(Xs[fit_frames].reshape(-1, 8))
    D = ref.distance(Xs.reshape(-1, 8)).reshape(n, P)
    ood_rate = (D > ref.threshold).mean(axis=1)
    oor_rate = ref.out_of_range(Xs.reshape(-1, 8)).reshape(n, P).mean(axis=1)
    flag_level = FLAG_FACTOR * EXPECTED_OOD_RATE
    flagged = [int(f) for f in np.where(ood_rate > flag_level)[0]]
    # Is the model worse where the input is unfamiliar?
    valid = np.arange(1, n)
    corr = None
    if valid.size >= 4 and np.std(ood_rate[valid]) > 0 and np.std(rmse_f[valid]) > 0:
        ra = np.argsort(np.argsort(ood_rate[valid]))
        rb = np.argsort(np.argsort(rmse_f[valid]))
        corr = float(np.corrcoef(ra, rb)[0, 1])

    # ---- full-resolution maps for one frame ----
    if map_frame is None:
        cand = test_frames if test_frames.size else np.arange(1, n)
        map_frame = int(cand[np.argmax(ood_rate[cand])])
    mf = int(np.clip(map_frame, 1, n - 1))
    _prog(0.88, f"maps for frame {mf + 1}")
    Xf_full, _ = frame_features(u, v, mf, dt, dx=dx, dy=dx)
    Xp_full, _ = frame_features(u, v, mf - 1, dt, dx=dx, dy=dx)
    Vt = np.stack([np.asarray(u[mf]), np.asarray(v[mf])], axis=-1).reshape(-1, 2).astype(np.float64)
    Vprev = np.stack([np.asarray(u[mf - 1]), np.asarray(v[mf - 1])], axis=-1).reshape(-1, 2).astype(np.float64)
    vp_full = np.empty((n_models, h * w, 2), dtype=np.float64)
    for k, model in enumerate(models):
        a_prev = sindy_core.predict_sindy(model, Xp_full, flip=flip).astype(np.float64)
        a_curr = sindy_core.predict_sindy(model, Xf_full, flip=flip).astype(np.float64)
        vp_full[k] = Vprev + 0.5 * dt * np.nan_to_num(a_prev + a_curr)
    sig_full = np.sqrt(np.sum(vp_full.var(axis=0), axis=-1))
    band_map = (q * (sig_full + sigma0)).reshape(h, w).astype(np.float32)
    err_map = np.sqrt(np.sum((Vt - vp_full.mean(axis=0)) ** 2, axis=-1)).reshape(h, w).astype(np.float32)
    D_full = ref.distance(Xf_full).reshape(h, w).astype(np.float32)
    del vp_full, Xp_full

    _prog(1.0, "done")
    test_cov = _cov(test_frames)
    calib_cov = _cov(calib_use)
    train_cov = _cov(fit_frames)
    ood_test_mean = float(ood_rate[test_frames].mean()) if test_frames.size else None
    ood_train_mean = float(ood_rate[fit_frames].mean())

    parts = [
        f"Ensemble of {n_models} SINDy models (frame bootstrap) · 95% band calibrated on {calib_use.size} held-back frames",
        f"mean band ±{float(np.mean(band[1:])):.4g} m/s",
    ]
    if test_cov is not None:
        parts.append(f"coverage on {test_frames.size} test frames {test_cov * 100:.0f}% (target 95%)")
    parts.append(f"{n_robust} terms kept by ≥80% of members")
    parts.append(
        f"OOD: {len(flagged)} of {n} frames flagged (>{flag_level * 100:.0f}% unfamiliar pixels)"
    )
    summary = " · ".join(parts)

    return {
        "summary": summary,
        "n_models": n_models,
        "n_frames": n,
        "n_train": n_train,
        "fit_frames": fit_frames.tolist(),
        "calib_frames": calib_use.tolist(),
        "test_frames": test_frames.tolist(),
        "pixels_per_frame": P,
        "conformal_q": q,
        "sigma0": sigma0,
        "coverage": {"fit": train_cov, "calibration": calib_cov, "test": test_cov, "target": COVERAGE_TARGET},
        "per_frame": {
            "frame": list(range(1, n + 1)),
            "rmse": rmse_f.tolist(),
            "band": band_f.tolist(),
            "sigma_ensemble": sigma_f.tolist(),
            "coverage": cov_f.tolist(),
            "ood_rate": ood_rate.tolist(),
            "out_of_range_rate": oor_rate.tolist(),
            "mean_distance": D.mean(axis=1).tolist(),
        },
        "coefficients": coef_rows,
        "n_robust_terms": n_robust,
        "ood": {
            **ref.to_dict(),
            "expected_rate": EXPECTED_OOD_RATE,
            "flag_rate": flag_level,
            "flagged_frames": [f + 1 for f in flagged],
            "train_mean_rate": ood_train_mean,
            "test_mean_rate": ood_test_mean,
            "error_rank_correlation": corr,
        },
        "map_frame": mf,
        "maps": {"band": band_map, "error": err_map, "distance": D_full},
    }


# ---------------------------------------------------------------------
#  Input-shift check for neural surrogates
# ---------------------------------------------------------------------
def flow_input_stats(u_g: np.ndarray, v_g: np.ndarray, mpp: float, fps: float) -> dict[str, Any]:
    """Summary of the velocity fields a network was trained on."""
    u = np.asarray(u_g, dtype=np.float64).ravel()
    v = np.asarray(v_g, dtype=np.float64).ravel()
    mag = np.hypot(u, v)
    hist_edges = np.linspace(0.0, float(np.percentile(mag, 99.9)) * 1.5 + 1e-12, 41)
    hist, _ = np.histogram(mag, bins=hist_edges, density=True)
    return {
        "mean": [float(u.mean()), float(v.mean()), float(mag.mean())],
        "std": [float(u.std() + 1e-12), float(v.std() + 1e-12), float(mag.std() + 1e-12)],
        "lo": [float(np.percentile(u, 0.5)), float(np.percentile(v, 0.5))],
        "hi": [float(np.percentile(u, 99.5)), float(np.percentile(v, 99.5))],
        "mag_hist": hist.tolist(),
        "mag_edges": hist_edges.tolist(),
        "meters_per_pixel": float(mpp),
        "fps": float(fps),
    }


def input_shift(
    train: dict[str, Any], u_in: np.ndarray, v_in: np.ndarray, mpp: float, fps: float
) -> dict[str, Any]:
    """Compare an inference input with the training statistics."""
    u = np.asarray(u_in, dtype=np.float64)
    v = np.asarray(v_in, dtype=np.float64)
    mag = np.hypot(u, v)
    m_in = [float(u.mean()), float(v.mean()), float(mag.mean())]
    z = [abs(m_in[i] - train["mean"][i]) / train["std"][i] for i in range(3)]
    lo, hi = train["lo"], train["hi"]
    outside = (u < lo[0]) | (u > hi[0]) | (v < lo[1]) | (v > hi[1])
    rate = float(outside.mean())
    notes = []
    mpp_tr, fps_tr = float(train.get("meters_per_pixel", mpp)), float(train.get("fps", fps))
    mpp_ratio = mpp / mpp_tr if mpp_tr > 0 else 1.0
    fps_ratio = fps / fps_tr if fps_tr > 0 else 1.0
    if abs(mpp_ratio - 1.0) > 0.1:
        notes.append(f"calibration differs from training ({mpp:.3g} vs {mpp_tr:.3g} m/px)")
    if abs(fps_ratio - 1.0) > 0.1:
        notes.append(f"frame rate differs from training ({fps:.3g} vs {fps_tr:.3g} fps)")
    if rate > 5 * EXPECTED_OOD_RATE:
        notes.append(f"{rate * 100:.0f}% of pixels outside the training velocity range (expect ~1%)")
    if max(z) > 2.0:
        notes.append(f"mean flow shifted by {max(z):.1f}σ from training")
    is_ood = bool(notes)
    verdict = "out of distribution: " + "; ".join(notes) if is_ood else "in distribution"
    return {
        "is_ood": is_ood,
        "verdict": verdict,
        "outside_rate": rate,
        "mean_shift_sigma": float(max(z)),
        "mpp_ratio": float(mpp_ratio),
        "fps_ratio": float(fps_ratio),
        "outside_mask": outside,
        "input_mag": mag,
    }


__all__ = [
    "FeatureReference",
    "flow_input_stats",
    "input_shift",
    "sindy_reliability",
]
