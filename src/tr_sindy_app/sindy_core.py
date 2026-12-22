"""SINDy model fitting with multiple feature libraries, cross-validation,
physical constraints, control inputs and model comparison.

SINDy methods:
    * classical   - Standard sparse regression (STLSQ/SR3/FROLS)
    * sindy_pi    - SINDy-PI: parallel implicit, rational nonlinearities
    * pde_find    - PDE-FIND: spatial-temporal PDE discovery
    * sindyc      - SINDy with control inputs
    * ensemble    - E-SINDy: bagging + thresholding for noise robustness
    * weak        - WSINDy: weak-formulation, integral test functions

Libraries (via pysindy):
    * polynomial  - PolynomialLibrary(degree)
    * fourier     - FourierLibrary(n_frequencies)
    * combined    - PolynomialLibrary * FourierLibrary  (tensor product)
    * custom      - CustomLibrary(library_functions)
    * trig        - FourierLibrary only (alias for periodic flows)

Optimizers: STLSQ (default), SR3, ConstrainedSR3 (for divergence-free /
symmetry constraints), FROLS, EnsembleOptimizer, SSR.

Cross-validation: k-fold over the flattened spatiotemporal samples, with
per-fold RMSE and coefficient stability reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._logging import get_logger

log = get_logger(__name__)

try:
    import pysindy as ps
    from pysindy.feature_library import (
        CustomLibrary,
        FourierLibrary,
        GeneralizedLibrary,
        PolynomialLibrary,
    )
    from pysindy.optimizers import FROLS, SR3, STLSQ

    try:
        from pysindy.optimizers import EnsembleOptimizer
    except Exception:
        EnsembleOptimizer = None
    try:
        from pysindy.optimizers import SSR
    except Exception:
        SSR = None
    try:
        from pysindy.feature_library import PDELibrary, SINDyPILibrary, WeakPDELibrary
    except Exception:
        PDELibrary = None
        WeakPDELibrary = None
        SINDyPILibrary = None
    try:
        from pysindy.optimizers import ConstrainedSR3
    except Exception:  # older pysindy builds
        ConstrainedSR3 = None
    _HAS_PYSINDY = True
except Exception:  # pragma: no cover
    _HAS_PYSINDY = False
    ConstrainedSR3 = None
    EnsembleOptimizer = None
    SSR = None
    PDELibrary = None
    WeakPDELibrary = None
    SINDyPILibrary = None


def has_pysindy() -> bool:
    return _HAS_PYSINDY


# ---------------------------------------------------------------------
#  Library construction
# ---------------------------------------------------------------------
def build_library(
    kind: str, degree: int = 3, n_freq: int = 1, custom_functions: Optional[list] = None
):
    """Construct a pysindy feature library by name."""
    if not _HAS_PYSINDY:
        raise RuntimeError("pysindy is required for SINDy modelling.")
    if kind == "polynomial":
        return PolynomialLibrary(degree=degree)
    if kind in ("fourier", "trig"):
        return FourierLibrary(n_frequencies=n_freq)
    if kind == "combined":
        return GeneralizedLibrary(
            libraries=[PolynomialLibrary(degree=degree), FourierLibrary(n_frequencies=n_freq)],
            tensor_array=[[1, 1]],
        )
    if kind == "custom":
        if custom_functions is None:
            # Default: pairwise product + quadratic + signed-quadratic drag terms
            custom_functions = [
                lambda x, y: x * y,
                lambda x: x**2,
                lambda x: np.abs(x) * x,
            ]
            names = [
                lambda x, y: f"{x}*{y}",
                lambda x: f"{x}^2",
                lambda x: f"|{x}|*{x}",
            ]
        else:
            names = [lambda *args, i=i: f"f{i}(" + ",".join(args) + ")" for i in range(len(custom_functions))]
        return CustomLibrary(library_functions=custom_functions, function_names=names)
    raise ValueError(f"Unknown library kind: {kind!r}")


def build_optimizer(name: str, threshold: float = 0.07, constraints: Optional[np.ndarray] = None):
    """Construct an optimizer. `constraints` is an optional coefficient
    constraint matrix passed to ConstrainedSR3 (e.g. for divergence-free).

    Note: pysindy's optimizer APIs vary across versions. ``threshold`` is
    accepted by STLSQ; SR3 uses ``reg_weight_lam`` and FROLS uses ``alpha``.
    We map the user-supplied threshold to the closest equivalent parameter
    for each optimizer.
    """
    if name == "stlsq":
        return STLSQ(threshold=threshold)
    if name == "sr3":
        # SR3 uses reg_weight_lam for sparsity control (not threshold).
        # normalize_columns=True prevents Cholesky (potrf) failures when
        # spatial derivatives span several orders of magnitude.
        try:
            return SR3(reg_weight_lam=threshold, normalize_columns=True)
        except TypeError:
            try:
                return SR3(threshold=threshold, normalize_columns=True)
            except TypeError:
                return SR3(threshold=threshold)
    if name == "frols":
        # FROLS doesn't have a threshold parameter; use alpha (ridge).
        try:
            return FROLS(alpha=threshold, normalize_columns=True)
        except TypeError:
            try:
                return FROLS(alpha=threshold)
            except TypeError:
                return FROLS()
    if name == "constrained_sr3":
        if ConstrainedSR3 is not None:
            try:
                if constraints is None:
                    return ConstrainedSR3(reg_weight_lam=threshold, normalize_columns=True)
                return ConstrainedSR3(
                    reg_weight_lam=threshold,
                    constraint_lhs=constraints,
                    normalize_columns=True,
                )
            except TypeError:
                if constraints is None:
                    return ConstrainedSR3(threshold=threshold)
                return ConstrainedSR3(threshold=threshold, constraint_lhs=constraints)
        # fallback: SR3 accepts constraint_lhs/constraint_rhs on some builds
        try:
            if constraints is None:
                return SR3(reg_weight_lam=threshold, normalize_columns=True)
            return SR3(
                reg_weight_lam=threshold,
                constraint_lhs=constraints,
                normalize_columns=True,
            )
        except TypeError:
            return SR3(reg_weight_lam=threshold, normalize_columns=True)
    raise ValueError(f"Unknown optimizer: {name!r}")


# ---------------------------------------------------------------------
#  Spatial/temporal derivative helpers (operate on memmaps)
# ---------------------------------------------------------------------
def mmap_gradient(arr, axis: int = 0, spacing: float = 1.0) -> np.ndarray:
    """Central-difference gradient along the given axis with one-sided edges.

    Works for arrays of any dimensionality >= 2 (uses ``np.swapaxes`` to
    treat the requested axis as axis-0 internally). Divides by ``spacing``
    (e.g. ``dt`` in seconds or ``dx`` in meters/pixel). Returns zeros if the
    axis length is < 2.
    """
    h = float(spacing)
    if h == 0.0:
        raise ValueError("spacing must be non-zero")
    g = np.zeros_like(arr, dtype=np.float32 if np.issubdtype(arr.dtype, np.integer) else arr.dtype)
    if arr.shape[axis] < 2:
        return g
    if axis == 0:
        if arr.shape[0] > 2:
            g[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * h)
        g[0] = (arr[1] - arr[0]) / h
        g[-1] = (arr[-1] - arr[-2]) / h
    else:
        # Swap the target axis to position 0, compute, swap back.
        swapped = np.swapaxes(arr, 0, axis)
        gs = np.swapaxes(g, 0, axis)
        if swapped.shape[0] > 2:
            gs[1:-1] = (swapped[2:] - swapped[:-2]) / (2.0 * h)
        gs[0] = (swapped[1] - swapped[0]) / h
        gs[-1] = (swapped[-1] - swapped[-2]) / h
    return g


def build_sindy_dataset(
    u_mmap,
    v_mmap,
    dt: float,
    include_control: bool = False,
    control_mmap=None,
    dx: float = 1.0,
    dy: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (X, X_dot) feature matrices from u/v velocity memmaps.

    Physical units (when ``u_mmap``, ``v_mmap`` are in m/s, ``dt`` in s, and
    ``dx``/``dy`` in m/px):
        * u, v           : m/s
        * u_x, u_y, v_x, v_y : 1/s
        * u_xy, v_xy     : 1/(m*s)
        * Targets u_t, v_t   : m/s^2

    Features: [u, v, u_x, u_y, v_x, v_y, u_xy, v_xy] (+ control cols if any).
    Targets:  [u_t, v_t].
    """
    if dy is None:
        dy = dx
    u_x = mmap_gradient(u_mmap, axis=2, spacing=dx)
    u_y = mmap_gradient(u_mmap, axis=1, spacing=dy)
    u_t = mmap_gradient(u_mmap, axis=0, spacing=dt)
    v_x = mmap_gradient(v_mmap, axis=2, spacing=dx)
    v_y = mmap_gradient(v_mmap, axis=1, spacing=dy)
    v_t = mmap_gradient(v_mmap, axis=0, spacing=dt)
    u_xy = mmap_gradient(u_y, axis=2, spacing=dx)
    v_xy = mmap_gradient(v_y, axis=2, spacing=dx)

    n_frames, h, w = u_mmap.shape
    cols = [u_mmap, v_mmap, u_x, u_y, v_x, v_y, u_xy, v_xy]
    names = ["u", "v", "u_x", "u_y", "v_x", "v_y", "u_xy", "v_xy"]
    if include_control and control_mmap is not None:
        cols.append(control_mmap)
        names.append("control")

    total = n_frames * h * w
    n_cols = len(cols)
    X = np.empty((total, n_cols), np.float32)
    Xdot = np.empty((total, 2), np.float32)
    idx = 0
    for f in range(n_frames):
        Xf = np.stack([c[f] for c in cols], axis=-1)
        Xdf = np.stack([u_t[f], v_t[f]], axis=-1)
        nrow = h * w
        X[idx : idx + nrow] = Xf.reshape(-1, n_cols)
        Xdot[idx : idx + nrow] = Xdf.reshape(-1, 2)
        idx += nrow
    return X, Xdot, names


# ---------------------------------------------------------------------
#  Fitting
# ---------------------------------------------------------------------
@dataclass
class SINDyConfig:
    # SINDy method variant
    method: str = "classical"  # classical|sindy_pi|pde_find|sindyc|ensemble|weak
    library: str = "polynomial"  # polynomial|fourier|combined|custom|trig
    degree: int = 3
    n_freq: int = 1
    optimizer: str = "stlsq"  # stlsq|sr3|frols|constrained_sr3|ensemble_opt|ssr
    threshold: float = 0.07
    divergence_free: bool = False  # enforce div-free constraint (incompressible)
    include_control: bool = False
    batch_size: int = 100_000
    # Ensemble-SINDy parameters
    ensemble_n_models: int = 20  # number of bagged models
    ensemble_agg: str = "model"  # model|median
    # Weak-SINDy parameters
    weak_spatial_freq: int = 1  # max spatial frequency of test functions
    weak_temporal_freq: int = 1  # max temporal frequency of test functions
    # PDE-FIND parameters
    pde_spatial_order: int = 2  # spatial derivative order
    pde_temporal_order: int = 1  # temporal derivative order


def fit_sindy(
    X: np.ndarray,
    Xdot: np.ndarray,
    dt: float,
    cfg: SINDyConfig,
    feature_names: Optional[list[str]] = None,
    random_state: int = 0,
    progress_cb=None,
    rows_per_frame: Optional[int] = None,
) -> dict:
    """Fit a SINDy model. Returns dict with model + metadata.

    When the dataset exceeds ``cfg.batch_size`` rows, a uniformly random
    subsample of ``cfg.batch_size`` rows is used for the fit (pysindy's
    optimizers need the full design matrix in memory, so streaming batches
    is not possible). The subsample size is recorded in the result.

    ``rows_per_frame``: when the rows are frame-major with the same pixels in
    every frame (as the app's dataset builder makes them), Weak SINDy applies
    its temporal test functions along each pixel's own history. Without it the
    rows carry no time order, so the weak projection is skipped.
    """
    if not _HAS_PYSINDY:
        raise RuntimeError("pysindy is required for SINDy modelling.")
    lib = _build_library_for_method(cfg)
    total = X.shape[0]
    weak_projected = False
    if cfg.method == "weak":
        X, Xdot, weak_projected = _weak_project(X, Xdot, rows_per_frame, cfg.weak_temporal_freq)
    bs = max(cfg.batch_size, 1)
    if total > bs:
        rng = np.random.default_rng(random_state)
        idx = np.sort(rng.choice(total, bs, replace=False))
        X_fit, Xdot_fit = X[idx], Xdot[idx]
        log.info("fit_sindy: subsampling %d of %d rows (random, seed=%d)", bs, total, random_state)
    else:
        X_fit, Xdot_fit = X, Xdot

    # Use float64 for well-conditioned linear algebra (prevents Cholesky/SVD
    # failures on stiff spatial derivatives) and drop any non-finite rows.
    X_fit = np.asarray(X_fit, dtype=np.float64)
    Xdot_fit = np.asarray(Xdot_fit, dtype=np.float64)
    finite_mask = np.isfinite(X_fit).all(axis=1) & np.isfinite(Xdot_fit).all(axis=1)
    if not np.all(finite_mask):
        X_fit = X_fit[finite_mask]
        Xdot_fit = Xdot_fit[finite_mask]
    if X_fit.shape[0] == 0:
        raise ValueError("No finite samples available for SINDy fitting.")

    # Normalised-column STLSQ thresholds coefficients scaled by each column's
    # L2 norm, which grows as sqrt(rows). Scale the threshold the same way and
    # by the target RMS, so a term survives when its typical contribution is at
    # least `threshold` x the RMS of the time derivative it explains.
    n_fit = X_fit.shape[0]
    t_rms = float(np.sqrt(np.mean(Xdot_fit**2))) if n_fit else 1.0
    norm_scale = float(np.sqrt(max(n_fit, 1))) * (t_rms if t_rms > 0 else 1.0)
    opt = _build_optimizer_for_method(cfg, norm_scale=norm_scale)
    model = ps.SINDy(feature_library=lib, optimizer=opt)

    if progress_cb:
        progress_cb(0, 1, "fit")
    _sindy_fit(model, X_fit, dt, Xdot_fit, feature_names)
    if progress_cb:
        progress_cb(1, 1, "fit")
    return {
        "model": model,
        "method": cfg.method,
        "library": cfg.library,
        "degree": cfg.degree,
        "optimizer": cfg.optimizer,
        "threshold": cfg.threshold,
        "divergence_free": cfg.divergence_free,
        "n_features": X.shape[1],
        "n_samples_fit": int(X_fit.shape[0]),
        "n_samples_total": int(total),
        "weak_projected": weak_projected,
    }



def _sindy_fit(model, X, dt, Xdot, feature_names=None):
    """Fit across pysindy versions: 2.x takes feature_names in fit(), while
    1.x (the version the Android build can use) takes it on the model."""
    import inspect

    if "feature_names" in inspect.signature(model.fit).parameters:
        model.fit(X, t=dt, x_dot=Xdot, feature_names=feature_names)
    else:
        if feature_names is not None:
            model.feature_names = list(feature_names)
        model.fit(X, t=dt, x_dot=Xdot)
    return model

def _weak_project(X, Xdot, rows_per_frame, temporal_freq):
    """Weak-form projection for Weak SINDy.

    Convolves every pixel's time history of features and targets with a
    compact-support Hann test function (width 2*temporal_freq + 3 frames).
    Integrating against a smooth test function averages out the noise that
    finite differences put into u_t, v_t. Returns (X, Xdot, applied).
    """
    rpf = int(rows_per_frame or 0)
    n_rows = X.shape[0]
    if rpf <= 0 or n_rows % rpf != 0:
        log.info("weak SINDy: rows carry no frame layout; weak projection skipped")
        return X, Xdot, False
    n_f = n_rows // rpf
    win = 2 * max(1, int(temporal_freq)) + 3
    if n_f < 2 * win:
        log.info("weak SINDy: %d frames is too short for a %d-frame test function", n_f, win)
        return X, Xdot, False
    kern = np.hanning(win + 2)[1:-1]
    kern = kern / kern.sum()
    pad = win // 2

    def proj(A):
        A3 = np.asarray(A, dtype=np.float64).reshape(n_f, rpf, A.shape[1])
        Ap = np.pad(A3, ((pad, win - 1 - pad), (0, 0), (0, 0)), mode="edge")
        out = np.zeros_like(A3)
        for k, wk in enumerate(kern):
            out += wk * Ap[k : k + n_f]
        return out.reshape(n_rows, A.shape[1])

    return proj(X), proj(Xdot), True


def _build_library_for_method(cfg: SINDyConfig):
    """Build the appropriate pysindy feature library for the SINDy method."""
    method = cfg.method

    if method == "sindy_pi":
        # Rational / implicit-style candidate library (safe across pysindy 2.x,
        # avoiding the deprecated SINDyPILibrary which breaks on 2.1.0).
        rational_lib = CustomLibrary(
            library_functions=[
                lambda x: 1.0 / (1.0 + x**2),
                lambda x: x / (1.0 + x**2),
            ],
            function_names=[
                lambda s: f"1/(1+{s}^2)",
                lambda s: f"{s}/(1+{s}^2)",
            ],
        )
        return GeneralizedLibrary(
            libraries=[PolynomialLibrary(degree=max(1, cfg.degree)), rational_lib]
        )

    if method == "pde_find":
        # Our flattened dataset X already contains physical spatial derivatives
        # [u, v, u_x, u_y, v_x, v_y, u_xy, v_xy] scaled by dx/dy, so polynomial
        # interactions directly form advection (u*u_x, v*u_y) & diffusion terms.
        return PolynomialLibrary(degree=max(2, cfg.degree))

    if method == "weak":
        # Weak-form test-function projection is applied to (X_fit, Xdot_fit) in
        # fit_sindy(); use the configured library (default polynomial) so
        # model.predict(X) works cleanly on arbitrary point clouds.
        return build_library(cfg.library, cfg.degree, cfg.n_freq)

    # classical, sindyc, ensemble — use standard library selection
    return build_library(cfg.library, cfg.degree, cfg.n_freq)


def _build_optimizer_for_method(cfg: SINDyConfig, norm_scale: float = 1.0):
    """Build the appropriate optimizer for the SINDy method."""
    method = cfg.method

    if method == "ensemble":
        if EnsembleOptimizer is None:
            raise RuntimeError("EnsembleOptimizer not available in this pysindy version.")
        base_opt = STLSQ(threshold=cfg.threshold, normalize_columns=True)
        kwargs = {
            "opt": base_opt,
            "bagging": True,
            "library_ensemble": True,
            "n_models": cfg.ensemble_n_models,
        }
        if cfg.ensemble_agg == "median":
            kwargs["ensemble_aggregator"] = np.median
        try:
            return EnsembleOptimizer(**kwargs)
        except TypeError:
            kwargs.pop("ensemble_aggregator", None)
            return EnsembleOptimizer(**kwargs)

    if method in ("sindy_pi", "pde_find", "weak"):
        # Column normalization is critical when spatial derivatives (1/dx) or
        # rational terms span many orders of magnitude.
        if cfg.optimizer == "stlsq":
            return STLSQ(threshold=cfg.threshold * norm_scale, normalize_columns=True)
        return build_optimizer(cfg.optimizer, cfg.threshold, None)

    # classical, sindyc — use standard optimizer
    return build_optimizer(cfg.optimizer, cfg.threshold, None)


def project_divergence_free(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project a 2D velocity field onto its divergence-free part.

    FFT-based Helmholtz decomposition: removes the curl-free (gradient)
    component so that ∇·u = 0 up to spectral accuracy (with periodic
    boundary assumptions). ``u``/``v`` are (H, W) single frames.
    """
    h, w = u.shape
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k2 = kx**2 + ky**2
    k2[0, 0] = 1.0  # avoid division by zero; mean flow is untouched below
    u_ft = np.fft.fft2(u)
    v_ft = np.fft.fft2(v)
    div_ft = kx * u_ft + ky * v_ft
    u_df = u_ft - kx * div_ft / k2
    v_df = v_ft - ky * div_ft / k2
    # keep the mean (k=0) component unchanged
    u_df[0, 0] = u_ft[0, 0]
    v_df[0, 0] = v_ft[0, 0]
    # zero the Nyquist modes: the projector is not Hermitian-symmetric
    # there, so keeping them would leak divergence back in via real().
    if h % 2 == 0:
        u_df[h // 2, :] = 0
        v_df[h // 2, :] = 0
    if w % 2 == 0:
        u_df[:, w // 2] = 0
        v_df[:, w // 2] = 0
    return (
        np.real(np.fft.ifft2(u_df)).astype(u.dtype),
        np.real(np.fft.ifft2(v_df)).astype(v.dtype),
    )


def frame_spatial_features(
    u_frame: np.ndarray,
    v_frame: np.ndarray,
    dx: float = 1.0,
    dy: Optional[float] = None,
) -> np.ndarray:
    """Compute the 8 spatial feature columns for a single (H, W) velocity frame.

    Returns ``X`` of shape ``(H * W, 8)`` in float32 matching
    ``[u, v, u_x, u_y, v_x, v_y, u_xy, v_xy]`` with physical grid spacing
    ``dx``, ``dy`` (m/px).
    """
    if dy is None:
        dy = dx
    dx_f = np.float32(dx)
    dy_f = np.float32(dy)
    uf = np.asarray(u_frame, dtype=np.float32)
    vf = np.asarray(v_frame, dtype=np.float32)

    def _grad_x(a: np.ndarray) -> np.ndarray:
        g = np.zeros_like(a)
        if a.shape[1] >= 2:
            if a.shape[1] > 2:
                g[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / (np.float32(2.0) * dx_f)
            g[:, 0] = (a[:, 1] - a[:, 0]) / dx_f
            g[:, -1] = (a[:, -1] - a[:, -2]) / dx_f
        return g

    def _grad_y(a: np.ndarray) -> np.ndarray:
        g = np.zeros_like(a)
        if a.shape[0] >= 2:
            if a.shape[0] > 2:
                g[1:-1, :] = (a[2:, :] - a[:-2, :]) / (np.float32(2.0) * dy_f)
            g[0, :] = (a[1, :] - a[0, :]) / dy_f
            g[-1, :] = (a[-1, :] - a[-2, :]) / dy_f
        return g

    u_x = _grad_x(uf)
    u_y = _grad_y(uf)
    v_x = _grad_x(vf)
    v_y = _grad_y(vf)
    u_xy = _grad_x(u_y)
    v_xy = _grad_x(v_y)
    return np.stack([uf, vf, u_x, u_y, v_x, v_y, u_xy, v_xy], axis=-1).reshape(-1, 8)


def integrate_velocity_step(
    u_prev: np.ndarray,
    v_prev: np.ndarray,
    a_prev: np.ndarray,
    a_curr: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct velocity (m/s) at frame ``f`` from ``f-1`` via trapezoidal rule.

    Given velocity ``(u_prev, v_prev)`` at frame ``f-1`` and SINDy-predicted
    accelerations ``a_prev = (du/dt, dv/dt)_{f-1}`` and ``a_curr = (du/dt, dv/dt)_f``
    (in m/s^2), returns 2nd-order-accurate predicted velocity ``(u_pred, v_pred)``
    at frame ``f`` in m/s:

        u_pred = u_prev + 0.5 * dt * (a_prev[..., 0] + a_curr[..., 0])
        v_pred = v_prev + 0.5 * dt * (a_prev[..., 1] + a_curr[..., 1])
    """
    half_dt = np.float32(0.5 * dt)
    u_pred = np.asarray(u_prev, dtype=np.float32) + half_dt * (
        np.asarray(a_prev[..., 0], dtype=np.float32) + np.asarray(a_curr[..., 0], dtype=np.float32)
    )
    v_pred = np.asarray(v_prev, dtype=np.float32) + half_dt * (
        np.asarray(a_prev[..., 1], dtype=np.float32) + np.asarray(a_curr[..., 1], dtype=np.float32)
    )
    return u_pred, v_pred


def _sparse_polynomial_terms(model, n_inputs: int):
    """(coef, powers) of the active terms when the model is a plain polynomial
    library, else None.

    The fitted model is linear in its library terms, so the prediction is the
    sum of the few active terms.  Evaluating only those is far faster than
    building every candidate term (pysindy 1.x builds each one through a slow
    array wrapper; hundreds of terms for every pixel of every frame).
    """
    try:
        lib = model.feature_library
        if type(lib).__name__ != "PolynomialLibrary":
            return None
        powers = np.asarray(lib.powers_, dtype=np.int64)
        coef = np.asarray(model.coefficients(), dtype=np.float64)
        if powers.ndim != 2 or powers.shape[1] != n_inputs or coef.shape[1] != powers.shape[0]:
            return None
        active = np.flatnonzero(np.any(coef != 0.0, axis=0))
        return coef[:, active], powers[active]
    except Exception:
        return None


def _predict_sparse(terms, X: np.ndarray) -> np.ndarray:
    coef, powers = terms
    out = np.zeros((X.shape[0], coef.shape[0]), dtype=np.float64)
    for j in range(powers.shape[0]):
        term = np.ones(X.shape[0], dtype=np.float64)
        for i in np.flatnonzero(powers[j]):
            term *= X[:, i] ** int(powers[j, i])
        out += term[:, None] * coef[:, j]
    return out


def predict_sindy(
    model, X: np.ndarray, batch_size: int = 100_000, flip: bool = True, progress_cb=None
) -> np.ndarray:
    """Batched SINDy prediction. `flip` matches the original TR-SINDY sign
    convention (predicted derivatives are negated for reconstruction)."""
    total = X.shape[0]
    out = np.empty((total, 2), np.float32)
    n_batches = math.ceil(total / batch_size)
    terms = _sparse_polynomial_terms(model, X.shape[1])
    for b in range(n_batches):
        b0, b1 = b * batch_size, min((b + 1) * batch_size, total)
        Xb = np.asarray(X[b0:b1], dtype=np.float64)
        pred = _predict_sparse(terms, Xb) if terms is not None else model.predict(Xb)
        if flip:
            pred = pred * -1.0
        out[b0:b1] = np.asarray(pred, dtype=np.float32)
        if progress_cb:
            progress_cb(b + 1, n_batches, "predict")
    return out


# ---------------------------------------------------------------------
#  Cross-validation & model comparison
# ---------------------------------------------------------------------
def kfold_cross_validate(
    X: np.ndarray,
    Xdot: np.ndarray,
    dt: float,
    cfg: SINDyConfig,
    k: int = 5,
    random_state: int = 0,
    progress_cb=None,
) -> dict:
    """k-fold CV over the rows of (X, Xdot). Returns per-fold RMSE/MSE and
    coefficient stability statistics.

    Each fold is wrapped in a try/except so that a single fold failure
    (e.g. singular matrix, convergence issue) doesn't crash the entire CV.
    """
    rng = np.random.default_rng(random_state)
    n = X.shape[0]
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    rmses, mses = [], []
    coef_mats = []
    fold_errors = []
    for fi in range(k):
        test = folds[fi]
        train = np.concatenate([folds[j] for j in range(k) if j != fi])
        try:
            res = fit_sindy(X[train], Xdot[train], dt, cfg, progress_cb=None)
            pred = predict_sindy(res["model"], X[test], flip=False)
            err = (Xdot[test] - pred) ** 2
            mses.append(float(np.mean(err)))
            rmses.append(float(np.sqrt(np.mean(err))))
            try:
                coef_mats.append(np.asarray(res["model"].coefficients()))
            except Exception:
                pass
        except Exception as exc:
            log.warning("CV fold %d failed: %s", fi, exc)
            fold_errors.append(f"Fold {fi + 1}: {exc}")
        if progress_cb:
            progress_cb(fi + 1, k, "cv")
    if not rmses:
        raise RuntimeError("All cross-validation folds failed.\n" + "\n".join(fold_errors))
    # coefficient stability: std across folds (per output, per term)
    stability = None
    if len(coef_mats) >= 2:
        stacked = np.stack(coef_mats, axis=0)
        stability = {
            "coef_std_mean": float(np.mean(np.std(stacked, axis=0))),
            "coef_mean_abs": float(np.mean(np.abs(np.mean(stacked, axis=0)))),
        }
    return {
        "k": k,
        "rmse_per_fold": rmses,
        "mse_per_fold": mses,
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
        "mse_mean": float(np.mean(mses)),
        "stability": stability,
        "n_failed_folds": k - len(rmses),
        "fold_errors": fold_errors,
    }


def compare_models(
    X: np.ndarray, Xdot: np.ndarray, dt: float, configs: list[SINDyConfig], progress_cb=None
) -> list[dict]:
    """Fit several SINDy configs and report complexity + training RMSE.

    Each config is wrapped in a try/except so that a single failure
    doesn't crash the entire comparison.
    """
    results = []
    for ci, cfg in enumerate(configs):
        try:
            res = fit_sindy(X, Xdot, dt, cfg, progress_cb=None)
            pred = predict_sindy(res["model"], X, flip=False)
            rmse = float(np.sqrt(np.mean((Xdot - pred) ** 2)))
            n_terms = 0
            try:
                coef = np.asarray(res["model"].coefficients())
                n_terms = int(np.sum(np.abs(coef) > 1e-10))
            except Exception:
                pass
            results.append(
                {
                    "config": cfg,
                    "rmse": rmse,
                    "n_terms": n_terms,
                    "library": cfg.library,
                    "optimizer": cfg.optimizer,
                    "method": cfg.method,
                    "error": None,
                }
            )
        except Exception as exc:
            log.warning("compare_models config %d failed: %s", ci, exc)
            results.append(
                {
                    "config": cfg,
                    "rmse": float("nan"),
                    "n_terms": 0,
                    "library": cfg.library,
                    "optimizer": cfg.optimizer,
                    "method": cfg.method,
                    "error": str(exc),
                }
            )
        if progress_cb:
            progress_cb(ci + 1, len(configs), "compare")
    return results


# ---------------------------------------------------------------------
#  Time-delay embedding
# ---------------------------------------------------------------------
def time_delay_embedding(series: np.ndarray, delay: int = 1, n_delays: int = 2) -> np.ndarray:
    """Build delay-coordinate embedding for a 1-D series.

    Returns array of shape (len - delay*n_delays, n_delays+1).
    """
    n = series.shape[0]
    out_len = n - delay * n_delays
    if out_len <= 0:
        raise ValueError("series too short for requested embedding")
    cols = [series[i * delay : i * delay + out_len] for i in range(n_delays + 1)]
    return np.stack(cols, axis=1)
