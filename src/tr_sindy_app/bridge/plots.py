"""Daylight-styled matplotlib field plot renderers for the Godot bridge.

Matches the FieldForge daylight design system:
- Background: #FFFFFF
- Ink axes & text: #0E1116 / #4B5562
- Hairline grid: #E1E6EA
- Colour reserved for physics: Turbo, RdBu_r, inferno colormaps.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .. import analysis

INK = "#0E1116"
TEXT_2 = "#4B5562"
TEXT_3 = "#68717D"
BORDER = "#E1E6EA"
PANEL = "#FFFFFF"
ACCENT_BLUE = "#2F6BD8"
ACCENT_ORANGE = "#D9480F"


def apply_daylight_style() -> None:
    """Configure matplotlib rcParams to match the FieldForge daylight tokens."""
    plt.rcParams.update(
        {
            "figure.facecolor": PANEL,
            "axes.facecolor": PANEL,
            "savefig.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.9,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelsize": 9.5,
            "xtick.color": TEXT_3,
            "ytick.color": TEXT_3,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "grid.color": BORDER,
            "grid.linewidth": 0.7,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["Urbanist", "Inter", "DejaVu Sans", "sans-serif"],
            "legend.frameon": True,
            "legend.facecolor": PANEL,
            "legend.edgecolor": BORDER,
            "legend.fontsize": 8.5,
        }
    )


def _save_fig(fig: plt.Figure, out_path: str, dpi: int = 140) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor=PANEL)
    plt.close(fig)
    return out_path


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)


def _extent(h: int, w: int, mpp: float) -> list[float]:
    return [0.0, float(w) * mpp, float(h) * mpp, 0.0]


def render_quiver(
    out_path: str,
    frame: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    pred_u: Optional[np.ndarray],
    pred_v: Optional[np.ndarray],
    mpp: float,
    frame_idx: int,
    scale: float = 1.0,
) -> dict[str, Any]:
    apply_daylight_style()
    h, w = u.shape
    step = max(min(h, w) // 24, 2)
    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    xg, yg = np.meshgrid(xs, ys)
    ext = _extent(h, w, mpp)

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.imshow(frame, cmap="gray", origin="upper", extent=ext, alpha=0.82)
    ref_mag = float(np.nanpercentile(np.hypot(u, v), 95))
    if pred_u is not None and pred_v is not None:
        p95 = float(np.nanpercentile(np.hypot(pred_u, pred_v), 95))
        if np.isfinite(p95):
            ref_mag = max(ref_mag if np.isfinite(ref_mag) else 0.0, p95)
    if not np.isfinite(ref_mag) or ref_mag <= 0.0:
        ref_mag = 1.0
    # With scale_units="xy", arrow length in meters is |V| / q_scale.
    # Scale ref_mag to ~1.35 grid spacings so arrows stay legible for any mpp.
    target_len = max(step * mpp * 1.35 * max(scale, 0.05), 1e-9)
    q_scale = max(ref_mag / target_len, 1e-9)
    ax.quiver(
        xg * mpp,
        yg * mpp,
        u[ys[:, None], xs[None, :]],
        v[ys[:, None], xs[None, :]],
        color=ACCENT_BLUE,
        angles="xy",
        scale_units="xy",
        scale=q_scale,
        width=0.0050,
        label="Optical flow",
    )
    if pred_u is not None and pred_v is not None:
        ax.quiver(
            xg * mpp,
            yg * mpp,
            pred_u[ys[:, None], xs[None, :]],
            pred_v[ys[:, None], xs[None, :]],
            color=ACCENT_ORANGE,
            angles="xy",
            scale_units="xy",
            scale=q_scale,
            width=0.0034,
            alpha=0.85,
            label="SINDy prediction",
        )
    ax.set_title(f"Velocity quiver overlay · Frame {frame_idx + 1}", loc="left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right")
    _clean_axes(ax)
    _save_fig(fig, out_path)
    mag = analysis.velocity_magnitude(u, v)
    mag_lo = float(np.nanmin(mag)) if np.any(np.isfinite(mag)) else 0.0
    mag_hi = float(np.nanmax(mag)) if np.any(np.isfinite(mag)) else 1.0
    return {
        "png": out_path,
        "legend": {
            "title": "Velocity magnitude |V|",
            "unit": "m/s",
            "lo": mag_lo,
            "hi": mag_hi,
            "mode": 2,
        },
    }


def render_scalar_field(
    out_path: str,
    field: np.ndarray,
    title: str,
    unit: str,
    mpp: float,
    cmap: str = "turbo",
    symmetric: bool = False,
    legend_mode: int = 2,
    contour_lines: bool = False,
) -> dict[str, Any]:
    apply_daylight_style()
    h, w = field.shape
    ext = _extent(h, w, mpp)
    if np.any(np.isfinite(field)):
        lo = float(np.nanpercentile(field, 2))
        hi = float(np.nanpercentile(field, 98))
    else:
        lo, hi = 0.0, 1.0
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi):
        hi = lo + 1.0
    if symmetric:
        lim = max(abs(lo), abs(hi), 1e-9)
        lo, hi = -lim, lim
    elif hi - lo < 1e-12:
        hi = lo + 1.0

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    im = ax.imshow(field, cmap=cmap, origin="upper", extent=ext, vmin=lo, vmax=hi, aspect="auto")
    if contour_lines:
        ys = np.linspace(0, h * mpp, h)
        xs = np.linspace(0, w * mpp, w)
        try:
            ax.contour(xs, ys, field, levels=8, colors=INK, linewidths=0.45, alpha=0.45)
        except Exception:
            pass
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.outline.set_edgecolor(BORDER)
    cbar.ax.tick_params(labelsize=8, colors=TEXT_3)
    if unit:
        cbar.set_label(unit, color=TEXT_2, fontsize=8.5)
    ax.set_title(title, loc="left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    _clean_axes(ax)
    _save_fig(fig, out_path)
    return {
        "png": out_path,
        "legend": {"title": title, "unit": unit, "lo": lo, "hi": hi, "mode": legend_mode},
    }


def render_streamlines(
    out_path: str,
    u: np.ndarray,
    v: np.ndarray,
    mpp: float,
    frame_idx: int,
) -> dict[str, Any]:
    apply_daylight_style()
    u_c = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
    v_c = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    h, w = u_c.shape
    xs = np.linspace(0.0, w * mpp, w)
    ys = np.linspace(0.0, h * mpp, h)
    speed = analysis.velocity_magnitude(u_c, v_c)
    lo = float(np.nanmin(speed))
    hi = float(np.nanmax(speed))
    if hi - lo < 1e-12:
        hi = lo + 1.0

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    if h >= 2 and w >= 2 and hi > 1e-12:
        strm = ax.streamplot(
            xs,
            ys,
            u_c,
            v_c,
            color=speed,
            cmap="turbo",
            density=1.4,
            linewidth=1.1,
            arrowsize=0.9,
        )
        cbar = fig.colorbar(strm.lines, ax=ax, fraction=0.042, pad=0.03)
    else:
        im = ax.imshow(speed, cmap="turbo", origin="upper", extent=_extent(h, w, mpp), vmin=lo, vmax=hi)
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    if h >= 2 and w >= 2 and hi > 1e-12:
        ax.invert_yaxis()
    cbar.outline.set_edgecolor(BORDER)
    cbar.set_label("m/s", color=TEXT_2, fontsize=8.5)
    ax.set_title(f"Streamlines · Frame {frame_idx + 1}", loc="left")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    _clean_axes(ax)
    _save_fig(fig, out_path)
    return {
        "png": out_path,
        "legend": {"title": "Streamlines |V|", "unit": "m/s", "lo": lo, "hi": hi, "mode": 2},
    }


def render_pod_modes(
    out_path: str,
    pod_res: dict[str, Any],
    mpp: float,
) -> dict[str, Any]:
    apply_daylight_style()
    modes = pod_res["modes"]
    if "energy_fraction" in pod_res:
        energy = np.asarray(pod_res["energy_fraction"], dtype=np.float64)
    else:
        raw = np.maximum(np.asarray(pod_res.get("energies", []), dtype=np.float64), 0.0)
        energy = raw / (raw.sum() + 1e-30) if raw.size else raw
    cum = pod_res.get("cumulative", np.cumsum(energy))
    k = min(4, modes.shape[0])
    cols = min(2, k)
    rows = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9.6, 5.8), squeeze=False)
    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        if idx < k:
            m = modes[idx]
            lim = max(float(np.nanpercentile(np.abs(m), 98)), 1e-9)
            ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper")
            pct = float(energy[idx]) * 100.0 if idx < len(energy) else 0.0
            ax.set_title(f"Mode {idx + 1} ({pct:.1f}% energy)", fontsize=9.5, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            _clean_axes(ax)
        else:
            ax.axis("off")
    fig.suptitle("Proper Orthogonal Decomposition (POD)", x=0.02, ha="left", fontsize=11, fontweight="semibold", color=INK)
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {
        "png": out_path,
        "energy_fraction": [float(x) for x in energy],
        "cumulative_energy": [float(x) for x in cum],
    }


def render_dmd_modes(
    out_path: str,
    dmd_res: dict[str, Any],
    shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    apply_daylight_style()
    modes = np.asarray(dmd_res["modes"])
    eigs = np.asarray(dmd_res["eigenvalues"])
    if modes.ndim == 2 and shape is not None and modes.shape[0] == shape[0] * shape[1]:
        # (H*W, n_modes) -> (n_modes, H, W)
        modes = modes.T.reshape(-1, shape[0], shape[1])
    elif modes.ndim == 3 and shape is not None and modes.shape[:2] == shape:
        # (H, W, n_modes) -> (n_modes, H, W)
        modes = np.moveaxis(modes, -1, 0)
    k = min(3, modes.shape[0]) if modes.ndim == 3 else 0
    fig, axes = plt.subplots(1, k + 1, figsize=(9.6, 4.4))
    if k == 0:
        axes = [axes]
    # First panel: eigenvalue unit circle
    ax0 = axes[0]
    theta = np.linspace(0, 2 * np.pi, 180)
    ax0.plot(np.cos(theta), np.sin(theta), color=BORDER, linewidth=1.2)
    ax0.scatter(np.real(eigs), np.imag(eigs), color=INK, s=28, zorder=3)
    ax0.set_aspect("equal", "box")
    ax0.set_title("DMD spectrum", fontsize=9.5, loc="left")
    ax0.set_xlabel("Re(λ)")
    ax0.set_ylabel("Im(λ)")
    ax0.grid(True, alpha=0.6)
    _clean_axes(ax0)
    for i in range(k):
        ax = axes[i + 1]
        m = np.real(modes[i])
        lim = max(float(np.nanpercentile(np.abs(m), 98)), 1e-9)
        ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper")
        ax.set_title(f"Mode {i + 1}", fontsize=9.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        _clean_axes(ax)
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {
        "png": out_path,
        "eig_real": [float(x) for x in np.real(eigs)],
        "eig_imag": [float(x) for x in np.imag(eigs)],
    }


def render_ml_comparison(
    out_path: str,
    actual_mag: np.ndarray,
    pred_mag: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    apply_daylight_style()
    diff = np.abs(actual_mag - pred_mag)
    lo = float(min(np.nanmin(actual_mag), np.nanmin(pred_mag))) if (np.any(np.isfinite(actual_mag)) and np.any(np.isfinite(pred_mag))) else 0.0
    hi = float(max(np.nanmax(actual_mag), np.nanmax(pred_mag))) if (np.any(np.isfinite(actual_mag)) and np.any(np.isfinite(pred_mag))) else 1.0
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi - lo < 1e-12:
        hi = lo + 1.0

    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.2))
    titles = ["Optical flow |V|", f"{model_name} |V|", "Absolute error"]
    fields = [actual_mag, pred_mag, diff]
    cmaps = ["turbo", "turbo", "inferno"]
    for ax, t, fld, cm in zip(axes, titles, fields, cmaps):
        vmin = 0.0 if cm == "inferno" else lo
        vmax = max(float(np.nanmax(diff)), 1e-9) if cm == "inferno" else hi
        im = ax.imshow(fld, cmap=cm, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_title(t, fontsize=9.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        _clean_axes(ax)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_edgecolor(BORDER)
        cb.ax.tick_params(labelsize=7.5, colors=TEXT_3)
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {"png": out_path}


def _bilinear_sample(field: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation on a 2D array at pixel coords (px, py)."""
    h, w = field.shape
    x = np.clip(px, 0.0, max(float(w - 1), 0.0))
    y = np.clip(py, 0.0, max(float(h - 1), 0.0))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0
    wy = y - y0
    f00 = field[y0, x0]
    f10 = field[y0, x1]
    f01 = field[y1, x0]
    f11 = field[y1, x1]
    return (
        (1.0 - wx) * (1.0 - wy) * f00
        + wx * (1.0 - wy) * f10
        + (1.0 - wx) * wy * f01
        + wx * wy * f11
    )


def render_tracers(
    out_path: str,
    frame: np.ndarray,
    u_mm: np.ndarray,
    v_mm: np.ndarray,
    mpp: float,
    fps: float,
    frame_idx: int,
    n_particles: int = 120,
) -> dict[str, Any]:
    """Advect a seeded grid of virtual Lagrangian tracer particles via RK2 from frame 0 to frame_idx."""
    apply_daylight_style()
    n_frames, h, w = u_mm.shape
    target_f = max(0, min(int(frame_idx), n_frames - 1))
    dt = 1.0 / max(float(fps), 1e-6)
    mpp_safe = max(float(mpp), 1e-9)

    # Seed a clean ~120-particle rake/grid preserving aspect ratio
    aspect = float(w) / max(float(h), 1.0)
    ny = max(4, int(round(np.sqrt(max(n_particles, 16) / max(aspect, 0.25)))))
    nx = max(4, int(round(max(n_particles, 16) / ny)))
    xs0 = np.linspace(0.06 * (w - 1), 0.94 * (w - 1), nx)
    ys0 = np.linspace(0.06 * (h - 1), 0.94 * (h - 1), ny)
    gx, gy = np.meshgrid(xs0, ys0)
    px = gx.ravel().astype(np.float64)
    py = gy.ravel().astype(np.float64)

    max_trail = 18
    start_trail = max(0, target_f - max_trail + 1)
    trail_x: list[np.ndarray] = []
    trail_y: list[np.ndarray] = []
    trail_spd: list[np.ndarray] = []

    def _sample_uv(f_i: int, sx: np.ndarray, sy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uf = np.nan_to_num(np.asarray(u_mm[f_i], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        vf = np.nan_to_num(np.asarray(v_mm[f_i], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return _bilinear_sample(uf, sx, sy), _bilinear_sample(vf, sx, sy)

    u_cur, v_cur = _sample_uv(0, px, py)
    spd_cur = np.hypot(u_cur, v_cur)
    if 0 >= start_trail:
        trail_x.append(px.copy())
        trail_y.append(py.copy())
        trail_spd.append(spd_cur.copy())

    for f in range(target_f):
        k1_u, k1_v = u_cur, v_cur
        # Midpoint (RK2) in pixel coordinates: dx_px = u [m/s] * dt [s] / mpp [m/px]
        mid_x = np.clip(px + 0.5 * k1_u * dt / mpp_safe, 0.0, max(float(w - 1), 0.0))
        mid_y = np.clip(py + 0.5 * k1_v * dt / mpp_safe, 0.0, max(float(h - 1), 0.0))
        f_next = min(f + 1, n_frames - 1)
        u_mid0, v_mid0 = _sample_uv(f, mid_x, mid_y)
        u_mid1, v_mid1 = _sample_uv(f_next, mid_x, mid_y)
        k2_u = 0.5 * (u_mid0 + u_mid1)
        k2_v = 0.5 * (v_mid0 + v_mid1)
        px = np.clip(px + k2_u * dt / mpp_safe, 0.0, max(float(w - 1), 0.0))
        py = np.clip(py + k2_v * dt / mpp_safe, 0.0, max(float(h - 1), 0.0))
        u_cur, v_cur = _sample_uv(f_next, px, py)
        spd_cur = np.hypot(u_cur, v_cur)
        if f + 1 >= start_trail:
            trail_x.append(px.copy())
            trail_y.append(py.copy())
            trail_spd.append(spd_cur.copy())

    tx = np.stack(trail_x, axis=0) * mpp_safe  # (L, P) in meters
    ty = np.stack(trail_y, axis=0) * mpp_safe
    tspd = np.stack(trail_spd, axis=0)

    finite_spd = tspd[np.isfinite(tspd)]
    if finite_spd.size > 0:
        lo = float(np.percentile(finite_spd, 2))
        hi = float(np.percentile(finite_spd, 98))
    else:
        lo, hi = 0.0, 1.0
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi - lo < 1e-12:
        hi = lo + 1.0

    ext = _extent(h, w, mpp_safe)
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.imshow(frame, cmap="gray", origin="upper", extent=ext, alpha=0.78)

    cmap_obj = plt.get_cmap("turbo")
    norm = plt.Normalize(vmin=lo, vmax=hi)

    # Render smooth turbo-colored Lagrangian trails
    if tx.shape[0] >= 2:
        segs = []
        seg_vals = []
        seg_alphas = []
        n_steps = tx.shape[0] - 1
        for k in range(n_steps):
            alpha_k = 0.25 + 0.70 * ((k + 1) / float(n_steps))
            p0 = np.column_stack([tx[k], ty[k]])
            p1 = np.column_stack([tx[k + 1], ty[k + 1]])
            for p_idx in range(tx.shape[1]):
                segs.append([p0[p_idx], p1[p_idx]])
                seg_vals.append(float(tspd[k + 1, p_idx]))
                seg_alphas.append(alpha_k)
        if segs:
            rgba = cmap_obj(norm(np.asarray(seg_vals, dtype=np.float64)))
            rgba[:, 3] = np.asarray(seg_alphas, dtype=np.float64)
            lc = LineCollection(segs, colors=rgba, linewidths=1.7, capstyle="round", zorder=3)
            ax.add_collection(lc)

    # Glowing particle heads (soft outer halo + crisp turbo core)
    head_x = tx[-1]
    head_y = ty[-1]
    head_s = tspd[-1]
    ax.scatter(
        head_x,
        head_y,
        c=head_s,
        cmap="turbo",
        norm=norm,
        s=58,
        alpha=0.28,
        edgecolors="none",
        zorder=4,
    )
    sc = ax.scatter(
        head_x,
        head_y,
        c=head_s,
        cmap="turbo",
        norm=norm,
        s=20,
        alpha=0.95,
        edgecolors="#FFFFFF",
        linewidths=0.45,
        zorder=5,
    )

    cbar = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.03)
    cbar.outline.set_edgecolor(BORDER)
    cbar.ax.tick_params(labelsize=8, colors=TEXT_3)
    cbar.set_label("m/s", color=TEXT_2, fontsize=8.5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_title(
        f"Virtual tracers (Lagrangian, {head_x.size} particles) · Frame {target_f + 1}",
        loc="left",
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    _clean_axes(ax)
    _save_fig(fig, out_path)
    return {
        "png": out_path,
        "n_particles": int(head_x.size),
        "legend": {
            "title": "Tracer speed |V|",
            "unit": "m/s",
            "lo": lo,
            "hi": hi,
            "mode": 2,
        },
    }


# ---------------------------------------------------------------------
#  Uncertainty quantification & out-of-distribution plots
# ---------------------------------------------------------------------
def _shade_split(ax: plt.Axes, rel: dict[str, Any]) -> None:
    """Grey background over the held-out test frames, with a label."""
    test = rel.get("test_frames") or []
    if test:
        x0 = test[0] + 0.5  # frames are plotted 1-based
        x1 = test[-1] + 1.5
        ax.axvspan(x0, x1, color="#EEF1F4", zorder=0, lw=0)
        ax.text(x0 + 0.3, 0.97, "held-out test frames", transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=TEXT_3, va="top")


def render_uq_timeline(out_path: str, rel: dict[str, Any]) -> dict[str, Any]:
    """Per-frame prediction error against the calibrated 95 % band, and coverage."""
    apply_daylight_style()
    pf = rel["per_frame"]
    fr = np.asarray(pf["frame"])[1:]
    rmse = np.asarray(pf["rmse"])[1:]
    band = np.asarray(pf["band"])[1:]
    cov = np.asarray(pf["coverage"])[1:] * 100.0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for ax in (a1, a2):
        _shade_split(ax, rel)
        _clean_axes(ax)
        ax.grid(True, axis="y")
    a1.fill_between(fr, 0, band, color=ACCENT_BLUE, alpha=0.18, lw=0, label="95% band radius (mean)")
    a1.plot(fr, band, color=ACCENT_BLUE, lw=1.2)
    a1.plot(fr, rmse, color=INK, lw=1.5, label="prediction RMSE (ensemble mean)")
    calib = [f + 1 for f in rel.get("calib_frames", [])]
    if calib:
        a1.plot(calib, np.interp(calib, fr, rmse), "o", ms=3.5, color=ACCENT_BLUE, label="calibration frames")
    a1.set_ylabel("m/s")
    a1.set_title("1-step prediction error and calibrated 95% uncertainty band", loc="left")
    a1.legend(loc="lower left", fontsize=7.5, ncol=3)
    a1.set_ylim(bottom=0)
    a2.bar(fr, cov, color=ACCENT_BLUE, alpha=0.55, width=0.8)
    a2.axhline(95, color=ACCENT_ORANGE, lw=1.1, ls="--")
    tc = rel.get("coverage", {}).get("test")
    note = f"target 95% · test {tc * 100:.0f}%" if tc is not None else "target 95%"
    a2.text(fr[0], 97, note, fontsize=7.5, color=ACCENT_ORANGE, va="bottom")
    a2.set_ylim(min(70.0, float(cov.min()) - 5.0), 102)
    a2.set_ylabel("coverage %")
    a2.set_xlabel("frame")
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {"png": out_path}


def render_uq_coefficients(out_path: str, rel: dict[str, Any], top: int = 14) -> dict[str, Any]:
    """Inclusion probability and 95 % interval of the strongest SINDy terms."""
    apply_daylight_style()
    rows = list(rel.get("coefficients", []))[:top]
    if not rows:
        fig, ax = plt.subplots(figsize=(8.2, 2.0))
        ax.text(0.5, 0.5, "No active terms in the ensemble", ha="center", va="center", color=TEXT_3)
        ax.axis("off")
        _save_fig(fig, out_path)
        return {"png": out_path}
    rows = rows[::-1]
    labels = [f"{r['equation']}: {r['term']}" for r in rows]
    y = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 0.32 * len(rows) + 1.3), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 2]})
    incl = np.array([r["inclusion"] for r in rows]) * 100
    a1.barh(y, incl, color=[ACCENT_BLUE if v >= 80 else "#9DB5E6" for v in incl], height=0.65)
    a1.axvline(80, color=TEXT_3, lw=0.8, ls=":")
    a1.set_xlim(0, 100)
    a1.set_yticks(y)
    a1.set_yticklabels(labels, fontsize=7.5)
    a1.set_xlabel("kept by % of members")
    a1.set_title("Term inclusion", loc="left")
    mean = np.array([r["mean"] for r in rows])
    lo = np.array([r["ci_low"] for r in rows])
    hi = np.array([r["ci_high"] for r in rows])
    colors = [INK if r["sign_stable"] else ACCENT_ORANGE for r in rows]
    for yi, m, l, h, c in zip(y, mean, lo, hi, colors):
        a2.plot([l, h], [yi, yi], color=c, lw=2.2, alpha=0.55, solid_capstyle="round")
        a2.plot([m], [yi], "o", color=c, ms=4)
    a2.axvline(0, color=BORDER, lw=1)
    lim = float(np.max(np.abs(np.concatenate([lo, hi])))) or 1.0
    a2.set_xscale("symlog", linthresh=max(lim * 1e-3, 1e-9))
    a2.set_xlabel("coefficient · 95% interval (orange = sign not stable)")
    a2.set_title("Coefficient uncertainty", loc="left")
    for ax in (a1, a2):
        _clean_axes(ax)
        ax.grid(True, axis="x")
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {"png": out_path}


def render_ood_timeline(out_path: str, rel: dict[str, Any]) -> dict[str, Any]:
    """Share of unfamiliar pixels per frame against the expected and flag levels."""
    apply_daylight_style()
    pf = rel["per_frame"]
    ood = rel["ood"]
    fr = np.asarray(pf["frame"])
    rate = np.asarray(pf["ood_rate"]) * 100
    oor = np.asarray(pf["out_of_range_rate"]) * 100
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    _shade_split(ax, rel)
    ax.plot(fr, rate, color=INK, lw=1.5, label="pixels beyond the 99th-percentile distance")
    ax.plot(fr, oor, color=TEXT_3, lw=1.0, ls="-.", label="pixels outside the training range")
    ax.axhline(ood["expected_rate"] * 100, color=ACCENT_BLUE, lw=1, ls="--", label="expected (1%)")
    ax.axhline(ood["flag_rate"] * 100, color=ACCENT_ORANGE, lw=1.1, ls="--", label="flag level (5%)")
    flagged = ood.get("flagged_frames", [])
    if flagged:
        ax.plot(flagged, rate[np.asarray(flagged) - 1], "o", color=ACCENT_ORANGE, ms=5, label="flagged frame")
    ax.set_ylim(0, max(float(rate.max()), float(oor.max()), ood["flag_rate"] * 100) * 1.25)
    ax.set_xlabel("frame")
    ax.set_ylabel("% of pixels")
    ax.set_title("Out-of-distribution check · features compared with the training frames", loc="left")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    _clean_axes(ax)
    ax.grid(True, axis="y")
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {"png": out_path}


def render_reliability_maps(out_path: str, rel: dict[str, Any], mpp: float) -> dict[str, Any]:
    """Error, 95 % band and OOD distance for one frame, side by side."""
    apply_daylight_style()
    maps = rel["maps"]
    f = int(rel["map_frame"]) + 1
    err, band, dist = maps["error"], maps["band"], maps["distance"]
    h, w = err.shape
    ext = _extent(h, w, mpp)
    vmax = float(np.nanpercentile(np.concatenate([err.ravel(), band.ravel()]), 99.5)) or 1e-9
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.2))
    panels = [
        (err, "Prediction error |e|", "inferno", 0, vmax, "m/s"),
        (band, "95% band radius", "inferno", 0, vmax, "m/s"),
        (dist, "OOD distance", "viridis", 0, max(float(np.nanpercentile(dist, 99.5)), rel["ood"]["threshold"] * 1.2), "Mahalanobis"),
    ]
    for ax, (fld, title, cm, lo, hi, unit) in zip(axes, panels):
        im = ax.imshow(fld, cmap=cm, vmin=lo, vmax=hi, extent=ext, origin="upper")
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        _clean_axes(ax)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_edgecolor(BORDER)
        cb.ax.tick_params(labelsize=7.5, colors=TEXT_3)
        cb.set_label(unit, fontsize=7.5, color=TEXT_3)
    thr = rel["ood"]["threshold"]
    if np.nanmax(dist) > thr:
        yy = np.linspace(ext[3], ext[2], h)
        xx = np.linspace(ext[0], ext[1], w)
        axes[2].contour(xx, yy, dist, levels=[thr], colors=[ACCENT_ORANGE], linewidths=0.9)
    fig.suptitle(f"Frame {f} · orange contour = OOD threshold", fontsize=9, color=TEXT_2, x=0.01, ha="left")
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {"png": out_path}


def render_input_shift(out_path: str, train: dict[str, Any], shift: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Training vs inference |V| distribution and the map of out-of-range pixels."""
    apply_daylight_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [3, 2]})
    edges = np.asarray(train["mag_edges"])
    centers = 0.5 * (edges[1:] + edges[:-1])
    a1.fill_between(centers, 0, train["mag_hist"], color=ACCENT_BLUE, alpha=0.25, lw=0, label="training |V|")
    mag = np.asarray(shift["input_mag"]).ravel()
    top = max(float(edges[-1]), float(np.percentile(mag, 99.9)))
    hist_in, e2 = np.histogram(mag, bins=np.linspace(0, top, 41), density=True)
    a1.plot(0.5 * (e2[1:] + e2[:-1]), hist_in, color=INK if not shift["is_ood"] else ACCENT_ORANGE, lw=1.5, label="this input |V|")
    a1.set_xlabel("|V| (m/s)")
    a1.set_ylabel("density")
    a1.set_title(f"{model_name}: input vs training", loc="left")
    a1.legend(fontsize=7.5)
    _clean_axes(a1)
    a1.grid(True, axis="y")
    mask = np.asarray(shift["outside_mask"], dtype=float)
    a2.imshow(mask, cmap="Oranges", vmin=0, vmax=1.4, origin="upper")
    a2.set_title(f"outside training range: {shift['outside_rate'] * 100:.1f}%", fontsize=9.5, loc="left")
    a2.set_xticks([])
    a2.set_yticks([])
    _clean_axes(a2)
    fig.tight_layout()
    _save_fig(fig, out_path)
    return {"png": out_path}
