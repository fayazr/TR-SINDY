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
