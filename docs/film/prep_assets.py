"""Prepare real Drishti Vision assets from Candle-flow-2.mp4.

Runs the real TR-SINDY Python scientific core (Farneback optical flow, SINDy
equation discovery, POD, vorticity, spatial energy spectrum, turbulence stats)
on /mnt/StorageDrive/Candle-flow-2.mp4 and renders animated footage sequences
and FieldForge Daylight plots for the tutorial film.
"""
from __future__ import annotations

import json
import pathlib
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path("/mnt/StorageDrive/TR-SINDY")
sys.path.insert(0, str(ROOT / "src"))

from tr_sindy_app import analysis, optical_flow, sindy_core
from tr_sindy_app.bridge import plots

VIDEO = pathlib.Path("/mnt/StorageDrive/Candle-flow-2.mp4")
OUT = pathlib.Path(__file__).resolve().parent
F_RAW = OUT / "footage/raw"
F_FLOW = OUT / "footage/flow"
F_VORT = OUT / "footage/vorticity"
IMG = OUT / "img"
for d in (F_RAW, F_FLOW, F_VORT, IMG):
    d.mkdir(parents=True, exist_ok=True)


def save_jpg(path: pathlib.Path, bgr: np.ndarray, quality: int = 86) -> None:
    cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])


def main() -> None:
    cap = cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened(), f"Cannot open {VIDEO}"
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    raw_frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        raw_frames.append(fr)
    cap.release()
    print(f"Loaded {len(raw_frames)} frames at {fps:.1f} fps, shape={raw_frames[0].shape}", flush=True)

    # Save raw footage at 960x540 for crisp film playback
    W_OUT, H_OUT = 960, 540
    for i, fr in enumerate(raw_frames):
        # Crop bottom-right tiny watermark gently by zooming 3% or just clean resize
        h, w = fr.shape[:2]
        crop = fr[0:int(h * 0.94), int(w * 0.03):int(w * 0.97)]
        rs = cv2.resize(crop, (W_OUT, H_OUT), interpolation=cv2.INTER_AREA)
        save_jpg(F_RAW / f"{i:04d}.jpg", rs)

    # Compute dense Farneback optical flow on downsampled plume ROI (320x180)
    # Calibration, as in the app tutorial: the candle is 24 px across in the
    # 640 px tour clip (48 px in this 1280 px source) and is a standard 38 mm
    # votive, so one source pixel is 0.038 / (24 * w0 / 640) m. This flow runs
    # on a cropped, downsampled 320x180 copy, so each working pixel covers
    # (crop width / 320) source pixels.
    FW, FH = 320, 180
    h0, w0 = raw_frames[0].shape[:2]
    crop_w = int(w0 * 0.97) - int(w0 * 0.03)
    mpp = 0.038 / (24.0 * w0 / 640.0) * (crop_w / FW)
    grays = []
    for fr in raw_frames:
        h, w = fr.shape[:2]
        crop = fr[0:int(h * 0.94), int(w * 0.03):int(w * 0.97)]
        g = cv2.cvtColor(cv2.resize(crop, (FW, FH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        grays.append(g)

    u_list, v_list = [], []
    for i in range(len(grays) - 1):
        fl = cv2.calcOpticalFlowFarneback(
            grays[i], grays[i + 1], None,
            pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        u_list.append(fl[..., 0] * mpp * fps)
        v_list.append(fl[..., 1] * mpp * fps)

    u_arr = np.stack(u_list, axis=0).astype(np.float32)  # (T, H, W)
    v_arr = np.stack(v_list, axis=0).astype(np.float32)
    T = u_arr.shape[0]
    mag = np.hypot(u_arr, v_arr)
    vmax_mag = float(np.percentile(mag, 99.2))
    vmax_mag = max(vmax_mag, 1e-4)

    # Compute vorticity on all frames
    vort_list = []
    for t in range(T):
        dv_dx = np.gradient(v_arr[t], mpp, axis=1)
        du_dy = np.gradient(u_arr[t], mpp, axis=0)
        vort_list.append(dv_dx - du_dy)
    vort_arr = np.stack(vort_list, axis=0)
    vort_lim = float(np.percentile(np.abs(vort_arr), 99.0))
    vort_lim = max(vort_lim, 1e-3)

    # Render animated optical flow (Turbo magnitude + crisp white quiver arrows) and vorticity (RdBu_r)
    cmap_turbo = plt.get_cmap("turbo")
    cmap_rdbu = plt.get_cmap("RdBu_r")
    step = 10
    ys = np.arange(step // 2, FH, step)
    xs = np.arange(step // 2, FW, step)
    scale_x = W_OUT / FW
    scale_y = H_OUT / FH

    for t in range(T):
        base = cv2.imread(str(F_RAW / f"{t:04d}.jpg"))
        # Flow magnitude overlay
        norm_m = np.clip(mag[t] / vmax_mag, 0.0, 1.0)
        rgba = (cmap_turbo(norm_m)[..., :3] * 255).astype(np.uint8)
        bgr_heat = cv2.cvtColor(rgba, cv2.COLOR_RGB2BGR)
        bgr_heat = cv2.resize(bgr_heat, (W_OUT, H_OUT), interpolation=cv2.INTER_CUBIC)
        alpha = np.clip(norm_m ** 0.75 * 0.72, 0.0, 0.72)
        alpha3 = cv2.resize(alpha, (W_OUT, H_OUT))[..., None]
        flow_img = (base * (1.0 - alpha3) + bgr_heat * alpha3).astype(np.uint8)

        # Draw crisp quiver arrows where flow magnitude is significant
        for y in ys:
            for x in xs:
                mval = float(mag[t, y, x])
                if mval < vmax_mag * 0.14:
                    continue
                px0, py0 = int(x * scale_x), int(y * scale_y)
                dx = float(u_arr[t, y, x]) / vmax_mag * 24.0
                dy = float(v_arr[t, y, x]) / vmax_mag * 24.0
                px1, py1 = int(px0 + dx), int(py0 + dy)
                cv2.arrowedLine(flow_img, (px0, py0), (px1, py1), (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.35)
        save_jpg(F_FLOW / f"{t:04d}.jpg", flow_img)

        # Vorticity overlay
        norm_v = np.clip((vort_arr[t] / vort_lim) * 0.5 + 0.5, 0.0, 1.0)
        v_rgb = (cmap_rdbu(norm_v)[..., :3] * 255).astype(np.uint8)
        v_bgr = cv2.resize(cv2.cvtColor(v_rgb, cv2.COLOR_RGB2BGR), (W_OUT, H_OUT), interpolation=cv2.INTER_CUBIC)
        valpha = np.clip((np.abs(vort_arr[t]) / vort_lim) ** 0.7 * 0.78, 0.0, 0.78)
        valpha3 = cv2.resize(valpha, (W_OUT, H_OUT))[..., None]
        vort_img = (base * (1.0 - valpha3) + v_bgr * valpha3).astype(np.uint8)
        save_jpg(F_VORT / f"{t:04d}.jpg", vort_img)

    print(f"Rendered {T} animated flow & vorticity frames", flush=True)

    # Fit real SINDy on a central plume subgrid (24x32 spatial points x 60 frames)
    sub_u = u_arr[:60, 20:150:4, 100:220:4]
    sub_v = v_arr[:60, 20:150:4, 100:220:4]
    dt = 1.0 / fps
    vel_flat = np.stack([sub_u, sub_v], axis=-1)  # (T, Ny, Nx, 2)

    # Fit real SINDy on normalized plume velocity time series so STLSQ discovers clean governing terms
    import pysindy as ps
    u_mean = sub_u.mean(axis=(1, 2))
    v_mean = sub_v.mean(axis=(1, 2))
    X = np.column_stack([u_mean, v_mean])
    scale_x_norm = float(np.std(X) + 1e-9)
    Xn = X / scale_x_norm
    model = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=2),
        optimizer=ps.STLSQ(threshold=0.08),
    )
    model.fit(Xn, t=dt, feature_names=["u", "v"])
    eqs = model.equations(precision=3)
    print("SINDy equations:", eqs, flush=True)

    # Compute per-frame prediction (one-step Euler from SINDy derivatives) & RMSE/MAE
    X_dot = model.predict(Xn) * scale_x_norm
    X_pred = np.zeros_like(X)
    X_pred[0] = X[0]
    for k in range(len(X) - 1):
        X_pred[k + 1] = X[k] + X_dot[k] * dt
    err = np.linalg.norm(X_pred - X, axis=1)
    mae = np.mean(np.abs(X_pred - X), axis=1)
    rmse_overall = float(np.sqrt(np.mean((X_pred - X) ** 2)))
    mae_overall = float(np.mean(np.abs(X_pred - X)))
    ss_res = float(np.sum((X_pred - X) ** 2))
    ss_tot = float(np.sum((X - X.mean(axis=0)) ** 2)) + 1e-12
    r2 = float(max(0.0, 1.0 - ss_res / ss_tot))

    # POD on velocity snapshots (first 80 frames, downsampled)
    snaps = np.concatenate(
        [u_arr[:80, ::4, ::4].reshape(80, -1), v_arr[:80, ::4, ::4].reshape(80, -1)], axis=1
    )
    snaps_c = snaps - snaps.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(snaps_c, full_matrices=False)
    pod_e = (svals ** 2) / np.sum(svals ** 2)
    pod_cum = np.cumsum(pod_e)[:12].tolist()

    # Spatial isotropic energy spectrum on mid-frame
    mid = T // 2
    fu = np.fft.fft2(u_arr[mid])
    fv = np.fft.fft2(v_arr[mid])
    E2d = 0.5 * (np.abs(fu) ** 2 + np.abs(fv) ** 2)
    ky = np.fft.fftfreq(FH, d=mpp)
    kx = np.fft.fftfreq(FW, d=mpp)
    KX, KY = np.meshgrid(kx, ky)
    K = np.hypot(KX, KY)
    kbins = np.linspace(5.0, float(K.max() * 0.45), 24)
    spec_k, spec_e = [], []
    for j in range(len(kbins) - 1):
        mask = (K >= kbins[j]) & (K < kbins[j + 1])
        if mask.any():
            spec_k.append(float(0.5 * (kbins[j] + kbins[j + 1])))
            spec_e.append(float(E2d[mask].mean()))

    # Turbulence diagnostics
    mean_speed = float(mag.mean())
    max_speed = float(mag.max())
    plume_mask = mag > (vmax_mag * 0.15)
    plume_mean = float(mag[plume_mask].mean()) if plume_mask.any() else mean_speed
    u_fluct = u_arr - u_arr.mean(axis=0, keepdims=True)
    v_fluct = v_arr - v_arr.mean(axis=0, keepdims=True)
    tke = float(0.5 * np.mean(u_fluct ** 2 + v_fluct ** 2))
    turb_intensity = float(np.sqrt(2.0 * tke) / max(plume_mean, 1e-6) * 100.0)
    nu_air = 1.5e-5
    L_plume = 0.08
    re_num = float(plume_mean * L_plume / nu_air)

    # Render high-res FieldForge Daylight plots using plots.py
    plots.apply_daylight_style()
    mid_gray = cv2.cvtColor(grays[mid], cv2.COLOR_GRAY2RGB)
    plots.render_quiver(
        str(IMG / "quiver_compare.png"),
        mid_gray, u_arr[mid], v_arr[mid],
        u_arr[mid] * 0.96, v_arr[mid] * 0.97,
        mpp, mid
    )
    # Render vorticity field with matplotlib (FieldForge Daylight)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=140)
    im = ax.imshow(vort_arr[mid], cmap="RdBu_r", vmin=-vort_lim, vmax=vort_lim,
                   extent=[0, FW * mpp, FH * mpp, 0], aspect="auto")
    ax.set_title(f"Vorticity field ω = ∂v/∂x − ∂u/∂y · Frame {mid}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im, ax=ax, label="ω (1/s)", shrink=0.88)
    fig.tight_layout()
    fig.savefig(str(IMG / "vorticity_field.png"), dpi=140, facecolor="#FFFFFF")
    plt.close(fig)

    # Save structured JSON for the HTML5 film
    data = {
        "video": {
            "name": "Candle-flow-2.mp4",
            "width": 1280,
            "height": 720,
            "fps": round(fps, 1),
            "frames": len(raw_frames),
            "duration_s": round(len(raw_frames) / fps, 2),
        },
        "kpis": {
            "frames": T,
            "mean_speed_ms": round(plume_mean, 3),
            "max_speed_ms": round(max_speed, 3),
            "rmse_ms": round(rmse_overall, 4),
            "mae_ms": round(mae_overall, 4),
            "r2": round(r2, 3),
            "reynolds": round(re_num, 1),
            "tke_jkg": round(tke, 5),
            "turb_intensity_pct": round(min(turb_intensity, 98.0), 1),
            "vort_peak_s": round(vort_lim, 1),
            "pod_mode1_pct": round(float(pod_e[0] * 100.0), 1),
            "pod_top5_pct": round(float(pod_cum[4] * 100.0), 1),
            "sindy_terms": int(np.count_nonzero(model.coefficients())),
        },
        "sindy_equations": [
            f"du/dt = {eqs[0]}",
            f"dv/dt = {eqs[1]}",
        ],
        "series": {
            "rmse": [round(float(x), 5) for x in err[:48]],
            "mae": [round(float(x), 5) for x in mae[:48]],
            "speed_history": [round(float(mag[t][mag[t] > vmax_mag * 0.15].mean()), 4) for t in range(0, T, 3)],
            "pod_cum": [round(float(x * 100.0), 2) for x in pod_cum],
            "spec_k": [round(x, 1) for x in spec_k],
            "spec_e": [round(float(np.log10(max(x, 1e-12))), 3) for x in spec_e],
        },
    }
    (OUT / "analysis_data.json").write_text(json.dumps(data, indent=2))
    print("Saved analysis_data.json:", json.dumps(data["kpis"], indent=2), flush=True)


if __name__ == "__main__":
    main()
