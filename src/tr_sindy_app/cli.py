"""drishti-cli: headless batch processing for Drishti Vision.

The CLI drives exactly the same analysis engine as the desktop app
(:class:`tr_sindy_app.bridge.SindySession`), so optical flow, SINDy fits,
predictions and exports are identical to a GUI run with the same settings.

Examples::

    # one clip
    drishti-cli process clip.mp4 --roi 120,0,436,318 --calib-px 24 --calib-m 0.038

    # several clips with shared settings, each into out/<clip name>/
    drishti-cli process runs/*.mp4 --calib-px 24 --calib-m 0.038 --preset tvl1-turbulent \\
        --export-dir out --formats csv,hdf5,pdf

    # with uncertainty bands and an out-of-distribution check
    drishti-cli process clip.mp4 --calib-px 24 --calib-m 0.038 --uq

    # a wake exported from Gathi Track
    drishti-cli process --wake bubble3.trwake.json

    # many clips with per-clip settings
    drishti-cli batch jobs.json --output results.json

    drishti-cli presets list

``tr-sindy-cli`` is kept as an alias of ``drishti-cli`` for existing scripts.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from typing import Any, Optional

from ._logging import configure_cli_logging, get_logger

log = get_logger("tr_sindy_app.cli")  # stable name, also under `python -m`

PROG = "drishti-cli"

SINDY_METHODS = ["classical", "ensemble", "sindy_pi", "pde_find", "weak", "sindyc"]
LIBRARIES = ["polynomial", "fourier", "combined", "custom", "trig"]
OPTIMIZERS = ["stlsq", "sr3", "frols", "constrained_sr3"]
BACKENDS = ["farneback", "lucas_kanade", "tvl1", "raft", "pwcnet"]

# CLI format name -> (bridge export kind, output name inside the export dir)
FORMATS: dict[str, tuple[str, str]] = {
    "csv": ("csv", "csv"),
    "hdf5": ("hdf5", "result.h5"),
    "netcdf": ("netcdf", "result.nc"),
    "parquet": ("parquet", "result.parquet"),
    "json": ("metadata", "metadata.json"),
    "pdf": ("pdf", "report.pdf"),
    "images": ("images", "frames"),
    "mp4": ("animation", "quiver.mp4"),
}
FORMAT_ALIASES = {"metadata": "json", "h5": "hdf5", "nc": "netcdf", "animation": "mp4"}

# FlowConfig / SINDyConfig keys a job file or flag may set.
FLOW_KEYS = [
    "backend", "multiscale", "multiscale_levels", "temporal_smoothing", "temporal_alpha",
    "temporal_window", "enable_gauss", "gauss_ksize", "gauss_sigma", "enable_nlm", "nlm_h",
    "compute_quality",
]
SINDY_KEYS = [
    "method", "library", "degree", "n_freq", "optimizer", "threshold", "divergence_free",
]


class JobError(RuntimeError):
    """A single job failed; the batch continues with the next one."""


def _parse_roi(s: str) -> list[int]:
    try:
        parts = [int(round(float(x))) for x in s.split(",")]
    except ValueError:
        parts = []
    if len(parts) != 4 or parts[2] <= parts[0] or parts[3] <= parts[1]:
        raise argparse.ArgumentTypeError("--roi must be x1,y1,x2,y2 with x2>x1 and y2>y1")
    return parts


def _parse_formats(raw: Any) -> list[str]:
    """Accept "csv,pdf" or ["csv", "pdf"]; validate and de-duplicate."""
    items = raw if isinstance(raw, (list, tuple)) else str(raw or "").split(",")
    out: list[str] = []
    for item in items:
        name = str(item).strip().lower()
        if not name:
            continue
        name = FORMAT_ALIASES.get(name, name)
        if name not in FORMATS:
            raise JobError(f"unknown export format {item!r} (choose from {', '.join(FORMATS)})")
        if name not in out:
            out.append(name)
    return out


def _json_safe(obj: Any) -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if np is not None and isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if np is not None and isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, float) and obj != obj:  # NaN
        return None
    return obj


def run_job(job: dict[str, Any], work_dir: Optional[str] = None) -> dict[str, Any]:
    """Run one clip through the app's pipeline and write its exports.

    ``job`` keys: ``video`` or ``wake``; ``roi`` (optional, default full frame);
    ``calib_px`` and ``calib_m`` (required unless ``wake``); ``preset``;
    ``optical_flow`` and ``sindy`` dicts; ``predict`` and ``free_rollout``;
    ``formats``; ``export_dir``; ``project`` (save a .trsindy, default True).
    """
    from .bridge import SindySession

    t0 = time.time()
    export_dir = os.path.abspath(str(job.get("export_dir") or "./output"))
    formats = _parse_formats(job.get("formats", "csv,json,pdf"))
    sess = SindySession(temp_dir=work_dir) if work_dir else SindySession()

    def _progress(ev: dict[str, Any]) -> None:
        if ev.get("event") == "progress":
            log.debug("[%s] %s/%s %s", ev.get("job"), ev.get("current"), ev.get("total"),
                      ev.get("stage", ""))

    sess.set_emitter(_progress)
    try:
        if job.get("wake"):
            info = sess.dispatch("load_wake_handoff", {"path": str(job["wake"])})
            video = sess.video_file
            log.info("Wake handoff from %s: %s", info.get("source", "Gathi Track"), video)
        else:
            video = str(job.get("video") or "")
            if not os.path.isfile(video):
                raise JobError(f"video not found: {video!r}")
            if job.get("calib_px") is None or job.get("calib_m") is None:
                raise JobError("calib_px and calib_m are required (pixel length and metres)")
            sess.dispatch("open_video", {"path": video})
            cal: dict[str, Any] = {
                "calib_px": float(job["calib_px"]),
                "calib_m": float(job["calib_m"]),
            }
            if job.get("roi") is not None:
                roi = job["roi"]
                cal["roi_box"] = _parse_roi(roi) if isinstance(roi, str) else [int(v) for v in roi]
            sess.dispatch("set_roi_calibration", cal)

        if job.get("preset"):
            sess.dispatch("load_preset", {"name": str(job["preset"])})
        flow_over = {k: v for k, v in dict(job.get("optical_flow") or {}).items() if v is not None}
        sindy_over = {k: v for k, v in dict(job.get("sindy") or {}).items() if v is not None}
        bad = sorted(set(flow_over) - set(FLOW_KEYS)) + sorted(set(sindy_over) - set(SINDY_KEYS))
        if bad:
            raise JobError(f"unknown setting(s): {', '.join(bad)}")
        sess.flow_cfg.update(flow_over)
        sess.sindy_cfg.update(sindy_over)
        if sess.flow_cfg.get("backend") not in BACKENDS:
            raise JobError(f"unknown optical-flow backend {sess.flow_cfg.get('backend')!r}")
        if sess.sindy_cfg.get("method", "classical") not in SINDY_METHODS:
            raise JobError(f"unknown SINDy method {sess.sindy_cfg.get('method')!r}")

        os.makedirs(export_dir, exist_ok=True)
        log.info("Optical flow (%s) on %s, ROI %s, %.6g m/px",
                 sess.flow_cfg["backend"], os.path.basename(str(video)), sess.roi_box,
                 sess.meters_per_pixel)
        of = sess.dispatch("run_optical_flow", {"config": dict(sess.flow_cfg)})
        log.info("  %d frames, mean |V| %.4g m/s, max %.4g m/s",
                 of["frames"], of["mean_speed"], of["max_speed"])

        log.info("SINDy %s / %s / %s, threshold %g", sess.sindy_cfg.get("method", "classical"),
                 sess.sindy_cfg.get("library"), sess.sindy_cfg.get("optimizer"),
                 float(sess.sindy_cfg.get("threshold", 0.07)))
        sindy = sess.dispatch("run_sindy", {"config": dict(sess.sindy_cfg)})
        log.info("  %d active terms", sindy.get("n_terms", 0))
        for eq in sindy.get("equations", []):
            log.info("  %s", eq)

        prediction: dict[str, Any] = {}
        if job.get("predict", True):
            prediction = sess.dispatch(
                "run_prediction", {"free_rollout": bool(job.get("free_rollout", False))}
            )
            overall = prediction.get("overall", {})
            log.info("  prediction RMSE %.4g m/s%s", float(overall.get("rmse", float("nan"))),
                     " (free rollout)" if prediction.get("free_rollout") else "")
            if prediction.get("diverged"):
                log.warning("  free rollout diverged")

        rel: dict[str, Any] = {}
        if job.get("uq"):
            uq = job["uq"] if isinstance(job["uq"], dict) else {}
            log.info("Uncertainty & OOD: %d-member ensemble, %.0f%% training frames",
                     int(uq.get("n_models", 8)), 100 * float(uq.get("train_fraction", 0.7)))
            rel = sess.dispatch("run_reliability", dict(uq))
            log.info("  %s", rel.get("summary", ""))
            uq_dir = os.path.join(export_dir, "uncertainty")
            os.makedirs(uq_dir, exist_ok=True)
            for key, name in (("timeline_png", "uq_timeline.png"), ("coefficients_png", "uq_coefficients.png"),
                              ("ood_png", "ood_timeline.png"), ("maps_png", "uq_ood_maps.png")):
                if rel.get(key) and os.path.exists(rel[key]):
                    shutil.copyfile(rel[key], os.path.join(uq_dir, name))
            with open(os.path.join(uq_dir, "reliability.json"), "w", encoding="utf-8") as fh:
                json.dump(_json_safe({k: v for k, v in rel.items() if not k.endswith("_png")}), fh, indent=2)

        written: dict[str, str] = {}
        failed: dict[str, str] = {}
        for fmt in formats:
            kind, name = FORMATS[fmt]
            out_path = os.path.join(export_dir, name)
            try:
                sess.dispatch("export_data", {"kind": kind, "path": out_path})
                written[fmt] = out_path
            except Exception as exc:  # keep the other formats
                failed[fmt] = str(exc)
                log.error("  %s export failed: %s", fmt, exc)

        project_path = ""
        if job.get("project", True):
            project_path = os.path.join(export_dir, "project.trsindy")
            sess.dispatch("save_project", {"path": project_path, "bundle_mmaps": True})

        summary = {
            "video": video,
            "status": "ok" if not failed else "partial",
            "export_dir": export_dir,
            "roi_box": sess.roi_box,
            "meters_per_pixel": sess.meters_per_pixel,
            "optical_flow": {
                "config": dict(sess.flow_cfg),
                "frames": of.get("frames"),
                "fps": of.get("fps"),
                "mean_speed": of.get("mean_speed"),
                "max_speed": of.get("max_speed"),
            },
            "sindy": {
                "config": dict(sess.sindy_cfg),
                "n_terms": sindy.get("n_terms"),
                "equations": sindy.get("equations", []),
            },
            "prediction": {
                "free_rollout": prediction.get("free_rollout"),
                "diverged": prediction.get("diverged"),
                "metrics": prediction.get("overall", {}),
            },
            "uncertainty": {
                "summary": rel.get("summary"),
                "coverage": rel.get("coverage"),
                "n_robust_terms": rel.get("n_robust_terms"),
                "ood_flagged_frames": (rel.get("ood") or {}).get("flagged_frames"),
            } if rel else None,
            "exports": written,
            "export_errors": failed,
            "project": project_path,
            "seconds": round(time.time() - t0, 1),
        }
        summary = _json_safe(summary)
        with open(os.path.join(export_dir, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        log.info("Wrote %s to %s", ", ".join(written) or "no exports", export_dir)
        return summary
    finally:
        sess.close()


# ---------------------------------------------------------------------------
#  Sub-commands
# ---------------------------------------------------------------------------
def _job_from_args(args, video: Optional[str], export_dir: str) -> dict[str, Any]:
    flow = {
        "backend": args.backend,
        "multiscale": args.multiscale,
        "multiscale_levels": args.multiscale_levels,
        "temporal_smoothing": args.temporal_smoothing,
        "temporal_alpha": args.temporal_alpha,
        "temporal_window": args.temporal_window,
        "enable_gauss": args.gauss,
        "gauss_ksize": args.gauss_ksize,
        "gauss_sigma": args.gauss_sigma,
        "enable_nlm": args.nlm,
        "nlm_h": args.nlm_h,
        "compute_quality": args.quality,
    }
    sindy = {
        "method": args.method,
        "library": args.library,
        "degree": args.degree,
        "n_freq": args.n_freq,
        "optimizer": args.optimizer,
        "threshold": args.threshold,
        "divergence_free": args.divergence_free,
    }
    job: dict[str, Any] = {
        "optical_flow": flow,
        "sindy": sindy,
        "preset": args.preset,
        "formats": args.formats,
        "export_dir": export_dir,
        "predict": not args.no_predict,
        "free_rollout": args.free_rollout,
        "project": not args.no_project,
    }
    if args.uq:
        job["uq"] = {"n_models": args.uq_models, "train_fraction": args.uq_train_fraction}
    if args.wake:
        job["wake"] = args.wake
    else:
        job["video"] = video
        job["roi"] = args.roi
        job["calib_px"] = args.calib_px
        job["calib_m"] = args.calib_m
    return job


def _expand_videos(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat]
        out.extend(h for h in hits if h not in out)
    return out


def _run_many(jobs: list[dict[str, Any]], output: Optional[str]) -> int:
    """Run jobs in order; a failed job is reported and the rest continue.

    Exit code: 0 all ok, 2 some jobs failed or had export errors, 1 all failed.
    """
    results: list[dict[str, Any]] = []
    for i, job in enumerate(jobs, 1):
        label = job.get("video") or job.get("wake") or f"job {i}"
        log.info("=== Job %d/%d: %s ===", i, len(jobs), label)
        try:
            results.append(run_job(job))
        except Exception as exc:
            log.error("Job %d failed: %s", i, exc)
            results.append({"video": label, "status": "failed", "error": str(exc)})
    n_ok = sum(r.get("status") == "ok" for r in results)
    n_part = sum(r.get("status") == "partial" for r in results)
    n_fail = sum(r.get("status") == "failed" for r in results)
    if len(jobs) > 1:
        log.info("Done: %d ok, %d with export errors, %d failed", n_ok, n_part, n_fail)
    if output:
        with open(output, "w", encoding="utf-8") as fh:
            json.dump(_json_safe(results), fh, indent=2)
        log.info("Results written to %s", output)
    if n_fail == 0 and n_part == 0:
        return 0
    return 2 if n_ok + n_part else 1


def cmd_process(args) -> int:
    try:
        _parse_formats(args.formats)
    except JobError as exc:
        raise SystemExit(f"{PROG}: {exc}") from None
    if args.wake:
        if args.videos:
            raise SystemExit(f"{PROG}: give either --wake or video files, not both")
        return _run_many([_job_from_args(args, None, args.export_dir)], args.output)
    if not args.videos:
        raise SystemExit(f"{PROG}: no video given (or use --wake FILE)")
    if args.calib_px is None or args.calib_m is None:
        raise SystemExit(f"{PROG}: --calib-px and --calib-m are required")
    videos = _expand_videos(args.videos)
    if not videos:
        raise SystemExit(f"{PROG}: no files match {' '.join(args.videos)}")
    jobs = []
    for v in videos:
        out = args.export_dir
        if len(videos) > 1:
            out = os.path.join(args.export_dir, os.path.splitext(os.path.basename(v))[0])
        jobs.append(_job_from_args(args, v, out))
    return _run_many(jobs, args.output)


def cmd_batch(args) -> int:
    with open(args.jobs, encoding="utf-8") as fh:
        data = json.load(fh)
    defaults: dict[str, Any] = {}
    if isinstance(data, dict):
        defaults = dict(data.get("defaults") or {})
        data = data.get("jobs", [])
    if not isinstance(data, list) or not data:
        raise SystemExit(f"{PROG}: {args.jobs} must hold a list of jobs (or {{'jobs': [...]}})")
    base = os.path.dirname(os.path.abspath(args.jobs))
    jobs = []
    for i, raw in enumerate(data, 1):
        job = {**defaults, **raw}
        for key in ("optical_flow", "sindy"):
            job[key] = {**dict(defaults.get(key) or {}), **dict(raw.get(key) or {})}
        for key in ("video", "wake"):
            if job.get(key) and not os.path.isabs(job[key]):
                job[key] = os.path.join(base, job[key])
        if not job.get("export_dir"):
            src = str(job.get("video") or job.get("wake") or "")
            stem = os.path.splitext(os.path.basename(src))[0]
            job["export_dir"] = os.path.join("out", stem or f"job_{i}")
        jobs.append(job)
    return _run_many(jobs, args.output)


def cmd_presets(args) -> int:
    from . import project

    project.install_builtin_presets()
    if args.action == "list":
        for name in project.list_presets():
            print(name)
        return 0
    if not args.name:
        raise SystemExit(f"{PROG}: presets {args.action} needs a preset name")
    if args.action == "show":
        print(json.dumps(project.load_preset(args.name).to_dict(), indent=2))
    elif args.action == "delete":
        project.delete_preset(args.name)
        log.info("deleted %s", args.name)
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import __version__ as _v

    p = argparse.ArgumentParser(
        prog=PROG,
        description="Drishti Vision batch processing: optical flow, SINDy and exports "
        "without the GUI, using the same engine as the app.",
    )
    p.add_argument("--version", action="version", version=f"{PROG} (Drishti Vision core) {_v}")
    p.add_argument("-v", "--verbose", action="store_true", help="show progress and debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    pp = sub.add_parser(
        "process",
        help="process one or more videos with the same settings",
        description="Process one or more videos (globs allowed). With several videos each "
        "gets its own folder under --export-dir.",
    )
    pp.add_argument("videos", nargs="*", help="video file(s) or glob pattern(s)")
    pp.add_argument("--wake", metavar="FILE",
                    help="Gathi Track .trwake.json (sets video, ROI and scale)")
    pp.add_argument("--roi", type=_parse_roi,
                    help="x1,y1,x2,y2 in video pixels (default: full frame)")
    pp.add_argument("--calib-px", type=float, help="reference length in pixels")
    pp.add_argument("--calib-m", type=float, help="the same length in metres")
    pp.add_argument("--preset", help="apply a saved preset first (see 'presets list')")
    g = pp.add_argument_group("optical flow (overrides the preset)")
    g.add_argument("--backend", choices=BACKENDS)
    g.add_argument("--multiscale", action="store_true", default=None)
    g.add_argument("--multiscale-levels", type=int)
    g.add_argument("--temporal-smoothing", choices=["none", "ema", "moving"])
    g.add_argument("--temporal-alpha", type=float)
    g.add_argument("--temporal-window", type=int)
    g.add_argument("--gauss", action="store_true", default=None)
    g.add_argument("--gauss-ksize", type=int)
    g.add_argument("--gauss-sigma", type=float)
    g.add_argument("--nlm", action="store_true", default=None)
    g.add_argument("--nlm-h", type=float)
    g.add_argument("--quality", action="store_true", default=None,
                   help="forward-backward quality check")
    g = pp.add_argument_group("SINDy (overrides the preset)")
    g.add_argument("--method", choices=SINDY_METHODS)
    g.add_argument("--library", choices=LIBRARIES)
    g.add_argument("--degree", type=int)
    g.add_argument("--n-freq", type=int)
    g.add_argument("--optimizer", choices=OPTIMIZERS)
    g.add_argument("--threshold", type=float)
    g.add_argument("--divergence-free", action="store_true", default=None)
    g.add_argument("--free-rollout", action="store_true", help="predict from the first frame only")
    g.add_argument("--no-predict", action="store_true", help="fit only, skip prediction")
    g = pp.add_argument_group("uncertainty & out-of-distribution")
    g.add_argument("--uq", action="store_true",
                   help="ensemble UQ (calibrated 95%% band) and OOD check; plots in <export-dir>/uncertainty/")
    g.add_argument("--uq-models", type=int, default=8, help="ensemble members (default 8)")
    g.add_argument("--uq-train-fraction", type=float, default=0.7,
                   help="share of frames used for training; the rest test coverage and OOD (default 0.7)")
    g = pp.add_argument_group("output")
    g.add_argument("--export-dir", default="./output")
    g.add_argument("--formats", default="csv,json,pdf",
                   help=f"comma list from: {', '.join(FORMATS)} (default csv,json,pdf)")
    g.add_argument("--no-project", action="store_true", help="do not save project.trsindy")
    g.add_argument("--output", help="also write all job summaries to this JSON file")
    pp.set_defaults(func=cmd_process)

    bp = sub.add_parser(
        "batch",
        help="process many videos with per-video settings from a JSON job file",
        description="Job file: a list of jobs, or {'defaults': {...}, 'jobs': [...]}. Job keys: "
        "video | wake, roi, calib_px, calib_m, preset, optical_flow {}, sindy {}, formats, "
        "export_dir, free_rollout, predict, project, uq (true or {n_models, train_fraction}). Relative paths are resolved against "
        "the job file.",
    )
    bp.add_argument("jobs")
    bp.add_argument("--output", help="write all job summaries to this JSON file")
    bp.set_defaults(func=cmd_batch)

    pr = sub.add_parser("presets", help="list, show or delete parameter presets")
    pr.add_argument("action", choices=["list", "show", "delete"])
    pr.add_argument("name", nargs="?")
    pr.set_defaults(func=cmd_presets)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    configure_cli_logging(verbose=getattr(args, "verbose", False))
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130
    except (JobError, OSError, ValueError) as exc:  # user errors: no traceback
        if getattr(args, "verbose", False):
            log.exception("%s", exc)
        else:
            log.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
