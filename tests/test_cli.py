"""drishti-cli: argument handling and an end-to-end run on a synthetic clip."""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import pytest

from tr_sindy_app import cli


def _make_clip(path: str, n: int = 12, w: int = 96, h: int = 72) -> None:
    rng = np.random.default_rng(0)
    base = (rng.random((h + 40, w + 40)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 2.0)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(n):
        frame = base[20 - i : 20 - i + h, 10 : 10 + w]  # texture drifting downward
        vw.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    vw.release()


def test_parser_name_and_alias_entry_points():
    p = cli.build_parser()
    assert p.prog == "drishti-cli"
    with open(os.path.join(os.path.dirname(__file__), "..", "pyproject.toml")) as f:
        toml = f.read()
    assert 'drishti-cli = "tr_sindy_app.cli:main"' in toml
    assert 'tr-sindy-cli = "tr_sindy_app.cli:main"' in toml


def test_formats_parsing():
    assert cli._parse_formats("csv, JSON,h5,csv") == ["csv", "json", "hdf5"]
    assert cli._parse_formats(["pdf", "animation"]) == ["pdf", "mp4"]
    with pytest.raises(cli.JobError):
        cli._parse_formats("csv,xyz")


def test_roi_validation():
    assert cli._parse_roi("1,2,30,40") == [1, 2, 30, 40]
    with pytest.raises(argparse.ArgumentTypeError):
        cli._parse_roi("10,10,5,5")


def test_missing_calibration_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["process", str(tmp_path / "x.mp4")])


def test_batch_end_to_end(tmp_path):
    clip = tmp_path / "clip.avi"
    _make_clip(str(clip))
    jobs = {
        "defaults": {"calib_px": 100, "calib_m": 0.05, "formats": ["json", "csv"]},
        "jobs": [
            {"video": "clip.avi", "sindy": {"degree": 2}, "export_dir": str(tmp_path / "a"),
             "uq": {"n_models": 3, "pixels_per_frame": 300}},
            {"video": "missing.avi"},
        ],
    }
    jf = tmp_path / "jobs.json"
    jf.write_text(json.dumps(jobs))
    out = tmp_path / "results.json"
    code = cli.main(["batch", str(jf), "--output", str(out)])
    assert code == 2  # one ok, one failed: the batch continues
    res = json.loads(out.read_text())
    assert [r["status"] for r in res] == ["ok", "failed"]
    ok = res[0]
    assert ok["sindy"]["config"]["degree"] == 2
    assert ok["optical_flow"]["frames"] >= 10
    assert abs(ok["meters_per_pixel"] - 0.0005) < 1e-12
    # Prediction is compared in velocity units: error far below the flow speed scale.
    assert ok["prediction"]["metrics"]["rmse"] < 10 * max(ok["optical_flow"]["max_speed"], 1e-6)
    assert os.path.isfile(tmp_path / "a" / "metadata.json")
    assert os.path.isdir(tmp_path / "a" / "csv")
    assert os.path.isfile(tmp_path / "a" / "summary.json")
    assert os.path.isfile(tmp_path / "a" / "project.trsindy")
    # Uncertainty & OOD outputs
    assert ok["uncertainty"]["coverage"]["target"] == 0.95
    for name in ("uq_timeline.png", "uq_coefficients.png", "ood_timeline.png", "uq_ood_maps.png", "reliability.json"):
        assert os.path.isfile(tmp_path / "a" / "uncertainty" / name)
    meta = json.loads((tmp_path / "a" / "metadata.json").read_text())
    assert meta["app"] == "Drishti Vision"
    assert "reliability" in meta and meta["reliability"]["n_models"] == 3
