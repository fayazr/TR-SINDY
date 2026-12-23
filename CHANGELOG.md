# Changelog

All notable changes to Turbulence Realm — SINDy are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.7] - 2026-12-23 (Android)

### Fixed
- **Swiping stopped scrolling after a dialog opened.** The dialog received the
  finger's release, so the page behind it ignored every later touch.
- **Save dialogs fit the screen.** The Save button was partly cut off at the
  right edge. Dialogs also start in the Download folder.
- **Back closes an open dropdown** instead of leaving the app.
- **Readable file names.** Save dialogs suggest a name based on the video instead
  of the picker's encoded address.
- Android no longer offers what the APK cannot do: HDF5 and Parquet export, the
  Inference page (needs PyTorch) and the RAFT preset. The animation is labelled
  GIF, which is what it always saved.
- A long file path in the Export status no longer widens the page.

## [3.0.6] - 2026-12-22 (Android)

### Changed
- **Phone interface.** The Android app now has its own phone layout, sized for
  large phones such as the Galaxy S26 Ultra: everything is laid out in
  density-independent units (text 15 dp, 48 dp touch targets) instead of raw
  pixels, which made the desktop layout tiny on high-density screens. Frosted
  glass cards over a soft lit background; a top bar with Open, Run, the
  pipeline steps and status; a bottom navigation bar (Setup, Results,
  Reliability, ML, More) that becomes a side rail in landscape; each page
  scrolls as one column with results first. Inference, Export, Settings and
  About are in the More sheet. Dialogs fit the screen; the ROI dialog stacks
  its tools for portrait.
- The app draws edge to edge and keeps clear of the status bar, camera cutout
  and gesture bar. The system Back gesture closes sheets and dialogs, then
  returns to Setup, then exits.
- Desktop layout is unchanged.

## [3.0.5] - 2026-12-22 (Android)

### Fixed
- **Android: stuck on the loading screen.** When the first connection attempt
  failed because the embedded backend was still starting, every retry reused
  the failed connection, which Godot refuses (ERR_ALREADY_IN_USE), so the app
  never connected even once the backend was up. Each retry now uses a fresh
  connection; attempts stuck "connecting" time out; a drop before the backend
  answers is retried; and a backend that accepts but never answers is reported.
- **Android uses Godot's OpenGL ES "Compatibility" renderer** instead of the
  Vulkan "Mobile" renderer: a Vulkan driver that fails to present frames
  stops the app's main loop, so it never even tried to connect (reproduced on
  the Android emulator). Verified: fresh install reaches "Ready" in about 25 s.
- The loading screen shows the seconds elapsed and explains that the first
  launch unpacks the scientific libraries. The wait limit is now five minutes.

## [3.0.4] - 2026-12-22

### Fixed
- **Android: "cannot connect to analysis backend".** The app gave up after
  about 9 seconds, while the embedded Python (numpy, SciPy, scikit-learn,
  pandas, matplotlib, OpenCV) can take longer to start on a phone, above all
  on the first launch when the libraries are unpacked. It now waits up to two
  minutes, and reports the backend's own error at once if it fails to start.
- **Android: SINDy was unavailable.** Chaquopy's pip resolved pysindy to
  1.4.2, which imports cvxpy (no Android build), so every SINDy method failed
  on the phone. The APK now vendors pure-Python pysindy 1.7.5, and the fit call
  works with both pysindy 1.x and 2.x.
- **Android: videos were read as 0 x 0 with a single frame.** OpenCV's Android
  decoder reports no frame count, size or fps, so optical flow used one frame
  and a guessed 30 fps. The app now reads these from the MP4/MOV file itself
  (falling back to counting frames), on every platform where the decoder
  leaves them out.
- **Prediction ran out of memory on long videos or large ROIs** (8 GB and more
  for a 520 x 720 ROI over 190 frames, on desktop too). The error statistics
  are now accumulated frame by frame and the predicted field is disk-backed;
  the same run peaks below 2 GB.
- **Prediction was slow:** every frame rebuilt all candidate library terms
  for every pixel. Only the terms the model kept are evaluated now (same
  result, 60-140x faster for polynomial libraries; minutes become seconds).
- **Android: reliability ensembles fit each member on up to 100k sampled rows**
  (the main fit's size) so they fit in a phone's memory. Desktop is unchanged.

### Tested
- Full pipeline on an Android 15 emulator (x86_64 build): open video, optical
  flow, weak SINDy, prediction, reliability (96% coverage for a 95% band) and
  Granger causality. The PyTorch models are not available on Android; the ML
  page marks them "needs PyTorch".

## [3.0.3] - 2026-12-22

### Fixed
- **Reliability tab stopped drawing its results.** The mean band KPI used a
  `%g` format, which GDScript does not support, so the page stopped before the
  OOD count, summary and plots were shown.
- **Weak SINDy kept almost every library term** (about 300 on a candle plume).
  Normalised-column STLSQ compared the threshold with coefficients scaled by
  each column's L2 norm, which grows with the number of rows. The threshold for
  Weak SINDy, PDE-FIND and SINDy-PI is now relative: a term survives when its
  typical contribution is at least `threshold` × the RMS of its target. The
  candle demo now gives 13 to 18 terms with the same prediction accuracy.
- **Weak SINDy's test functions ran over unrelated pixels.** The dataset now
  samples the same pixels in every frame, and the temporal test function is
  applied along each pixel's own history before subsampling.

## [3.0.2] - 2026-12-22

### Added
- **Reliability tab: uncertainty quantification and out-of-distribution
  checks.** An ensemble of SINDy models fitted on bootstrap resamples of whole
  frames gives one-step prediction bands, calibrated by split conformal
  prediction on held-back frames and checked on held-out test frames; term
  inclusion probabilities and coefficient intervals; a robust Mahalanobis
  out-of-distribution score per pixel and per frame; and maps of band width,
  error and OOD distance. Four plots, KPIs and a JSON summary.
- `drishti-cli process --uq` (`--uq-models`, `--uq-train-fraction`) and the
  `uq` batch key write the same plots and `reliability.json` to
  `<export dir>/uncertainty/`.
- Trained ML models store their training-input statistics; inference warns
  when new input differs in calibration, frame rate or range, with an
  *Input vs training* plot.
- The PDF report starts with the calibration (reference line, m/px, px/m,
  ROI) and includes the reliability results.

### Fixed
- The calibration dialog's *Known length* field snapped 0.1 m to 0.1001 m,
  so every calibration was 0.1 % off.
- The PDF report computed prediction errors against an empty prediction when
  none had been run, and carried the old app name.
- The Python core reported version 2.3.0.

## [3.0.1] - 2026-12-21

### Changed
- **`drishti-cli`** replaces `tr-sindy-cli` as the command name (the old name
  stays as an alias). The CLI now runs the same engine as the app, adds
  `--preset`, `--method`, `--free-rollout`, `--wake` (Gathi Track
  `.trwake.json`), multiple videos and globs, NetCDF/Parquet/MP4 exports, a
  per-run `summary.json`, and a batch file with `defaults` that continues past
  failed jobs.
- Release packages expose the CLI: `DrishtiVision-*.AppImage cli ...` (or a
  `drishti-cli` symlink) on Linux and `drishti-cli.cmd` on Windows.
- ML surrogates and the Navier-Stokes PINN reworked (see commit 266d516).

### Fixed
- CLI predictions compared the predicted acceleration with the measured
  velocity and ignored the metre scale of spatial derivatives, so its
  prediction errors and exported predictions were wrong.
- CLI batch jobs ignored `formats` given as a list and stopped at the first
  failing job; the README documented options that did not exist
  (`--seed`, `presets apply`).

## [Unreleased]

### Added
- **Godot 4.7 UI (`godot/`)** adopting the FieldForge daylight design system
  ([DESIGN.md](DESIGN.md)): floating white cards on pale sky `#EEF2F5`, Urbanist
  tabular typography, native monochrome `LineChart.gd` charts with hover ink
  value pills, 96-step `ColorLegend.gd` colorbars, interactive `RoiDialog.gd`
  calibration, `SettingsDialog.gd`, and adaptive desktop/phone layout.
- **Dual-transport JSON-RPC bridge (`src/tr_sindy_app/bridge/`)**:
  newline-delimited JSON over `stdio` (desktop) and `TCP` (`127.0.0.1:18765`,
  `serve_tcp`, Android-friendly) with async worker jobs, cancellation, and
  daylight-styled matplotlib field renderers (`plots.py`).
- **Export presets (`godot/export_presets.cfg`)** for Linux x86_64, Windows
  Desktop x86_64, and Android arm64 (`com.turbulencerealm.sindy`).
- **Surrogate Inference tab (`InferencePage.gd`)**: load exported `.pt` models
  or attach the last trained surrogate, run video-backed or standalone
  inference, step through multi-frame / time-sweep rollouts with Play/Pause,
  and export inferred velocity fields as `.npz`, `.csv`, or `.png`.
- **SINDy Free-Rollout mode**: optional long-horizon stability rollout
  (`free_rollout=True`) integrating purely from frame 1 with automatic
  divergence clipping (`10 * max(|V_flow|)`).
- **CUDA GPU support hook**: `TR_TORCH_INDEX_URL` support in Linux/Windows
  build scripts and `scripts/enable_cuda_venv.sh` for switching `.venv` to
  CUDA PyTorch.
- **Android scoped-storage & release keystore polish**: `TRPythonPlugin.copyUriToCache`
  helper for SAF `content://` video URIs and `TR_KEYSTORE_PATH` /
  `TR_KEYSTORE_USER` / `TR_KEYSTORE_PASS` overrides in `scripts/build_android_apk.sh`.
- **Bridge test suite (`tests/test_bridge.py`)** covering direct handler
  pipelines, stdio subprocess round-trip, and TCP round-trip.

### Removed
- Retired legacy PyQt6 GUI modules (`gui.py`, `roi_dialog.py`,
  `settings_dialog.py`, `theme.py`, `glass_background.py`) and removed `PyQt6`
  / `pytest-qt` dependencies. `run.py` and `tr_sindy_app.app:main` now launch
  the Godot 4.7 frontend.

## [2.2.1] - 2026-07-02

### Fixed
- **Windows crash on "Process Optical Flow"**: the velocity-mmap directory
  defaulted to the relative path `./velocity_mmaps`, which on Windows
  resolves against the (read-only) `C:\Program Files\...` install folder
  when launched from a Start Menu shortcut. `os.makedirs` /
  `np.memmap(mode='w+')` then raised `PermissionError`, killing the app.
  The directory now defaults to `%USERPROFILE%\.tr_sindy\velocity_mmaps`
  (writable per-user), and the Inno Setup installer pre-creates it.
- **Windows memmap file-locking**: `np.memmap` objects were never
  explicitly closed, so Windows kept the `.dat` files locked after a run
  and the next run's `os.remove` / `mode='w+'` failed with
  `PermissionError`. A new `_close_memmap` helper flushes, deletes, and
  GCs each mapping before the function returns.
- **QImage buffer-lifetime crash**: the live optical-flow preview built a
  `QImage` directly on the numpy array's `data` pointer without keeping a
  reference; once the array was collected Qt read freed memory and
  crashed. The preview now copies to a stable `bytes` buffer retained on
  the widget.
- **Quality-metrics wrong frame**: `flow_quality_metrics` was called after
  `prev_gray = curr_gray.copy()`, so it compared the current frame with
  itself (zero forward-backward error). The call now happens before the
  update.
- **Early-video-end shape mismatch**: when the video ended before
  `n_frames`, the returned `frames` count still reported the full
  `n_frames`, so downstream SINDy/visualisation memmaps were opened with
  the wrong shape and read garbage. A `frames_written` counter now
  reports the actual count.
- **Unguarded `os.makedirs`**: `run_optical_flow_gui` called
  `os.makedirs` outside the try/except, so a permission error crashed the
  app instead of showing a dialog. It is now caught and reported.
- **ROI/video validation**: `process_video` now validates the ROI
  dimensions and that the video actually opens, raising clear errors
  instead of crashing inside OpenCV.

### Changed
- Inno Setup script bumped to 2.2.1, pre-creates the per-user data
  directory, sets shortcut `WorkingDir` to `%USERPROFILE%`, and no longer
  deletes user data on uninstall.
- Added `scripts/build_windows_installer.py` — one-command PyInstaller +
  Inno Setup build for Windows.

## [2.2.0] - 2026-07-02

### Fixed
- **Autoencoder-SINDy**: the latent SINDy model is now learned jointly with
  the autoencoder (polynomial candidate library, learnable coefficients,
  final STLSQ pass) and actually drives `predict_trajectory`; previously the
  identified coefficients were never used and the "prediction" decoded a
  frozen zero latent state.
- **FNO**: added the missing nonlinearity (parallel spectral + pointwise
  branches with GELU — the old stack was purely linear), kept both positive
  and negative frequency corners of the spectrum, and clamped the mode count
  so narrow ROIs no longer crash the spectral convolution.
- **ConvLSTM**: the cell is now unrolled over time with truncated BPTT (it
  previously processed frames as independent batch samples with no
  recurrence) and gained `predict` / `predict_sequence`; the GUI displays the
  model's real one-step-ahead forecasts instead of the input data.
- **GAN**: the generator now outputs full flow snapshots (its output size
  was hard-coded to the hidden width, so samples could never form a field),
  trains with `BCEWithLogitsLoss`, and the GUI shows the generated fields.
- **DeepONet**: trains across all frame pairs with randomly placed sensors
  and joint (u, v) output; previously it memorised a single frame fed
  through identical branch inputs.
- **PINN**: trains on several frames with their real timestamps so the time
  derivative in the Navier–Stokes residual is constrained by data
  (previously a single frame at t=0).
- **SINDy fitting**: `fit_sindy` now fits on a random subsample when the
  dataset exceeds the batch size and reports it; the old loop silently used
  only the first batch (the first few frames) while the progress bar showed
  fake batch progress.
- **Divergence-free option**: now enforced by FFT-based Helmholtz projection
  of the reconstructed field at prediction time; the previous constraint
  hook was a no-op.
- **Ensemble uncertainty**: the reported RMSE is now measured against the
  actual time derivatives (it previously reported the RMS of the predictions
  themselves).
- **MC-dropout**: only dropout layers are switched to train mode, the input
  is moved to the model's device, and a warning is logged when the model has
  no dropout layers.
- **Granger causality**: regressions include an intercept, degrees of
  freedom are computed correctly, and p-values are available
  (`return_pvalue=True`); the GUI reports both u→v and v→u with p-values.

### Changed
- ML training runs on a background worker thread (`QThread`) instead of
  blocking the GUI with `processEvents`; the Train button is disabled while
  a run is in flight.
- ML models normalise their inputs and (FNO/VAE/GAN/DeepONet) train with
  mini-batches; FNO reports a validation loss alongside training loss.
- The ML visualisation slider now scrubs through multi-frame predictions
  (AE-SINDy trajectory, FNO next-frame predictions, ConvLSTM forecasts, VAE
  reconstructions, GAN samples).

### Changed (visual)
- **Visual redesign (v2.2)**: modernized the entire UI aesthetic:
  - New deeper dark palette with cyan (#22D3EE) → indigo (#818CF8) gradient accents
  - Glassmorphism-style surfaces with subtle translucency on cards and group boxes
  - Gradient-filled primary buttons (cyan→indigo) with smooth hover transitions
  - Gradient progress bar chunks and slider sub-pages
  - Gradient-filled checkbox/radio indicators when checked
  - Modernized navigation rail with vertical gradient background
  - Pipeline stepper with bold glowing dots and color-coded connector bars
  - Slimmer, rounded scrollbars with hover states
  - Custom combo box dropdown arrows (no platform-dependent icons)
  - Refined splash screen with larger glow halo and accent bottom line
  - Redesigned About dialog with larger branding and better spacing
  - Updated light theme palette to match the new accent system

### Added
- LICENSE (MIT) so the project is clearly redistributable.
- `pyproject.toml` with `[project]` metadata, console scripts and optional
  dependency groups (`ml`, `export`, `kriging`, `dev`).
- `CITATION.cff` and `CITATION.bib` for academic attribution.
- `tests/` package with pytest covering analysis, quality, SINDy, project
  save/load and ML model export round-trip.
- CI workflow (`.github/workflows/ci.yml`) running ruff, py_compile and pytest
  on push and pull request.
- `.pre-commit-config.yaml` with ruff hooks.
- `logging` throughout the package; GUI now bridges log records into the
  in-app log widget via a `logging.Handler`.
- Provenance metadata in exports: git commit, package versions, full config,
  random seed and input-file SHA-256.
- Reproducible-mode toggle that seeds `numpy`, `random`, `torch` and enables
  `torch.use_deterministic_algorithms`.
- Settings dialog exposing mmap directory, default backend, theme, recent-file
  count and FFmpeg path (persisted via `QSettings`).
- Auto-save / session restore on clean exit and startup.
- Cancel button + ETA display for long-running optical-flow / SINDy / ML jobs.
- Unified error handling: long-running handlers surface failures via
  `QMessageBox` with copyable details instead of only the log widget.
- Energy cascade and structure-function scaling exponents in `analysis.py`.
- `__version__` is now read from package metadata and shown in the splash
  screen, CLI `--version` and the About dialog.

### Changed
- `gui.py` split into `gui/` package: `main_window.py`, `pages/`,
  `workers.py`, `logging_bridge.py`.
- `TR-SINDY-Final.py` moved to `archive/` (v1.0 retained in git history).
- `dist/` removed from git tracking (Nuitka build output).

## [2.1.0] - 2024-06-26

### Added
- ML model export to PyTorch `.pt`, TorchScript and ONNX (best-effort, with
  pickle fallback for non-torch models).
- Per-model hyperparameter controls in the ML tab (learning rate, kernel
  size, SINDy threshold).
- Shared Compute controls (device selector + random seed) for ML models.
- `set_seed()` helper for reproducible ML training.
- `onnx` optional dependency.

### Fixed
- Export-tab buttons now enable after processing completes (previously
  stayed disabled).
- Animated heatmap now persists its `FuncAnimation` reference so it actually
  animates; consistent `vmin`/`vmax` across frames.
- `FNO2D`, `AutoencoderSINDy`, `ConvLSTMSeq`, `FlowVAE` now honour the
  passed `lr` instead of a hardcoded `1e-3`.
- PINN input tensors now follow the selected device (previously mismatched
  on CUDA).

## [2.0.0] - 2024-06-26

### Added
- Refactor of the original single-file `TR-SINDY-Final.py` into a modular
  package (`src/tr_sindy_app/`).
- Alternative optical-flow backends: Lucas-Kanade, TV-L1, RAFT/PWC-Net.
- Multiple SINDy feature libraries and optimizers, k-fold cross-validation,
  model comparison, divergence-free option, time-delay embedding.
- Machine-learning models: PINN, Autoencoder-SINDy, FNO, DeepONet, ConvLSTM,
  VAE/beta-VAE, ensemble & MC-dropout uncertainty, GAN, Granger causality.
- Analysis: vorticity, strain, divergence, spatial/temporal spectra, POD,
  DMD, turbulence statistics, structure functions, velocity PDFs, error
  metrics, region statistics.
- Data quality: outlier detection, RBF/kriging interpolation, noise
  estimation, forward-backward consistency.
- Export: CSV, HDF5, NetCDF, Parquet, JSON metadata, image sequences, PDF
  report, MP4 animation.
- Project system (`.trsindy`), parameter presets, recent files, processing
  history.
- Dark/light theme, keyboard shortcuts, tooltips, ROI undo/redo.
- CLI batch mode (`python -m tr_sindy_app.cli`).

## [1.0.0] - 2024-06-26

### Added
- Initial single-file implementation (`TR-SINDY-Final.py`): Farneback optical
  flow, polynomial SINDy, quiver/contour/streamline visualisation, CSV/HDF5
  export, PyQt6 GUI.
