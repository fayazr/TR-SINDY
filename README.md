# Drishti Vision

<p align="center">
  <img src="logo.png" width="80" height="80" alt="Drishti Vision logo">
</p>

<p align="center">
  <strong>Video-based fluid-flow analysis with Sparse Identification of Nonlinear Dynamics (formerly Turbulence Realm SINDy)</strong>
</p>

<p align="center">
  <a href="https://github.com/fayazr/TR-SINDY/actions"><img src="https://github.com/fayazr/TR-SINDY/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.turbulencerealm.com"><img src="https://img.shields.io/badge/www-turbulencerealm.com-a67c2a.svg" alt="Website"></a>
  <a href="https://github.com/fayazr/TR-SINDY/releases"><img src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-a67c2a.svg" alt="Platforms"></a>
</p>

---

A cross-platform application for **video-based fluid-flow analysis** (Linux,
Windows, and Android). It extracts a dense velocity field from a video using
optical flow, fits a **SINDy** (Sparse Identification of Nonlinear Dynamics)
model, predicts the reconstructed field, and provides rich visualisation,
advanced analysis, machine-learning surrogates and flexible export.

The UI is built in **Godot 4.7** using the **FieldForge daylight design system**
(see [DESIGN.md](DESIGN.md)), communicating with the Python scientific core over
a newline-delimited JSON-RPC bridge (`stdio` on desktop, `TCP` on Android).

## What's New in v3.0.0 — Godot 4.7 Daylight UI

- **Full Godot 4.7 UI rewrite** with the FieldForge daylight design language:
  white floating cards on a `#EEF2F5` pale sky ground, near-black ink pills,
  Urbanist tabular typography, and colour reserved strictly for physics
  (Turbo/RdBu_r/inferno field plots and status indicators).
- **Native Godot charts (`LineChart.gd`)** with hover ink value pills for frame
  speed, per-frame RMSE/MAE, spatial/temporal energy spectra, POD cumulative
  energy, and ML loss curves, paired with native 96-step `ColorLegend.gd`
  colorbars.
- **Dual-transport Python JSON-RPC bridge (`src/tr_sindy_app/bridge/`)**:
  `stdio` via `OS.execute_with_pipe()` on Linux/Windows and `TCP`
  (`127.0.0.1:18765`, `serve_tcp`) on Android.
- **Trained Surrogate Inference tab (`InferencePage.gd`)**: load exported `.pt`
  checkpoints (or attach the last in-session ML model), run video-backed or
  standalone inference, play multi-frame / time-sweep rollouts, and export the
  inferred velocity field as `.npz`, `.csv`, or `.png`.
- **SINDy Free-Rollout mode**: optional long-horizon stability test integrating
  purely from frame 1 (`V_pred[0] = V[0]`) with automatic overflow/divergence
  clipping.
- **Optional NVIDIA CUDA support**: pass `TR_TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124`
  to desktop build scripts or run `./scripts/enable_cuda_venv.sh` to switch the
  local `.venv` to CUDA PyTorch.
- **Adaptive desktop & phone layout** (automatic on Android / narrow viewports,
  or via `TR_MOBILE=1`), plus Linux, Windows Desktop, and Android arm64 export
  presets in `godot/export_presets.cfg` (with Android SAF `content://` URI
  caching and `TR_KEYSTORE_*` release-signing overrides).
- **Retired PyQt6 UI** (`gui.py`, `roi_dialog.py`, `settings_dialog.py`,
  `theme.py`, `glass_background.py`). CLI (`drishti-cli`) and programmatic
  Python APIs remain unchanged.

### Screenshots

| Desktop — Setup & Pipeline | Desktop — Visualization |
|---|---|
| ![Setup](docs/screenshots/desktop_setup.png) | ![Visualization](docs/screenshots/desktop_visualize.png) |

| Desktop — ML Models | Desktop — Export & Projects | Phone / Android Layout |
|---|---|---|
| ![ML Models](docs/screenshots/desktop_ml.png) | ![Export](docs/screenshots/desktop_export.png) | ![Phone](docs/screenshots/phone_setup.png) |

### Running from Source

```bash
# 1. Create a Python 3.12 virtualenv and install core backend dependencies
uv venv --python 3.12 .venv
uv pip install -p .venv -r requirements.txt

# 2. Launch the Godot 4.7 app (auto-discovers .venv and spawns the Python bridge)
python run.py
# or directly:
godot --path godot
```

### Running the Python Backend Standalone

```bash
# stdio JSON-RPC (desktop default)
PYTHONPATH=src .venv/bin/python -m tr_sindy_app.bridge

# TCP JSON-RPC (Android / remote)
PYTHONPATH=src .venv/bin/python -m tr_sindy_app.bridge --tcp 127.0.0.1:18765
TR_BACKEND_TCP=127.0.0.1:18765 godot --path godot
```

## Table of Contents

- [What's New in v2.2.1](#whats-new-in-v221)
- [Features](#features)
- [Screenshots](#screenshots)
- [Disclaimer](#disclaimer)
- [Installation](#installation)
  - [Windows](#windows-installation)
  - [Linux](#linux-installation)
  - [From Source](#from-source-developers)
- [Quick Start Tutorial](#quick-start-tutorial)
- [Using the GUI](#using-the-gui)
  - [Setup Page](#1-setup-page)
  - [Visualization Page](#2-visualization-page)
  - [ML Models Page](#3-ml-models-page)
  - [Export Page](#4-export-page)
  - [Analysis Tools](#analysis-tools)
  - [Keyboard Shortcuts](#keyboard-shortcuts)
  - [Settings](#settings)
- [Using the CLI](#using-the-cli)
- [Building from Source](#building-from-source)
  - [Desktop Executable](#building-a-desktop-executable)
  - [Windows Installer](#building-a-windows-installer-inno-setup)
  - [Linux Installer](#building-a-linux-installer-self-extracting-run)
  - [.deb Package](#building-a-deb-package-debianubuntu)
- [Project Structure](#project-structure)
- [Testing & Development](#testing--development)
- [Citation](#citation)
- [Author](#author)

## What's New in v2.2.1

### SINDy Method Variants
The SINDy Model card now has a **Method** dropdown with six sparse-regression
frameworks, each tailored to a different class of dynamical system:

| Method | Description |
|--------|-------------|
| **Classical SINDy** | Standard sparse regression (STLSQ/SR3/FROLS) |
| **SINDy-PI** | Parallel implicit — rational nonlinearities, implicit ODEs |
| **PDE-FIND** | Spatial-temporal PDE discovery (Navier-Stokes, advection) |
| **WSINDy** | Weak formulation — noise-robust via integral test functions |
| **E-SINDy** | Ensemble bagging + library ensembling for uncertainty quantification |
| **SINDYc** | SINDy with control — external inputs, forcing, feedback |

Method-specific parameters (ensemble size, weak-formulation frequencies,
PDE derivative orders) appear automatically in the GUI when you select a
method.

### Crash-Resistant Cross-Validation & Comparison
- **Cross-validate** wraps each k-fold in a try/except — a single fold
  failure no longer aborts the entire run.
- **Compare** wraps each library/config in a try/except — failed configs
  show "ERROR" in the comparison table while the rest complete.

### Windows Build Fixes
- **PyTorch bundled**: CPU-only torch, torchvision, ONNX, and ONNX Runtime
  are now included in the Windows installer. ML models (PINN, FNO,
  DeepONet, ConvLSTM, VAE, GAN) work out of the box — no torch install
  prompt.
- **Missing libraries fixed**: sympy, scipy.signal, scipy.stats,
  scipy.optimize, matplotlib.animation, and pysindy submodules are now
  explicitly included as hidden imports (they were being stripped by
  PyInstaller's dependency scanner).
- **Animated heatmap fixed**: now uses an embedded Qt FigureCanvas dialog
  with Play/Pause control instead of the blocking `plt.show()` that
  didn't work in the bundled environment.
- **Title bar icon fixed**: now uses `_find_logo()` to locate `logo.ico`
  in the PyInstaller bundle (`_MEIPASS`) instead of checking the CWD.
- **Application icon**: the Windows .exe, installer, Start Menu shortcuts,
  and taskbar now all display the Turbulence Realm gold logo.

### First-Launch Session Restore
- Fresh installs no longer prompt to restore a non-existent session.
- Auto-save is honored: if disabled in settings, no restore prompt appears.

## Features

### Optical Flow
- **Backends**: Farneback (default, robust dense), Lucas-Kanade (sparse, fast),
  TV-L1 (needs opencv-contrib), RAFT / PWC-Net (deep learning, needs torch).
- **Multi-scale pyramid**: Coarse-to-fine estimation for large motions.
- **Temporal smoothing**: EMA (exponential moving average) or moving average
  to reduce flicker between frames.
- **Denoising**: Gaussian or Non-Local Means pre-denoise for cleaner flow.
- **Quality metrics**: Forward-backward consistency error computed per frame.

### SINDy Modeling
- **Libraries**: polynomial, Fourier, combined (poly × Fourier), custom, trig.
- **Optimizers**: STLSQ (default), SR3, FROLS, constrained SR3.
- **Degree**: Polynomial degree 1–5.
- **Threshold**: Sparsity threshold (0.001–1.0) — higher = sparser model.
- **Divergence-free**: Enforce incompressibility (∇·u = 0) via Helmholtz
  projection of the reconstructed field.
- **Cross-validation**: k-fold CV with error reporting.
- **Model comparison**: Try multiple libraries/optimizers side-by-side.
- **Time-delay embedding**: For systems with hidden variables.

### Prediction
- Batched SINDy prediction and smoothed field reconstruction.
- Side-by-side actual vs predicted velocity comparison.

### Analysis
- **Vorticity**: Color-mapped vorticity field (ω = ∂v/∂x − ∂u/∂y).
- **Strain rate**: Symmetric and antisymmetric strain components.
- **Divergence**: ∇·u field for compressibility assessment.
- **Spectra**: Spatial and temporal energy spectra.
- **POD**: Proper Orthogonal Decomposition modes and energies.
- **DMD**: Dynamic Mode Decomposition modes and growth rates.
- **Turbulence statistics**: TKE, Reynolds number, structure functions with
  scaling exponents, isotropic energy spectrum with Kolmogorov fit.
- **Velocity PDFs**: Probability density functions of velocity components.
- **Error metrics**: RMSE, MAE, R², relative error between actual and predicted.
- **Region statistics**: Spatially-averaged flow quantities.

### Machine Learning (optional, requires torch)
- **PINN** — Physics-Informed Neural Network with Navier-Stokes residuals.
- **Autoencoder-SINDy** — Compressed latent-space SINDy.
- **FNO** — Fourier Neural Operator for flow prediction.
- **DeepONet** — Deep Operator Network.
- **ConvLSTM** — Recurrent convolutional model for temporal sequences.
- **VAE / beta-VAE** — Variational Autoencoder for flow generation.
- **Ensemble** — SINDy ensemble with uncertainty quantification.
- **GAN** — Generative Adversarial Network for flow synthesis.
- **Granger causality** — Causal analysis between flow variables.

### Data Quality
- **Outlier detection**: z-score, modified z-score, IQR methods.
- **Interpolation**: RBF (radial basis function), kriging (needs pykrige).
- **Noise estimation**: Estimated noise level in the velocity field.
- **Forward-backward consistency**: Detects unreliable flow regions.

### Visualisation
- Side-by-side actual vs SINDy quiver plots.
- Velocity magnitude contours and streamline plots.
- Vorticity and strain-rate color-mapped fields.
- POD/DMD mode visualizations.
- Energy spectra plots.
- Animated heatmaps (play through frames).
- Custom matplotlib colormaps.
- Data table view (tabular velocity data).

### Export
- **CSV** — Velocity field as comma-separated values.
- **HDF5** — Hierarchical data format (needs `h5py`).
- **NetCDF** — Network Common Data Form.
- **Parquet** — Columnar storage (needs `pyarrow`).
- **JSON metadata** — Full metadata with provenance (git commit, versions,
  config, seed, SHA-256).
- **Image sequence** — PNG frames of the visualization.
- **PDF report** — Comprehensive PDF with metrics and figures.
- **MP4 animation** — Quiver animation video (needs FFmpeg).

### Reproducibility
- Provenance metadata (git commit, package versions, config, seed, input
  SHA-256) embedded in every export.
- Reproducible mode seeds numpy/random/torch with deterministic algorithms.

### Project System
- Save/load `.trsindy` projects (bundles memmaps).
- Parameter presets (built-in + user-saved).
- Recent files list.
- Processing history.
- Auto-save and session restore on next launch.

### UX
- Gold/cream Turbulence Realm brand theme (dark and light variants).
- Glassmorphism surfaces with subtle translucency.
- Gradient accents and glowing focus states.
- Settings dialog with persistent preferences.
- Progress ETA in the status bar.
- Keyboard shortcuts and tooltips throughout.
- ROI undo/redo.
- In-app log widget.

## Screenshots

The app features a navigation rail on the left with four main pages
(Setup, Visualize, ML Models, Export), a glassmorphism background with drifting
glow orbs, and gold/cream branding matching the [product website](https://www.turbulencerealm.com).

## Disclaimer

> **THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.**
>
> In no event shall the authors or copyright holders be liable for any claim,
> damages or other liability arising from the use of this software. The user
> assumes all responsibility for the use of this software and any decisions
> made based on its output.
>
> By installing this software you acknowledge that you have read and understood
> the full disclaimer in [`DISCLAIMER.txt`](DISCLAIMER.txt).

Both the Windows installer and the Linux installer display the full
no-liability disclaimer during installation and require explicit acceptance
before proceeding.

## Installation

Pre-built installers are available from the
[Releases page](https://github.com/fayazr/TR-SINDY/releases/tag/v2.2.1).
No Python installation is required — everything is bundled.

### Windows Installation

#### Option A: Installer (recommended)

1. Download **`TurbulenceRealmSINDy-2.2.1-Setup.exe`** from the
   [Releases page](https://github.com/fayazr/TR-SINDY/releases/tag/v2.2.1).
2. Double-click the downloaded `.exe` file.
3. The install wizard will launch:
   - **Welcome** — click Next
   - **Disclaimer** — read the no-liability disclaimer. You must accept
     to continue.
   - **Install location** — defaults to `Program Files\Turbulence Realm SINDy`
   - **Shortcuts** — Start Menu group + optional desktop icon
   - **Install** — click to begin installation
   - **Finish** — option to launch the app immediately
4. The app is now available from the **Start Menu** → **Turbulence Realm SINDy**.

To uninstall: **Settings → Apps → Turbulence Realm SINDy → Uninstall**, or
use the uninstall shortcut in the Start Menu group.

#### Option B: Portable (no install)

1. Download **`TurbulenceRealmSINDy-2.2.0-windows.zip`**.
2. Unzip to any folder.
3. Run `TurbulenceRealmSINDy.exe`.

No registry entries, no Start Menu shortcuts — just run the exe directly.

### Linux Installation

#### Option A: Interactive installer (recommended)

1. Download **`TurbulenceRealmSINDy-2.2.1-Linux-Installer.run`** from the
   [Releases page](https://github.com/fayazr/TR-SINDY/releases/tag/v2.2.1).
2. Make it executable and run it:

```bash
chmod +x TurbulenceRealmSINDy-2.2.1-Linux-Installer.run
./TurbulenceRealmSINDy-2.2.1-Linux-Installer.run
```

3. The installer will:
   - Display the **no-liability disclaimer** — type `y` to accept
   - Ask for install location (press Enter for default `/opt/TurbulenceRealmSINDy`)
   - Copy files and create an **application menu entry**
   - Ask whether to create a **desktop shortcut**
   - Ask whether to **launch the app** now

4. Launch from your application menu (search "Turbulence Realm") or run:

```bash
/opt/TurbulenceRealmSINDy/TurbulenceRealmSINDy
```

To uninstall:

```bash
sudo /opt/TurbulenceRealmSINDy/uninstall.sh
```

#### Option B: .deb package (Debian/Ubuntu)

1. Download **`TurbulenceRealmSINDy-2.2.1-amd64.deb`**.
2. Install with dpkg:

```bash
sudo dpkg -i TurbulenceRealmSINDy-2.2.1-amd64.deb
```

3. The app appears in your application menu. Launch it or run:

```bash
/opt/TurbulenceRealmSINDy/TurbulenceRealmSINDy
```

To uninstall:

```bash
sudo dpkg -r turbulencerealm-sindy
```

#### Option C: Portable (no install)

1. Download **`TurbulenceRealmSINDy-2.2.0-linux.zip`**.
2. Unzip to any folder.
3. Run:

```bash
./TurbulenceRealmSINDy
```

#### Linux system requirements

- glibc 2.31+ (Ubuntu 20.04+, Debian 11+, Fedora 33+, etc.)
- libGL, libEGL (pre-installed on most distros with a desktop environment)
- libglib2.0 (pre-installed on most distros)

If you get missing library errors, install them with:

```bash
# Debian/Ubuntu
sudo apt install libegl1 libgl1 libglib2.0-0

# Fedora
sudo dnf install libglvnd-egl mesa-libGL glib2
```

### From Source (developers)

#### Prerequisites

- Python 3.9+
- FFmpeg (only required for MP4 animation export)

#### Install

```bash
git clone https://github.com/fayazr/TR-SINDY.git
cd TR-SINDY
pip install -e ".[ml,export]"
```

#### Minimal install (no ML / advanced export)

```bash
pip install -e .
```

#### Optional dependency groups

| Group | Packages | Purpose |
|-------|----------|---------|
| `ml` | torch, torchvision, onnx | PINN, FNO, DeepONet, ConvLSTM, VAE, GAN, RAFT |
| `export` | h5py, pyarrow | HDF5 and Parquet export |
| `tvl1` | opencv-contrib-python | TV-L1 optical flow backend |
| `kriging` | pykrige | Kriging interpolation |
| `dev` | pytest, ruff, pre-commit | Development and testing |

> All optional features degrade gracefully: the app runs without them and
> shows a clear message when a feature needs an optional dependency.

## Quick Start Tutorial

This tutorial walks through a complete analysis from video to exported
results. It assumes you have installed the app using one of the methods
above.

### Step 1 — Launch the app

**Windows:** Start Menu → Turbulence Realm SINDy (or double-click
`TurbulenceRealmSINDy.exe` if using the portable version).

**Linux:** Application menu → Turbulence Realm SINDy (or run
`/opt/TurbulenceRealmSINDy/TurbulenceRealmSINDy` from a terminal).

You'll see the main window with a navigation rail on the left showing four
pages: **Setup**, **Visualize**, **ML Models**, and **Export**. The Setup
page is shown by default.

### Step 2 — Open a video

On the **Setup** page, click **Browse…** in the *Video Source* card (or use
**File → Open Video** / Ctrl+O). Select a video file (MP4, AVI, MOV, or MKV).
The first frame appears in the preview area and video info (resolution, FPS,
frame count) is displayed.

### Step 3 — Select the region of interest and calibrate

Click **Select ROI & Calibrate**. A dialog opens showing the first frame:

1. **Draw a rectangle** — click and drag over the region where you want to
   measure flow (e.g. the area of a water tank or wind tunnel test section).
2. **Draw a calibration line** — click and drag over an object of known
   physical length (e.g. a ruler visible in the frame).
3. **Enter the real-world length** in meters in the calibration field.
4. Use **Ctrl+Z / Ctrl+Y** to undo/redo if you make a mistake.
5. Click **OK**.

The calibration readout now shows meters-per-pixel. All subsequent velocity
measurements will be in physical units (m/s) rather than pixels.

### Step 4 — Configure optical flow

In the *Optical Flow Configuration* card, choose your settings:

| Setting | Recommended | Description |
|---------|-------------|-------------|
| Backend | `farneback` | Robust dense flow (good default) |
| Smoothing | `ema` | Reduces frame-to-frame flicker |
| EMA α | `0.5` | Balance between responsiveness and smoothness |
| Multi-scale | on | Better for large motions |
| Gaussian denoise | on | Cleaner flow on noisy video |

For a first run, the defaults are fine — just leave them as-is.

### Step 5 — Configure SINDy

In the *SINDy Configuration* card:

| Setting | Recommended | Description |
|---------|-------------|-------------|
| Library | `polynomial` | Good starting point |
| Degree | `3` | Captures nonlinear dynamics |
| Optimizer | `stlsq` | Standard sparse regression |
| Threshold | `0.07` | Higher = simpler model, lower = more terms |

### Step 6 — Run the pipeline

Click the three buttons in order:

1. **① Process Optical Flow** — Extracts the velocity field from the video.
   A live HSV + quiver preview appears. Watch the progress bar and ETA in the
   status bar. When complete, the flow field is stored in memory.

2. **② Run SINDy Modeling** — Fits the sparse dynamics model. The discovered
   governing equations are displayed (e.g. `du/dt = -0.5*u + 0.3*v - 0.1*u*v`).
   You can optionally:
   - Click **Cross-validate** for k-fold cross-validation error
   - Click **Compare** to try multiple libraries side-by-side

3. **③ Run SINDy Prediction** — Reconstructs the predicted velocity field
   using the discovered equations. This is what you'll visualize and export.

### Step 7 — Visualize the results

Click **Visualize** in the navigation rail. Try these visualizations:

- **Quiver plot** — Side-by-side actual vs predicted velocity arrows. Use the
  frame slider at the bottom to scrub through time.
- **Vorticity** — Color-mapped rotation field (red = clockwise, blue =
  counter-clockwise).
- **Contour** — Velocity magnitude contours.
- **Streamlines** — Flow path lines.
- **Animated heatmap** — Press the play button to animate through all frames.

Try different colormaps from the dropdown (viridis, plasma, magma, etc.).

### Step 8 — Analyze (optional)

From the Visualization page, explore the analysis tools:

- **POD** — Extract dominant coherent structures and view the energy spectrum.
- **DMD** — Identify spatiotemporal modes with growth rates.
- **Spectra** — View the energy spectrum with a Kolmogorov fit.
- **Turbulence stats** — TKE, Reynolds number, structure functions.

### Step 9 — Export your results

Click **Export** in the navigation rail. Check the formats you want and click
**Export**:

- **PDF report** — Comprehensive report with metrics and figures (great for
  sharing).
- **CSV** — Raw velocity data for further analysis in Python/MATLAB/Excel.
- **HDF5** — Hierarchical format for large datasets.
- **JSON metadata** — Full provenance (git commit, config, seed, SHA-256).
- **MP4 animation** — Quiver animation video (requires FFmpeg).

All exports include provenance metadata for full reproducibility.

### Step 10 — Save the project (optional)

Use **File → Save Project** (Ctrl+S) to save a `.trsindy` project file. This
bundles the velocity memmaps so you can reload the full state later with
**File → Load Project** (Ctrl+L) without reprocessing.

You can also save your parameter configuration as a preset via **Presets →
Save Current as Preset…** for reuse on future videos.

### Next steps

- Try different optical flow backends (Lucas-Kanade for speed, TV-L1 for
  accuracy).
- Experiment with SINDy libraries (Fourier, combined) and thresholds.
- Train ML models on the ML Models page (requires `pip install -e ".[ml]"`).
- Use the CLI for batch processing multiple videos (see [Using the CLI](#using-the-cli)).

## Using the GUI

The GUI has four main pages, accessible from the navigation rail on the left.
The brand logo appears at the top of the rail, followed by the app title
"Turbulence Realm" and subtitle "· SINDy".

### 1. Setup Page

This is where you load a video, calibrate the scale, configure parameters, and
run the processing pipeline. See the [Quick Start Tutorial](#quick-start-tutorial)
above for a step-by-step walkthrough.

#### Optical Flow Configuration

| Option | Values | Description |
|--------|--------|-------------|
| Backend | `farneback`, `lucas_kanade`, `tvl1`, `raft`, `pwcnet` | Flow algorithm |
| Smoothing | `none`, `ema`, `moving` | Temporal smoothing |
| EMA α | 0–1 | Smoothing factor (higher = more responsive) |
| Multi-scale pyramid | on/off | Coarse-to-fine for large motions |
| Gaussian denoise | on/off | Pre-denoise with Gaussian filter |
| NLM denoise | on/off | Pre-denoise with Non-Local Means |
| Quality metrics | on/off | Forward-backward consistency error |

#### SINDy Configuration

| Option | Values | Description |
|--------|--------|-------------|
| Library | `polynomial`, `fourier`, `combined`, `custom`, `trig` | Candidate function library |
| Degree | 1–5 | Polynomial degree |
| Optimizer | `stlsq`, `sr3`, `frols`, `constrained_sr3` | Sparse regression optimizer |
| Threshold | 0.001–1.0 | Sparsity threshold (higher = sparser) |
| Divergence-free | on/off | Enforce ∇·u = 0 |

#### Presets

Use **Presets → List / Apply Preset…** to load saved parameter sets, or
**Save Current as Preset…** to save your current configuration.

### 2. Visualization Page

After running the pipeline, visualize the results. The page has a control
panel on the left and a matplotlib canvas on the right.

- **Quiver plot** — Side-by-side actual vs SINDy-predicted velocity arrows.
  Use the frame slider to scrub through time.
- **Contour / streamlines** — Velocity magnitude contours or streamline plots.
- **Vorticity / strain** — Color-mapped vorticity and strain-rate fields.
- **Animated heatmap** — Play through frames as an animated velocity heatmap.
  Press the play button to animate.
- **Custom colormap** — Choose from matplotlib colormaps (viridis, plasma,
  magma, inferno, cividis, etc.).
- **Data table** — Tabular view of the velocity data (u, v, magnitude per
  grid point).

### 3. ML Models Page

Train machine-learning models (requires `pip install -e ".[ml]"`).

Select a model from the dropdown, adjust hyperparameters in the parameter
panel, and click **Train**. Training runs on a background thread (v2.2) so
the GUI stays responsive; the Train button is disabled while a run is in
flight and training logs appear in the in-app log widget.

> **v2.2 model improvements** — the ML models were substantially reworked:
> PINN trains on multiple frames with real timestamps (so the PDE time
> derivative is constrained by data); Autoencoder-SINDy learns the latent
> SINDy coefficients jointly and actually drives `predict_trajectory`; FNO
> gained a nonlinearity (parallel spectral + pointwise branches with GELU)
> and reports a validation loss; ConvLSTM is unrolled over time with
> truncated BPTT and produces real one-step-ahead forecasts; GAN outputs
> full flow snapshots and the GUI shows the generated fields; DeepONet
> trains across all frame pairs with randomly placed sensors. Inputs are
> normalised and FNO/VAE/GAN/DeepONet train with mini-batches. See
> [`CHANGELOG.md`](CHANGELOG.md) for the full list.

| Model | Description | Key Hyperparameters |
|-------|-------------|---------------------|
| PINN | Physics-Informed NN with Navier-Stokes residuals | layers, epochs, lr, n_frames |
| Autoencoder-SINDy | Compressed latent-space SINDy | latent_dim, epochs |
| FNO | Fourier Neural Operator | modes, width, epochs |
| DeepONet | Deep Operator Network | depth, width, epochs |
| ConvLSTM | Recurrent conv model for temporal sequences | hidden_dim, layers |
| VAE / beta-VAE | Variational Autoencoder for flow generation | latent_dim, beta |
| Ensemble | SINDy ensemble with uncertainty quantification | n_models |
| GAN | Generative Adversarial Network for flow synthesis | epochs, lr |
| Causal | Granger causality analysis | max_lag |

Trained models can be exported to TorchScript / ONNX from the Export page.

### 4. Export Page

Export results in multiple formats. Check the formats you want and click
**Export**:

| Format | Needs | Description |
|--------|------|-------------|
| CSV | — | Velocity field as comma-separated values |
| HDF5 | `h5py` | Hierarchical data format |
| NetCDF | — | Network Common Data Form |
| Parquet | `pyarrow` | Columnar storage |
| JSON metadata | — | Full metadata with provenance |
| Image sequence | — | PNG frames of the visualization |
| PDF report | — | Comprehensive PDF with metrics and figures |
| MP4 animation | FFmpeg | Quiver animation video |

All exports include provenance metadata (git commit, package versions, config,
seed, input SHA-256) for full reproducibility.

### Analysis Tools

Accessible from the Visualization page, these tools provide deeper insight:

- **POD (Proper Orthogonal Decomposition)** — Extract dominant coherent
  structures. View mode shapes and energy spectrum.
- **DMD (Dynamic Mode Decomposition)** — Identify spatiotemporal patterns
  with growth rates and frequencies.
- **Spectra** — Spatial and temporal energy spectra with Kolmogorov fit.
- **Turbulence statistics** — TKE, Reynolds number, structure functions,
  scaling exponents.
- **Velocity PDFs** — Probability density functions of velocity components.
- **Error metrics** — RMSE, MAE, R² between actual and predicted fields.

### Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| Ctrl+O | Open video |
| Ctrl+S | Save project |
| Ctrl+L | Load project |
| Ctrl+T | Toggle dark/light theme |
| Ctrl+Q | Quit |
| F1 | Workflow guide |
| Esc | Close window |

### Settings

**Edit → Settings…** opens the settings dialog:

- **Mmap directory** — Where velocity memmaps are stored.
- **Default backend** — Default optical-flow backend.
- **Theme** — Dark or light (both use the gold/cream brand palette).
- **Recent files count** — Number of recent projects to remember.
- **FFmpeg path** — Custom FFmpeg executable path (leave empty for auto-detect).
- **Auto-save** — Enable session restore on next launch.

Settings are persisted via QSettings and survive restarts.

### About Dialog

**Help → About** shows the Turbulence Realm brand logo, app version, a short
description, and a link to [www.turbulencerealm.com](https://www.turbulencerealm.com).

## Using the CLI (`drishti-cli`)

`drishti-cli` runs Drishti Vision without the GUI. It drives the same engine
as the app, so a CLI run and a GUI run with the same settings give the same
flow field, equations, prediction and exports. Use it for scripted pipelines,
servers without a display, and very long queues; for a handful of clips the
app alone is enough.

| Where | How to run it |
|---|---|
| Source checkout | `pip install -e .` then `drishti-cli ...` (or `python -m tr_sindy_app.cli ...`) |
| Linux AppImage | `./DrishtiVision-3.0.1-x86_64.AppImage cli ...`, or symlink the AppImage as `drishti-cli` |
| Windows | `drishti-cli.cmd ...` in the app folder (the portable zip, or `%LOCALAPPDATA%\DrishtiVision\3.0.1\` after the single-file `.exe` has run once) |

`tr-sindy-cli` remains as an alias for existing scripts.

### Process one or more videos

```bash
drishti-cli process clip.mp4 --roi 120,0,436,318 --calib-px 24 --calib-m 0.038 \
    --preset tvl1-turbulent --method classical --degree 3 --threshold 0.07 \
    --export-dir ./out --formats csv,hdf5,pdf

# several clips with shared settings: each goes to ./out/<clip name>/
drishti-cli process "runs/*.mp4" --calib-px 24 --calib-m 0.038 --export-dir ./out

# a bubble wake exported from Gathi Track (sets video, ROI and scale)
drishti-cli process --wake bubble3.trwake.json
```

| Flag | Meaning | Default |
|---|---|---|
| `--roi x1,y1,x2,y2` | Region of interest in video pixels | full frame |
| `--calib-px`, `--calib-m` | A reference length in pixels and in metres | required |
| `--preset NAME` | Apply a saved preset first; other flags override it | none |
| `--backend` | `farneback`, `lucas_kanade`, `tvl1`, `raft`, `pwcnet` | app default |
| `--multiscale`, `--gauss`, `--nlm`, `--quality`, `--temporal-smoothing` | Flow pre/post-processing as in the Setup tab | app default |
| `--method` | `classical`, `ensemble`, `sindy_pi`, `pde_find`, `weak`, `sindyc` | `classical` |
| `--library`, `--degree`, `--n-freq`, `--optimizer`, `--threshold`, `--divergence-free` | SINDy settings | app default |
| `--free-rollout` / `--no-predict` | Predict from the first frame only / skip prediction | one-step prediction |
| `--formats` | Any of `csv,hdf5,netcdf,parquet,json,pdf,images,mp4` | `csv,json,pdf` |
| `--export-dir` | Output folder | `./output` |
| `--no-project` | Do not save `project.trsindy` (reopen it in the app) | saved |
| `--output FILE` | Also write every job summary to one JSON file | none |
| `-v` | Progress and debug logging | off |

Every run writes `summary.json` (settings, frame count, mean and peak |V|,
the discovered equations, prediction metrics and the files written).

### Batch file with per-video settings

```json
{
  "defaults": {"calib_px": 24, "calib_m": 0.038, "formats": ["csv", "json"]},
  "jobs": [
    {"video": "exp1.mp4", "roi": [128, 0, 440, 300], "preset": "tvl1-turbulent"},
    {"video": "exp2.mp4", "optical_flow": {"backend": "lucas_kanade"},
     "sindy": {"method": "weak", "library": "fourier", "threshold": 0.05},
     "export_dir": "out/exp2"},
    {"wake": "bubble3.trwake.json"}
  ]
}
```

```bash
drishti-cli batch jobs.json --output results.json
```

A plain list of jobs also works. Relative paths are resolved against the job
file, and `export_dir` defaults to `out/<video name>`. A job that fails is
reported and the batch continues; the exit code is 0 when everything
succeeded, 2 when some jobs failed and 1 when all failed.

### Presets

```bash
drishti-cli presets list
drishti-cli presets show tvl1-turbulent
drishti-cli presets delete my-old-preset
```

Presets are shared with the app (save them on its Export tab) and stored in
`~/.tr_sindy/presets/`.

## Building from Source

### Building a Desktop Executable

TR-SINDY can be packaged as a standalone executable using PyInstaller. This
creates a distributable that doesn't require Python to be installed.

#### Prerequisites

```bash
pip install pyinstaller
pip install -e ".[ml,export]"  # install all optional deps you want bundled
```

#### Build with PyInstaller

```bash
# One-folder build (faster startup, easier to debug)
pyinstaller TurbulenceRealmSINDy.spec

# Or use the build script
python scripts/build.py
```

The executable will be in `build/dist/TurbulenceRealmSINDy/`.

#### Build script options

```bash
# Default build (one-folder, no ML)
python scripts/build.py

# Include ML models (larger bundle, ~2GB+)
python scripts/build.py --with-ml

# One-file build (single .exe, slower startup)
python scripts/build.py --onefile
```

#### Custom logo / icon

The `logo.png` file (a gold rounded square with white flowing curve paths —
the Turbulence Realm brand mark) is automatically bundled and used as:
- The window icon (title bar / taskbar)
- The navigation rail brand mark (top-left corner)
- The About dialog logo

To use a custom icon, replace `logo.png` in the project root before building.

#### Bundling FFmpeg

To bundle FFmpeg for animation export, place `ffmpeg` in the project root.
The build script will include it automatically.

#### Nuitka alternative

For a potentially faster binary, Nuitka is also supported:

```bash
pip install nuitka
python scripts/build.py --nuitka
```

### Building a Windows Installer (Inno Setup)

To create a professional Windows setup wizard (with disclaimer, install
location selection, Start Menu shortcuts, and uninstaller):

#### Prerequisites

- Windows (or use the GitHub Actions CI workflow which does this automatically)
- [Inno Setup](https://jrsoftware.org/isdl.php) installed
- A PyInstaller build already in `build/dist/TurbulenceRealmSINDy/`

#### Build the installer

```bash
# First, build the executable with PyInstaller
pyinstaller TurbulenceRealmSINDy.spec

# Then, compile the installer
iscc TurbulenceRealmSINDy.iss
```

The installer will be in `installer/TurbulenceRealmSINDy-2.2.1-Setup.exe`.

#### Installer features

- **Disclaimer page**: Shows the no-liability disclaimer before installation
  (user must accept to continue)
- **Install location**: User-selectable (defaults to Program Files)
- **Start Menu shortcut**: Creates a program group with app + uninstall links
- **Optional desktop icon**: User can opt in during install
- **Add/Remove Programs**: Registered in Windows Programs and Features
- **Uninstaller**: Fully removes the app and all files
- **Launch on finish**: Option to start the app after installation

The installer configuration is in `TurbulenceRealmSINDy.iss` and the
disclaimer text is in `DISCLAIMER.txt`.

### Building a Linux Installer (self-extracting .run)

To create a self-extracting interactive installer for Linux (with disclaimer,
install location selection, desktop/menu shortcuts, and uninstaller):

#### Prerequisites

- Linux (or use the GitHub Actions CI workflow which does this automatically)
- A PyInstaller build already in `build/dist/TurbulenceRealmSINDy/`

#### Build the installer

```bash
# First, build the executable with PyInstaller
pyinstaller TurbulenceRealmSINDy.spec

# Then, create the self-extracting installer (no makeself required)
python scripts/build_linux_installer.py
```

The installer will be in `installer/TurbulenceRealmSINDy-2.2.1-Linux-Installer.run`.

> The legacy Makeself-based builder (`scripts/make_linux_installer.sh`) is
> also available if `makeself` is installed (`sudo apt install makeself`).

#### Installer features

- **Disclaimer prompt**: Shows the no-liability disclaimer (requires acceptance)
- **Install location**: User-selectable (defaults to `/opt/TurbulenceRealmSINDy`)
- **Application menu entry**: Creates a `.desktop` file for the app menu
- **Optional desktop shortcut**: User can opt in during install
- **Uninstaller**: Run `sudo /opt/TurbulenceRealmSINDy/uninstall.sh`
- **Launch on finish**: Option to start the app after installation

The self-extraction header is in `installer/trsindy-installer.sh` and the
build script is `scripts/build_linux_installer.py`. The legacy Makeself
wrapper is in `scripts/make_linux_installer.sh` with its post-install
script in `linux/install.sh`.

### Building a .deb Package (Debian/Ubuntu)

To create a `.deb` package for installation via `dpkg`/`apt`:

#### Prerequisites

- Debian/Ubuntu (or use the GitHub Actions CI workflow)
- `dpkg-deb` installed (standard on Debian/Ubuntu)
- A PyInstaller build already in `build/dist/TurbulenceRealmSINDy/`

#### Build the package

```bash
# First, build the executable with PyInstaller
pyinstaller TurbulenceRealmSINDy.spec

# Then, build the .deb
./scripts/make_deb.sh
```

The package will be in `installer/TurbulenceRealmSINDy-2.2.1-amd64.deb`.

#### Install / uninstall

```bash
# Install
sudo dpkg -i installer/TurbulenceRealmSINDy-2.2.1-amd64.deb

# Uninstall
sudo dpkg -r turbulencerealm-sindy
```

The `.deb` installs to `/opt/TurbulenceRealmSINDy/` and creates an application
menu entry automatically. The package metadata is in `linux/deb/DEBIAN/control`.

## Project Structure

```
TR-SINDY/
├── src/
│   └── tr_sindy_app/           # Desktop app package
│       ├── __init__.py         # version, public API
│       ├── app.py              # entry point + splash screen
│       ├── gui.py              # main window + pages
│       ├── theme.py            # gold/cream dark/light theme, stylesheet
│       ├── glass_background.py # animated glassmorphism background
│       ├── roi_dialog.py       # ROI/calibration with undo/redo
│       ├── optical_flow.py     # Farneback/LK/TV-L1/RAFT + multiscale
│       ├── sindy_core.py       # libraries, optimizers, CV, comparison
│       ├── ml_models.py        # PINN, AE-SINDy, FNO, DeepONet, ConvLSTM...
│       ├── analysis.py         # vorticity, POD, DMD, spectra, turbulence
│       ├── quality.py          # outliers, interpolation, noise
│       ├── export.py           # CSV/HDF5/NetCDF/Parquet/PDF/animation
│       ├── project.py          # save/load, presets, history, recent
│       ├── cli.py              # command-line batch mode
│       ├── settings_dialog.py  # settings dialog (QSettings)
│       ├── _logging.py         # logging config + Qt log handler
│       └── _provenance.py      # reproducibility metadata collection
├── logo.png                    # Turbulence Realm brand mark
├── logo.ico                    # Windows icon (for installer)
├── DISCLAIMER.txt              # No-liability disclaimer (shown in installers)
├── tests/                      # pytest test suite
├── scripts/
│   ├── build.py                # executable build script
│   ├── make_linux_installer.sh # Makeself .run installer builder
│   └── make_deb.sh             # .deb package builder
├── linux/
│   ├── install.sh              # Linux post-install script (shortcuts, uninstall)
│   └── deb/                    # .deb package template
│       ├── DEBIAN/control      # dpkg package metadata
│       └── usr/share/          # .desktop entry + icon
├── archive/
│   └── TR-SINDY-Final.py       # original v1.0 reference
├── .github/workflows/
│   ├── ci.yml                  # CI: ruff + pytest + GUI smoke test
│   └── build-release.yml       # Build Windows + Linux installers
├── run.py                      # launcher script
├── pyproject.toml              # package metadata + tool config
├── TurbulenceRealmSINDy.spec   # PyInstaller spec
├── TurbulenceRealmSINDy.iss    # Inno Setup script (Windows installer)
├── requirements.txt
├── ROADMAP.md                  # full feature status matrix
├── CHANGELOG.md                # version history
├── CITATION.cff                # citation metadata
├── CITATION.bib                # BibTeX citation
└── LICENSE                     # MIT
```

## Testing & Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint
ruff check src/ tests/

# Format check
ruff format --check src/ tests/

# Pre-commit hooks
pre-commit install
pre-commit run --all-files
```

CI runs automatically on push and pull requests via GitHub Actions
(`.github/workflows/ci.yml`), covering ruff linting, pytest on Python 3.10/3.11/3.12,
and a GUI smoke test.

## Citation

If you use TR-SINDy in your research, please cite it:

```bibtex
@software{rasheed_trsindy,
  author = {Rasheed, Fayaz},
  title = {{Turbulence Realm — SINDy}: Video-based Fluid Flow Analysis},
  year = {2024},
  url = {https://github.com/fayazr/TR-SINDY},
  license = {MIT}
}
```

See `CITATION.cff` and `CITATION.bib` for more details.

## Author

Developed by **Fayaz Rasheed** — [www.turbulencerealm.com](https://www.turbulencerealm.com)

## License

[MIT](LICENSE) — Copyright (c) 2024 Fayaz Rasheed
