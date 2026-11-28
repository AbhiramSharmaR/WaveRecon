# Robust Shack-Hartmann Wavefront Reconstruction

Methods-validation baseline for wavefront reconstruction and turbulence
characterization from Shack-Hartmann wavefront-sensor time series, aimed at
satellite optical ground stations.

This is an engineering project, not a novelty claim. Every algorithm is a
provisional candidate. It is validated on synthetic ground truth first; lab
frames come last. No code path can command a physical mirror.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Module Reference](#module-reference)
  - [1. Configuration (`shwfs.config`)](#1-configuration-shwfsconfig)
  - [2. I/O (`shwfs.io`)](#2-io-shwfsio)
  - [3. Synthetic Data Generation (`shwfs.synthetic`)](#3-synthetic-data-generation-shwfssynthetic)
  - [4. Centroiding (`shwfs.centroiding`)](#4-centroiding-shwfscentroiding)
  - [5. Wavefront Reconstruction (`shwfs.reconstruction`)](#5-wavefront-reconstruction-shwfsreconstruction)
  - [6. Actuator / DM Commands (`shwfs.actuators`)](#6-actuator--dm-commands-shwfsactuators)
  - [7. Turbulence Estimation (`shwfs.turbulence`)](#7-turbulence-estimation-shwfsturbulence)
  - [8. Machine Learning Baselines (`shwfs.ml`)](#8-machine-learning-baselines-shwfsml)
  - [9. Evaluation & Benchmarking (`shwfs.evaluation`)](#9-evaluation--benchmarking-shwfsevaluation)
  - [10. Pipeline Orchestrator (`shwfs.pipeline`)](#10-pipeline-orchestrator-shwfspipeline)
  - [11. Visualization (`shwfs.viz`)](#11-visualization-shwfsviz)
- [Scripts](#scripts)
- [Configuration Files](#configuration-files)
- [Test Suite](#test-suite)
- [Setup](#setup)
- [Demo](#demo)
- [Using Real `.bmp` Frames](#using-real-bmp-frames)
- [Make Targets](#make-targets)
- [Safety](#safety)
- [Documentation](#documentation)
- [Future Work & Extension Points](#future-work--extension-points)

---

## Project Overview

The package implements a **complete end-to-end Shack-Hartmann wavefront
sensing pipeline**. All stages — from synthetic turbulent phase-screen
generation through centroiding, slope extraction, wavefront reconstruction,
DM command computation, turbulence parameter estimation, and ML-based
prediction — are implemented, tested, and benchmarked. Everything runs on
synthetic data with ground truth; real BMP frame ingestion is supported but
the sensor/DM parameters must be calibrated first.

### What is fully implemented

| Capability | Status |
|---|---|
| YAML-driven configuration with cross-file validation | ✅ Complete |
| Synthetic Kolmogorov/von Kármán phase screens with frozen flow | ✅ Complete |
| Full detector simulation (Gaussian spots, photon/read noise, crosstalk, bit depth) | ✅ Complete |
| Three centroiding methods (CoG, Weighted CoG, Iterative Weighted CoG) | ✅ Complete |
| Slope extraction with neighbour replacement | ✅ Complete |
| Fried-geometry Gamma matrix construction | ✅ Complete |
| Zonal reconstruction (regularized least squares) | ✅ Complete |
| Modal reconstruction (Noll Zernike basis, pseudoinverse) | ✅ Complete |
| FFT-based wavefront integration | ✅ Complete |
| Waffle-mode handling (off / project_out / constrain) | ✅ Complete |
| Gaussian DM influence model and SVD command matrix | ✅ Complete |
| Two-step and one-step command paths with stroke limits | ✅ Complete |
| Fried parameter (r0) estimation — naive & cross-coupling corrected | ✅ Complete |
| Coherence time (τ0) and Greenwood frequency estimation | ✅ Complete |
| τ0 from phase maps, Zernike coefficients, and slope series | ✅ Complete |
| ML reconstruction (SpotCNN and SlopeMLP) | ✅ Complete |
| Temporal prediction (GRU and MLP, persistence, linear AR baselines) | ✅ Complete |
| Predictive DM command evaluation | ✅ Complete |
| Ablation experiments with strict tuning/test separation | ✅ Complete |
| Latency benchmarking against frame interval | ✅ Complete |
| BMP frame reading, reference loading, image writing | ✅ Complete |
| Headless Matplotlib visualization (wavefront, Zernike, actuator, timing, prediction plots) | ✅ Complete |
| End-to-end pipeline (`Pipeline` class) with per-stage timing | ✅ Complete |
| Comprehensive test suite (10 test files) | ✅ Complete |

---

## Pipeline Architecture

The pipeline is split into a one-time **setup** phase and a per-frame **processing** loop:

```
                             ┌──────────────────────┐
                             │  YAML Configuration   │
                             │  (5 config files)      │
                             └──────────┬───────────┘
                                        │
                             ┌──────────▼───────────┐
                             │      SETUP PHASE      │
                             │                        │
                             │  Build Fried Geometry   │
                             │  Build Zonal Recon (R)  │
                             │  Build Modal Recon (Z+) │
                             │  Build Influence (H)    │
                             │  Build Command Mat (C)  │
                             │  Build One-Step (C·R)   │
                             │  Resolve Reference      │
                             └──────────┬───────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                  PER-FRAME LOOP                    │
              │                                                    │
              │  Detector Frame ──► Centroiding ──► Slopes ──►     │
              │  Zonal Recon ──► Modal Coefficients ──►            │
              │  Waffle Handling ──► DM Commands                   │
              │                                                    │
              │  Each stage timed at nanosecond resolution         │
              └─────────────────────────┬──────────────────────────┘
                                        │
              ┌─────────────────────────▼──────────────────────────┐
              │                SERIES-LEVEL OUTPUTS                 │
              │                                                    │
              │  r0 from Zernike variance ──► Fried parameter      │
              │  Temporal structure function ──► τ0 / Greenwood fG │
              │  Timing summary ──► Pass/fail vs frame interval    │
              └────────────────────────────────────────────────────┘
```

---

## Module Reference

### 1. Configuration (`shwfs.config`)

**File:** `src/shwfs/config.py` (796 lines)

**What it does:**
- Parses 5 YAML configuration files (`sensor.yaml`, `dm.yaml`, `pipeline.yaml`, `synthetic.yaml`, `ml.yaml`) into frozen dataclasses
- Validates every value and cross-file consistency at startup
- Detects `# ASSUMED PLACEHOLDER` annotations in YAML source and logs them
- Computes a stable SHA-256 configuration hash for result provenance
- Collects environment info (Python version, platform, package versions)

**Key types:**
| Dataclass | Purpose |
|---|---|
| `SensorConfig` | Lenslet geometry, pixel pitch, wavelength, pupil diameter, frame timing, bit depth, gain |
| `DMConfig` | Actuator grid, pitch, coupling, influence model, stroke limits, SVD truncation, calibration flag |
| `PipelineSettings` | Centroid method, threshold, window radius, gamma, waffle handling, Zernike mode count, reference mode |
| `SyntheticConfig` | r0, L0, wind speed/direction, frame count, noise model, phase-screen settings, disjoint seed lists |
| `MLConfig` | CNN reconstructor and GRU/MLP predictor hyperparameters, device selection |
| `PipelineConfig` | Aggregate of all five, plus config hash and assumed-field tracking |

**Computed properties on `SensorConfig`:**
- `n_subapertures`, `pupil_grid_nodes`, `subaperture_size_m`, `spot_separation_px`
- `rad_per_px`, `px_per_rad`, `phase_to_angle`, `phase_rad_per_px`, `pupil_demagnification`

**Cross-file validation rules:**
- Window radius must fit within the spot separation
- Detector frame must be large enough for the full lenslet array
- Zernike mode count cannot exceed the number of slope measurements or phase nodes
- DM actuator grid cannot extend past the pupil
- Tuning and test seeds must be disjoint with no duplicates

**Future work:**
- Replace all `# ASSUMED PLACEHOLDER` values with calibrated sensor/DM numbers
- Add support for non-square lenslet arrays
- Add more influence function models beyond `"gaussian"`

---

### 2. I/O (`shwfs.io`)

#### `frames.py` (165 lines)

**What it does:**
- Reads BMP frames via OpenCV (`cv2.imread`) with auto grayscale conversion
- Fail-soft series reader: unreadable, colour, or wrong-sized frames are logged and skipped
- Loads reference centroids from `.npy` or `.csv` files
- Writes 8-bit BMP images with optional scaling

**Key functions:**
| Function | Purpose |
|---|---|
| `read_bmp(path, expected_shape)` | Read one frame, raise on error |
| `read_bmp_series(directory, pattern="*.bmp")` | Read all matching frames, skip bad ones |
| `read_reference(path, expected_shape)` | Load `(N, N, 2)` reference centroids |
| `write_bmp(path, image, scale)` | Write a uint8 BMP |

**Future work:**
- Add FITS file support for astronomical cameras
- Add TIFF/PNG readers for alternative detector formats
- Support multi-extension file formats with metadata headers

#### `results.py` (51 lines)

**What it does:**
- JSON serializer that handles dataclasses, NumPy arrays, paths, and non-finite floats
- `write_json` / `read_json` helpers with auto parent-directory creation

**Future work:**
- Add HDF5 output support for large array storage
- Add CSV export for tabular metrics

---

### 3. Synthetic Data Generation (`shwfs.synthetic`)

#### `phase_screen.py` (256 lines)

**What it does:**
- Generates FFT-based Kolmogorov / von Kármán phase screens
  - PSD: `Φ(f) = 0.0229 · r0^(-5/3) · (f² + 1/L0²)^(-11/6)`
- Adds 3 levels of subharmonic plane waves below the grid fundamental
- Frozen-flow time series via bilinear interpolation with nearest-edge padding
- Samples the continuous screen onto the Fried grid nodes via bilinear interpolation
- Computes the phase structure function `D_φ(r)` and its log-log slope
- Computes the implied τ0 from r0 and wind speed: `τ0 = 0.314 · r0 / v`

**Key functions:**
| Function | Purpose |
|---|---|
| `generate_phase_screen(rng, spec)` | One periodic phase screen in radians |
| `frozen_flow_series(screen, ...)` | `(n_frames, n, n)` shifted screens |
| `sample_phase_nodes(screen, ...)` | Sample onto the Fried grid |
| `structure_function(phase, dx, max_sep)` | Measured structure function |
| `tau0_from_r0_wind(r0, wind_speed)` | Implied coherence time |

**Future work:**
- Multi-layer turbulence model (multiple phase screens at different altitudes and wind velocities)
- Non-Kolmogorov exponents (sub/super-Kolmogorov spectra)
- Finite-aperture temporal averaging within each exposure
- Scintillation effects for strong-turbulence regimes

#### `sensor_sim.py` (269 lines)

**What it does:**
- Full detector simulation: phase nodes → Fried slopes → spot positions → Gaussian rendering → noise → quantization
- The noise model includes: photon noise (Poisson), read noise (Gaussian), dark current, and optical crosstalk (3×3 kernel convolution)
- Spots are rendered as normalized 2D Gaussians with configurable `spot_sigma_px`
- Output is clipped and quantized to the configured bit depth (uint16)
- `generate_synthetic_series()` orchestrates the full pipeline: phase screen → frozen flow → sample → render → stack

**Key types:**
| Type | Purpose |
|---|---|
| `SensorFrame` | One simulated frame + true centroids, slopes, reference |
| `SyntheticSeries` | Full time series + all ground-truth arrays |
| `SensorSimulator` | Stateful renderer with the sensor geometry cached |

**Future work:**
- Anisoplanatic effects (field-dependent seeing)
- Partial illumination / vignetted subapertures at the pupil edge
- Background sky brightness model
- Extended-source (laser guide star) spot elongation

#### `dm_sim.py` (78 lines)

**What it does:**
- DM simulation using the placeholder Gaussian influence function
- Single-actuator poke map computation
- Regularized least-squares command fitting: `C = (H^T H + αI)^(-1) H^T`
- Closed-loop residual calculation: `residual = phase - H @ commands`

**Future work:**
- Measured interaction matrix support (replace `"gaussian"` model)
- Non-linear actuator response curves
- Hysteresis and creep modelling
- Multi-DM systems (woofer-tweeter)

---

### 4. Centroiding (`shwfs.centroiding`)

#### `base.py` (220 lines) — Shared infrastructure

**What it does:**
- Extracts `(N, N, 2r+1, 2r+1)` square windows around integer reference positions with zero-padding for edge subapertures
- Computes per-window background (border-ring median), noise (`1.4826 × MAD`), and peak
- Background-subtracts and thresholds signal pixels
- Computes local centroids from arbitrary weight maps
- Finalizes results with absolute coordinates, saturation/edge/dark flags, and quality metrics (SNR, flux)

**Key types:**
| Type | Purpose |
|---|---|
| `CentroidResult` | Centroids, valid mask, SNR, background, flux, and per-subaperture flags |
| `WindowSet` | Extracted windows, integer centres, and clipping mask |

#### `cog.py` (149 lines) — Centre-of-Gravity

**What it does:**
- Gamma-corrected centre-of-gravity: `weight = signal^γ`
- Default `γ=4` (fourth-order correction); `γ=1` is plain CoG
- Pure NumPy implementation, with an optional Numba JIT kernel (`@njit(cache=True)`) for the per-window loop
- Numba is not a required dependency; it is used only when explicitly requested and installed

**Future work:**
- Matched-filter centroiding (requires a spot template)
- Correlation centroiding (cross-correlate with a reference spot)
- GPU-accelerated centroiding for real-time operation

#### `weighted.py` (160 lines) — Gaussian-Weighted CoG

**What it does:**
- **Weighted CoG**: single-pass Gaussian weight centred on the window centre
  - `weight_sigma_px` defaults to half the window radius
- **Iterative Weighted CoG (IWCoG)**: re-centres the Gaussian on the current centroid estimate each iteration until convergence (`tolerance_px < 1e-3`, default max 5 iterations)

#### `slopes.py` (110 lines) — Slope extraction

**What it does:**
- Converts centroid displacements `(centroids - reference)` to wavefront slopes in radians via `rad_per_px`
- Invalid subapertures are zeroed
- **Neighbour replacement**: invalid slopes are replaced by the mean of their valid 8-connected neighbours
- Tracks `n_invalid`, `n_replaced`, `n_unreplaced`, and `valid_fraction` per frame

**Future work:**
- Slope-based subaperture quality weighting (use SNR or flux as weights)
- Iterative invalid-slope filling beyond one pass
- Circular pupil masking in the slope extraction stage

---

### 5. Wavefront Reconstruction (`shwfs.reconstruction`)

#### `fried_geometry.py` (139 lines)

**What it does:**
- Builds the Fried `Gamma` matrix: `(2N², (N+1)²)` mapping phase nodes to x/y slopes
  - `sx[i,j] = 0.5·(W[i,j+1] + W[i+1,j+1] - W[i,j] - W[i+1,j]) / d`
  - Same pattern for `sy`
- Computes circular pupil masks (with optional central obstruction) for both phase nodes and subapertures
- Provides `flatten_slopes` / `unflatten_slopes` and `flatten_phase` / `unflatten_phase` helpers

#### `zonal.py` (103 lines)

**What it does:**
- Builds the regularized zonal reconstructor:
  - `R = (Γᵀ Γ + α I + Σ wₖ cₖ cₖᵀ)⁻¹ Γᵀ`
- Optional constraint rows (e.g., waffle basis) for the constrained variant
- Per-frame operation: single matrix-vector product `phase = R @ slopes`

**Future work:**
- Sparse-matrix or iterative solvers (CG, GMRES) for large lenslet counts
- Weighted least-squares using per-subaperture noise estimates

#### `modal.py` (407 lines)

**What it does:**
- Full Noll-indexed Zernike basis implementation:
  - `noll_index(n, m)`, `noll_to_nm(j)`, `radial_polynomial(n, m, ρ)`, `zernike_mode(n, m, ρ, θ)`
  - Noll normalization: unit RMS over the unit disk
- Numerical Kolmogorov/Noll coefficient variances via Gauss-Legendre quadrature (24 radial × 48 angular nodes)
  - Validated against Noll (1976) published values in the test suite
- `ZernikeProjector`: least-squares Zernike decomposition/synthesis with a precomputed pseudoinverse
- `ModalReconstructor`: modal slope reconstructor `Z+` built by pseudoinverting `Γ @ basis`
- **Crosstalk-aware modal fit**: accepts a known `(n_slopes, n_slopes)` cross-coupling matrix `M`, so `Z+ = pinv(M @ Γ @ basis)` corrects for measured slope crosstalk

**Future work:**
- Karhunen-Loève mode basis (data-driven from observed covariance)
- Disk-harmonic or annular Zernike modes for obstructed pupils
- Modal gain optimization via per-mode loop control

#### `waffle.py` (79 lines)

**What it does:**
- Generates the checkerboard waffle basis on the Fried grid: `(-1)^(i+j)`
- Normalized to unit Euclidean norm
- `waffle_content()`: measures the fractional waffle component `|<phase, basis>| / ||phase||`
- `project_out_waffle()`: removes the waffle component from a phase map
- `waffle_constraint()`: returns a one-row constraint matrix for the zonal normal equations

#### `fft_recon.py` (73 lines)

**What it does:**
- FFT-based wavefront integration from a `(2, N, N)` slope map
  - `Ŵ(k) = (-i kₓ ŝₓ - i kᵧ ŝᵧ) / (kₓ² + kᵧ²)`
  - Piston (DC) mode set to zero
- Optional Tikhonov regularization on the denominator
- Used by the τ0-from-slopes estimator; also available as a fast alternative to the dense zonal inverse

**Future work:**
- Hudgin or Southwell geometry variants for the FFT integration
- Multigrid or finite-element wavefront reconstruction for irregular pupil shapes

---

### 6. Actuator / DM Commands (`shwfs.actuators`)

#### `influence.py` (150 lines)

**What it does:**
- Builds the placeholder Gaussian influence matrix `H`:
  - `H[i,k] = exp(-||rᵢ - rₖ||² / (2σ²))` where `σ` is derived from the configured `coupling`
- Computes SVD diagnostics (singular values, rank, condition number)
- Builds the regularized, truncated SVD command matrix `C`:
  - `C = V diag(s / (s² + α)) Uᵀ` for singular values above `svd_truncation × s_max`

**Future work:**
- Measured interaction matrix support (poke matrix from real DM calibration)
- Alternative influence models (bilinear, cubic spline, measured)
- Zonal influence function identification from closed-loop telemetry

#### `commands.py` (205 lines)

**What it does:**
- **Two-step path**: `A = C × W` (command matrix × phase map)
- **One-step path**: `A = (C × R) × s` (precomputed slope-to-command matrix × slopes)
- **Stroke limiting**: clip or refuse mode
  - `clip`: saturates commands at `[stroke_min_rad, stroke_max_rad]` and logs a warning
  - `refuse`: raises `StrokeLimitError` if any command exceeds limits
- **File-only command writer**:
  - Outputs `.npy` or `.csv` plus a JSON safety sidecar
  - Refuses hardware-intent output unless `dm.calibration_validated = true`
  - Even validated writes are file-only; there is no hardware interface

**Future work:**
- Temporal command filtering (leaky integrator, Smith predictor)
- Multi-frame command averaging for noise reduction
- Command matrix update from real-time interaction matrix measurements

---

### 7. Turbulence Estimation (`shwfs.turbulence`)

#### `r0_estimation.py` (337 lines)

**What it does:**
- **Naive Kolmogorov/Noll fit**: `var(aⱼ) = cⱼ · (D/r0)^(5/3)` → log-space mean ratio
- **Cross-coupling corrected fit**: maximum-likelihood fit of `Cov(a_meas) = M · diag(cⱼ · scale) · Mᵀ`
  - Uses `scipy.optimize.minimize_scalar` on the negative log-likelihood
  - Reports uncertainty from the Fisher information (curvature of the log-likelihood)
- Returns `R0Result` with: `r0_m`, `uncertainty_m`, `n_modes`, `n_used_modes`, `valid` flag, `log_offset`, `residual_scatter`

**Future work:**
- DIMM-style differential-motion r0 estimation
- Multi-wavelength r0 scaling
- Layer-resolved Cn² profiling (SLODAR, MASS)

#### `tau0_estimation.py` (364 lines)

**What it does:**
- Computes the temporal phase structure function: `D_τ(τ) = <(φ(t+τ) - φ(t))²>`
- Fits the Kolmogorov short-lag law: `D_τ(τ) = C_t · (τ/τ0)^(5/3)` over the first few lags
- Three input paths:
  1. **Phase maps** → `estimate_tau0()`
  2. **Zernike coefficients** → `estimate_tau0_from_coefficients()` (projects back to phase)
  3. **Slope series** → `estimate_tau0_from_slopes()` (FFT-integrates each frame, then phase analysis)
- Reports `Tau0Result` with: `tau0_s`, `uncertainty_s`, `greenwood_frequency_hz`, `valid` flag, `fitted_slope`, `n_fit_lags`, `n_lags_below_tau0`
- Validity requires ≥ 2 fit lags with ≥ 2 lags below the fitted τ0

**Future work:**
- Bayesian temporal parameter estimation with posterior uncertainty
- Spatio-temporal structure function analysis for wind profiling
- Online (recursive) τ0 estimation from streaming frames

---

### 8. Machine Learning Baselines (`shwfs.ml`)

#### `datasets.py` (330 lines)

**What it does:**
- Generates deterministic reconstruction datasets from synthetic seeds:
  - Feature types: `"spot_images"` (normalized detector images) or `"slopes"` (true slope maps)
  - Targets: Zernike coefficients from true phase maps via least-squares projection
- Generates prediction time series: Zernike coefficient sequences from frozen-flow synthetic data
- Builds context/target training windows with strict train/validation splitting
- Enforces the tuning/test seed separation: training seeds must be a subset of `tuning_seeds`

**Key types:**
| Type | Purpose |
|---|---|
| `ReconstructionDataset` | Features, targets, true phase, basis, masks, provenance |
| `PredictionSeries` | Coefficient time series with its seed and frame interval |

#### `reconstructor.py` (380 lines)

**What it does:**
- **SpotCNN**: 3-layer convolutional network for spot images
  - `Conv2d(1→H, 5×5)` → ReLU → MaxPool → `Conv2d(H→2H, 3×3)` → ReLU → MaxPool → `Conv2d(2H→4H, 3×3)` → ReLU → AdaptiveAvgPool → FC → Zernike coefficients
- **SlopeMLP**: 3-layer fully-connected network for flattened slope maps
  - `Linear → ReLU → Linear → ReLU → Linear → Zernike coefficients`
- Deterministic training with MSE loss, Adam optimizer, z-score normalization
- Best model selected by validation loss; checkpoint save/load with provenance

**Future work:**
- U-Net or attention-based reconstructors
- Phase-domain loss (reconstruct the phase map directly, not just Zernike coefficients)
- Self-supervised pretraining on unlabelled frames
- Transfer learning from simulation to real data

#### `predictor.py` (684 lines)

**What it does:**
- **Deterministic baselines**:
  - Persistence forecast: repeat the last observation
  - Linear autoregression: `xₜ = A · [xₜ₋₁, ..., xₜ₋ₚ]` fitted by least squares
- **Learned predictor (`TemporalPredictor`)**:
  - GRU encoder: `GRU(input_size, hidden_size)` → `Linear(hidden_size, horizon × input_size)`
  - MLP encoder: `Linear → ReLU → Linear → ReLU` → `Linear(hidden_size, horizon × input_size)`
  - Maps `(batch, context, features)` → `(batch, horizon, features)`
- Full training pipeline with z-score normalization, early stopping on validation loss
- **Predictive DM command evaluation**: compares hold-current commands with predicted commands against the ideal future command, respecting stroke limits
- Checkpoint save/load for both model weights and normalization parameters

**Future work:**
- Transformer-based temporal predictors
- Longer-horizon multi-step prediction with uncertainty quantification
- Ensemble or Bayesian prediction for calibrated confidence intervals
- Real-time inference optimization (ONNX export, TensorRT)

---

### 9. Evaluation & Benchmarking (`shwfs.evaluation`)

#### `metrics.py` (174 lines)

**What it does:**
- General-purpose `rms()` with optional mask and NaN handling
- Centroid RMS (pixels), wavefront RMS (radians), Zernike coefficient RMS (radians)
- Residual wavefront RMS after DM correction: `rms(phase - H @ commands)`
- Waffle projection metric
- `r0_relative_error` and `tau0_relative_error` relative to ground truth
- `prediction_rms` for temporal prediction evaluation

#### `benchmark.py` (181 lines)

**What it does:**
- Summarizes per-stage timing arrays: mean, median, 95th percentile, max (all in ms)
- Compares total per-frame latency with the configured `frame_interval_s`
- Explicit **pass/fail** decision: median total < frame interval
- Outputs: CSV, Markdown table, and `BenchmarkResult` dataclass

#### `experiments.py` (302 lines)

**What it does:**
- **Ablation framework** with strict tuning/test separation:
  1. Define variant configurations (e.g., `cog_r8`, `weighted_r8`, `iwcog_r8`, `cog_r6`, `cog_r10`)
  2. Run all variants on **tuning seeds** only → select the best by mean wavefront RMS
  3. Score the selected variant exactly once on the disjoint **test seeds**
  4. Lab frames are explicitly rejected from any tuning path
- Outputs: JSON, CSV, and Markdown report with per-variant metrics

**Default ablation variants:**
| Variant | Centroid Method | Window Radius |
|---|---|---|
| `cog_r8` | CoG | 8 px |
| `weighted_r8` | Weighted CoG | 8 px |
| `iwcog_r8` | IWCoG | 8 px |
| `cog_r6` | CoG | 6 px |
| `cog_r10` | CoG | 10 px |

**Future work:**
- Multi-parameter ablation (grid search or Bayesian optimization)
- Noise-level and r0 sweeps as ablation dimensions
- Automated ablation report generation with significance tests
- Real-frame ablations (once calibrated sensor data is available)

---

### 10. Pipeline Orchestrator (`shwfs.pipeline`)

**File:** `src/shwfs/pipeline.py` (447 lines)

**What it does:**
- **`Pipeline.__init__`**: builds all large operators once:
  - Fried Gamma matrix, zonal reconstructor R, modal Z+, DM influence H, command matrix C, one-step C·R
  - Resolves the reference centroids (geometric, file, or calibration_block)
  - Allocates output buffers for in-place computation
- **`Pipeline.process_frame`**: per-frame processing with per-stage nanosecond timing:
  1. Preprocess (validate shape)
  2. Centroiding (dispatch to `cog`, `weighted`, or `iwcog`)
  3. Slope extraction (with optional neighbour replacement)
  4. Zonal reconstruction (`R @ slopes` → phase map, scaled to optical-phase radians)
  5. Modal decomposition (`Z+ @ slopes` → Zernike coefficients)
  6. Waffle handling (`project_out` or implicit from constraints)
  7. Command generation (two-step `C @ W` or one-step `(C·R) @ s`, with stroke limits)
- **`Pipeline.process_series`**: iterates over a frame stack, runs calibration-block reference if needed, computes r0 and τ0, collects timing arrays
- **`Pipeline.calibrate_reference`**: median-based reference calibration from a block of initial frames

**Key outputs per frame (`FrameResult`):**
- `centroids`, `slopes`, `wavefront`, `zernike`, `commands`
- `valid` mask, `valid_fraction`, `frame_valid` flag
- `n_invalid`, `n_replaced`, `n_unreplaced`, `n_clipped`
- `raw_commands_within_limits`, per-stage `timing_ns`

**Key outputs per series (`SeriesResult`):**
- All per-frame arrays stacked, plus `r0` (`R0Result`), `tau0` (`Tau0Result`), and timing arrays

**Future work:**
- Real-time streaming mode (process frames as they arrive, not batch)
- Closed-loop simulation mode (apply DM correction, generate new frame, iterate)
- GPU acceleration for the matrix-vector products
- Adaptive reference update during long series

---

### 11. Visualization (`shwfs.viz`)

**File:** `src/shwfs/viz.py` (209 lines)

**What it does:**
- All plots use Matplotlib's non-interactive `Agg` backend (headless-safe)
- **`plot_wavefront`**: single wavefront map with symmetric RdBu_r colour scale
- **`plot_wavefront_comparison`**: side-by-side estimated, truth, and residual maps
- **`plot_zernike_series`**: first N Zernike coefficient time series (Noll j labelling)
- **`plot_actuator_map`**: DM command map on its square grid
- **`plot_timing`**: per-stage median bar chart with frame-interval guideline
- **`plot_prediction_vs_horizon`**: prediction error curves vs. horizon

**Future work:**
- Interactive web-based visualization (Plotly or Bokeh)
- Animated wavefront evolution
- Pupil-mapped overlay of centroid arrows
- Publication-quality figure styling presets

---

## Scripts

| Script | Purpose | Key CLI flags |
|---|---|---|
| `scripts/run_pipeline.py` | End-to-end demo/real-frame pipeline | `--config-dir`, `--frames`, `--seed`, `--n-frames`, `--benchmark`, `--command-mode`, `--predictor-checkpoint` |
| `scripts/run_synthetic.py` | Generate and validate synthetic data | `--config-dir`, `--output-dir`, `--seed` |
| `scripts/run_ablations.py` | Run the ablation experiment | `--config-dir`, `--output-dir`, `--n-frames` |
| `scripts/train_ml.py` | Train ML reconstruction and prediction baselines | `--config-dir`, `--output-dir`, `--device`, `--quick`, `--skip-reconstructor`, `--skip-predictor` |
| `scripts/make_tables.py` | Aggregate outputs into summary Markdown tables | `--output-dir` |

---

## Configuration Files

All sensor, DM, optical and tuning numbers live in `configs/`:

| File | Contents |
|---|---|
| `sensor.yaml` | Lenslet count, pitch, focal length, pixel size, frame size, wavelength, pupil diameter, frame interval, bit depth, obstruction ratio, spot sigma, gain |
| `dm.yaml` | Actuator grid, pitch, coupling, influence model, stroke limits, regularization, SVD truncation, calibration flag |
| `pipeline.yaml` | Centroid method, threshold sigma, window radius, gamma, background subtraction, waffle handling, Zernike modes, zonal regularization, reference mode, neighbour replacement, min valid fraction |
| `synthetic.yaml` | r0, L0, wind speed/direction, frame count, noise (photons/spot, read noise, dark current, crosstalk), phase-screen settings (grid size, method, scale factor, subharmonics), disjoint seed lists (tuning, test, demo) |
| `ml.yaml` | Reconstructor (input type, epochs, batch size, learning rate, hidden channels, Zernike modes, train/val samples, seed) and predictor (model type, horizon, context, hidden size, epochs, batch size, learning rate, train sequences, seed), device |

> **Note:** Every placeholder is annotated `# ASSUMED PLACEHOLDER`. The loader logs each assumed value at startup. Replace them with calibrated values and remove the annotation before using real data.

---

## Test Suite

| Test file | Covers |
|---|---|
| `tests/conftest.py` | Shared fixtures (mini config, sensor, synthetic series, pipeline) |
| `tests/test_config.py` | Config loading, validation, placeholder detection, cross-validation rules |
| `tests/test_centroiding.py` | CoG, weighted, IWCoG centroiding on synthetic spots |
| `tests/test_reconstruction.py` | Fried geometry, zonal, modal, FFT, waffle, Zernike polynomials, Noll variances |
| `tests/test_actuators.py` | Influence matrix, command matrix, stroke limits, command file writing |
| `tests/test_synthetic.py` | Phase screens, frozen flow, structure function, sensor simulation |
| `tests/test_turbulence.py` | r0 estimation (naive + cross-coupling), τ0 estimation (all three paths) |
| `tests/test_pipeline.py` | End-to-end pipeline, process_frame, process_series, calibration block |
| `tests/test_evaluation.py` | Metrics, benchmark, ablation experiments |
| `tests/test_io_frames.py` | BMP reading/writing, reference loading, JSON results |

---

## Setup

Requirements: Python 3.10+ (the development environment uses 3.13), GNU Make,
and the packages in `pyproject.toml`.

```bash
make install
make test
```

`make install` creates `.venv` and installs the package in editable mode with
development dependencies. On Windows the Makefile uses
`.venv/Scripts/python.exe`; on POSIX it uses `.venv/bin/python`.

If `make` is unavailable, run the equivalent commands directly:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"   # Windows
.venv/bin/python -m pip install -e ".[dev]"           # POSIX
```

### Dependencies

| Package | Version | Purpose |
|---|---|---|
| `numpy` | ≥ 1.24 | Array computation, linear algebra |
| `scipy` | ≥ 1.10 | Optimization, interpolation, convolution |
| `opencv-python` | ≥ 4.8 | BMP frame I/O |
| `matplotlib` | ≥ 3.7 | Visualization |
| `torch` | ≥ 2.2 | ML baseline models |
| `PyYAML` | ≥ 6.0 | Configuration loading |
| `numba` | ≥ 0.59 | (Optional) JIT acceleration for CoG kernel |

---

## Demo

```bash
make demo
```

The demo generates a synthetic series, runs the full pipeline, and writes
wavefront maps, Zernike coefficients, actuator maps, r0/τ0 with
uncertainties, a prediction-versus-horizon plot and a per-stage timing table
into `outputs/demo/`.

---

## Using Real `.bmp` Frames

1. Put the frames in a directory (not committed; `data/` and `*.bmp` are
   ignored).
2. Replace the placeholder values in `configs/sensor.yaml`, `dm.yaml` and
   `pipeline.yaml` with calibrated values.
3. Set `pipeline.reference_mode` to `file` with a reference-spot file, or to
   `calibration_block` to use the first frames as the reference.
4. Run `python scripts/run_pipeline.py --config-dir configs --frames <dir>`.

Lab frames are never used for tuning. Tuning uses only
`synthetic.seeds.tuning_seeds`; scoring uses only disjoint `test_seeds`.

---

## Make Targets

| Target | Action |
|---|---|
| `make install` | Create the virtual environment and install the package |
| `make test` | Run pytest |
| `make demo` | Synthetic end-to-end demo into `outputs/demo/` |
| `make lint` | Ruff checks on `src/`, `tests/` and `scripts/` |
| `make bench` | Per-stage latency benchmark into `outputs/bench/` |

---

## Safety

`configs/dm.yaml` has `calibration_validated: false` by default. Command
generation only writes files and enforces the configured stroke limits. It
refuses hardware-intent output until the flag is explicitly enabled after a
documented calibration review.

---

## Documentation

* `docs/requirements_spec.md` — scope, inputs, outputs and acceptance criteria.
* `docs/design_note.md` — pipeline diagram, setup/per-frame split and layouts.
* `docs/assumptions.md` — every placeholder and numerical convention.
* `docs/c_port_plan.md` — candidate stages for a later C port.

---

## Future Work & Extension Points

The following sections outline what needs to be done to evolve each pipeline
stage from a synthetic-validated baseline toward a production-grade system.

### Sensor Integration
- **Replace assumed placeholders**: every `# ASSUMED PLACEHOLDER` in the YAML configs must be replaced with calibrated values from the real sensor and DM hardware
- **Add FITS/TIFF I/O**: support astronomical camera output formats beyond BMP
- **Non-square lenslet arrays**: generalize the grid geometry for hexagonal or irregular layouts
- **Partial subaperture handling**: mask subapertures vignetted by the pupil edge or spider arms

### Turbulence Modelling
- **Multi-layer phase screens**: altitude-dependent layers with different wind vectors for more realistic anisoplanatic simulation
- **Cn² profiling**: SLODAR/MASS-like vertical turbulence profiling from slope cross-correlations
- **Non-Kolmogorov exponents**: support phase-structure-function exponents ≠ 5/3 for specific sites

### Wavefront Reconstruction
- **Sparse/iterative solvers**: CG or GMRES for large lenslet counts where the dense `R` matrix is impractical
- **Karhunen-Loève modes**: optimal basis from observed turbulence statistics, replacing the Zernike basis
- **GPU acceleration**: offload the matrix-vector products to CUDA for real-time operation

### DM Control
- **Measured interaction matrix**: replace the placeholder Gaussian influence with a real poke matrix
- **Closed-loop simulation**: iterative correct → sense → correct with configurable loop gain
- **Temporal control law**: leaky integrator, predictive control, or Smith predictor
- **Multi-DM support**: woofer-tweeter configurations

### Machine Learning
- **Architecture improvements**: U-Net, vision transformer, or attention-based reconstructors
- **Sim-to-real transfer**: domain adaptation or fine-tuning on a small set of real frames
- **Uncertainty quantification**: Bayesian or ensemble methods for prediction confidence
- **Real-time inference**: ONNX export, TensorRT optimization, batched GPU inference

### Operations
- **Real-time streaming**: process frames from a live camera at the frame rate
- **Telemetry logging**: time-stamped output of all pipeline stages for post-analysis
- **C/C++ port**: the per-frame critical path (centroiding, matrix products) is a candidate for a C port (see `docs/c_port_plan.md`)
- **Dashboard**: live visualization of r0, τ0, Strehl, and loop performance
