# Design note

## 1. Pipeline

```mermaid
flowchart LR
    subgraph Setup["Setup (once)"]
        S1[Load and validate YAML]
        S2[Build Fried geometry: Gamma, pupil mask]
        S3[Build zonal R and modal Z+]
        S4[Build DM influence H and command C]
        S5[Preallocate per-frame buffers]
    end

    subgraph Frame["Per-frame path"]
        F1[BMP / synthetic frame]
        F2[Dark and background subtraction]
        F3[Windowed centroiding]
        F4[Valid-subaperture mask and neighbour replacement]
        F5[Slopes s]
        F6[W = R s]
        F7[a = Z+ s]
        F8[Waffle handling]
        F9[DM actuator map]
        F10[Timing log]
    end

    subgraph Series["Series-level"]
        T1[r0 from Zernike variances]
        T2[tau0 from temporal structure function]
        T3[Prediction at horizon h]
        T4[Metrics, benchmark, ablations]
    end

    S1 --> S2 --> S3 --> S4 --> S5
    F1 --> F2 --> F3 --> F4 --> F5
    F5 --> F6 --> F8
    F5 --> F7 --> F8
    F8 --> F9
    F1 --> F10
    F7 --> T1
    F7 --> T2
    F7 --> T3
    T1 --> T4
    T2 --> T4
    T3 --> T4
```

The production path is plain Python modules. Notebooks, if used at all, are for
exploration only and never imported by the pipeline.

## 2. Setup / per-frame contract

All large matrices are built once by a `PipelineSetup` object:

| Matrix | Shape | Meaning |
|---|---|---|
| `Gamma` | `(2 N_valid, N_nodes)` | Fried slope operator: each slope is the average of four phase nodes |
| `R` | `(N_nodes, 2 N_valid)` | Regularised zonal reconstructor |
| `Zplus` | `(M, 2 N_valid)` | Noll Zernike least-squares projector |
| `H` | `(N_nodes, N_act)` | DM influence matrix |
| `C` | `(N_act, N_nodes)` | Regularised DM command matrix |

The per-frame functions receive these arrays plus preallocated output buffers.
They do not allocate large arrays and do not re-validate shapes. Validation
happens in `load_config` and in the setup constructors.

## 3. Array layouts and units

* Phase and wavefront `W`: radians of optical phase at
  `sensor.wavelength_m`; shape `(N+1, N+1)` on the Fried grid, flattened in
  row-major order for linear algebra.
* Slopes `s`: radians of wavefront slope; shape `(2 N_valid,)`, ordered as all
  valid `x` slopes followed by all valid `y` slopes.
* Centroids: pixels, `(N, N, 2)` with the last axis `(x, y)`.
* Zernike coefficients: radians, Noll indexing, piston excluded.
* Actuator commands: radians of wavefront, shape `(N_act,)`.
* Spot images: `(H, W)` uint16 (or float before quantisation).

The detector slope scale is `pixel_size_m / focal_length_m` radians per pixel.
The nominal spot separation is `lenslet_pitch_m / pixel_size_m` pixels.

## 4. Fried geometry

For an `N x N` lenslet array the phase grid has `(N+1) x (N+1)` nodes. For
subaperture `(i, j)` the two slopes are

```
sx[i,j] = 0.5 * (W[i,j+1] + W[i+1,j+1] - W[i,j] - W[i+1,j]) / d
sy[i,j] = 0.5 * (W[i+1,j] + W[i+1,j+1] - W[i,j] - W[i,j+1]) / d
```

with `d` the subaperture size. `Gamma` contains the four `±0.5/d` entries per
slope. The checkerboard (`+1, -1, +1, ...`) phase pattern lies in the null
space of `Gamma`; that is the waffle mode.

## 5. Waffle handling

`off` leaves the waffle component in `W`. `project_out` removes the component
along the waffle basis after reconstruction. `constrain` adds a soft or hard
constraint to the zonal normal equations. The waffle-content metric is the
normalised inner product with the waffle basis.

## 6. Modal reconstruction

Zernike polynomials use Noll indexing and unit RMS over the unit disk. The
derivative matrix is evaluated on the pupil and projected onto the same
subaperture sampling as `Gamma`. The least-squares fit is `a = Zplus s`. The
crosstalk-aware variant is a stub in the first pass.

## 7. Turbulence estimation

* `r0`: fit measured Zernike variances to Kolmogorov/Noll variances computed
  from the phase structure function. The fit returns `r0` and a least-squares
  uncertainty. The cross-coupling-corrected variant is a stub.
* `tau0`: temporal structure function of phase maps, or of modal coefficients
  projected back onto phase maps. Fit the 5/3 power law over the first few
  short lags; the temporal coefficient follows from the documented relations
  `tau0 = 0.134 / fG`, `fG = 0.427 v / r0`, hence
  `tau0 ~ 0.314 r0 / v` and `D_tau ~ (tau / tau0)**(5/3)`. Report
  `valid=False` when fewer than two lags lie below `tau0`. A slope-based
  variant is a stub because the slope structure function has a different
  small-lag power law.

## 8. Safety and reproducibility

* `actuators/commands.py` writes `.npy`/`.csv` files only. It refuses to emit a
  hardware-intent file unless `dm.calibration_validated` is true, and it clips
  or refuses commands outside the configured stroke.
* Every random generator is seeded explicitly; the config hash and environment
  information accompany every result table.
* Tuning and test seeds are validated as disjoint at load time, and the
  experiment runner re-checks before scoring.

## 9. Fail-soft policy

`io.frames.read_bmp_series` logs and skips unreadable or wrong-sized frames.
The centroiding stage flags dark, saturated or out-of-window subapertures. The
slope stage replaces flagged slopes with a neighbour estimate when enabled and
counts the replacements per frame. Series-level statistics record how many
frames and subapertures were affected.
