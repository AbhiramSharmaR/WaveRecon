# Assumptions and placeholders

Every value below is an **ASSUMED PLACEHOLDER**, not a measurement or a
specification of a real instrument. The YAML loader detects the
`# ASSUMED PLACEHOLDER` comments and logs every path and value at start-up.
Replace the values with calibrated laboratory or site values and remove the
comment before using the pipeline on real data.

## Sensor (`configs/sensor.yaml`)

| Key | Placeholder | Unit | Notes |
|---|---:|---|---|
| `lenslet_count` | 10 | lenslets/side | square lenslet array |
| `lenslet_pitch_m` | 0.0002 | m | pitch at the demagnified lenslet array |
| `focal_length_m` | 0.4 | m | lenslet focal length |
| `pixel_size_m` | 1.0e-5 | m | detector pixel pitch |
| `frame_width_px` | 320 | px | detector width |
| `frame_height_px` | 320 | px | detector height |
| `wavelength_m` | 500e-9 | m | sensing wavelength |
| `pupil_diameter_m` | 0.2 | m | telescope pupil |
| `frame_interval_s` | 0.003 | s | time between frames |
| `bit_depth` | 12 | bit | detector ADC depth |
| `pupil_obstruction_ratio` | 0.0 | fraction | central obstruction |
| `spot_sigma_px` | 1.8 | px | Gaussian spot width used only by the simulator |
| `gain_e_per_adu` | 50.0 | e-/ADU | detector gain used only by the simulator |

Derived (not independent placeholders): subaperture size 0.02 m, nominal spot
separation 20 px, slope scale 2.5e-5 rad/px, pupil demagnification 100.

## Deformable mirror (`configs/dm.yaml`)

| Key | Placeholder | Unit | Notes |
|---|---:|---|---|
| `actuator_grid` | 8 | actuators/side | square layout |
| `actuator_pitch_m` | 0.025 | m | pupil-plane pitch |
| `coupling` | 0.15 | fraction | nearest-neighbour coupling |
| `influence_model` | `gaussian` | - | provisional placeholder model |
| `stroke_min_rad` | -3.0 | rad | wavefront command limit |
| `stroke_max_rad` | 3.0 | rad | wavefront command limit |
| `regularization` | 1.0e-3 | - | influence pseudo-inverse |
| `svd_truncation` | 1.0e-6 | fraction | singular-value cutoff |

`calibration_validated: false` is a **safety default**, not a placeholder. It
must stay false until a documented calibration review.

## Pipeline (`configs/pipeline.yaml`)

| Key | Placeholder | Notes |
|---|---:|---|
| `centroid_method` | `cog` | candidates: `cog`, `weighted`, `iwcog` |
| `threshold_sigma` | 5.0 | tuned on tuning seeds only |
| `window_radius_px` | 8 | tuned |
| `gamma` | 4.0 | 4th-order gamma correction |
| `background_subtraction` | `true` | provisional |
| `background_frames` | 8 | provisional |
| `waffle_handling` | `project_out` | `off`, `project_out`, `constrain` |
| `zernike_modes` | 20 | tuned |
| `zonal_regularization` | 1.0e-3 | tuned |
| `reference_mode` | `geometric` | `geometric`, `file`, `calibration_block` |
| `reference_file` | `null` | path when `reference_mode=file` |
| `calibration_block_frames` | 10 | provisional |
| `neighbor_replacement` | `true` | fail-soft replacement |
| `min_valid_fraction` | 0.5 | provisional |

## Synthetic scenario (`configs/synthetic.yaml`)

| Key | Placeholder | Unit | Notes |
|---|---:|---|---|
| `r0_m` | 0.05 | m | Fried parameter at the sensing wavelength |
| `l0_m` | 25.0 | m | outer scale |
| `wind_speed_m_s` | 1.6 | m/s | frozen-flow speed |
| `wind_direction_deg` | 0.0 | deg | frozen-flow direction |
| `n_frames` | 80 | frames | demo series length |
| `noise.photons_per_spot` | 200000 | photons | provisional |
| `noise.read_noise_e` | 5.0 | e- | provisional |
| `noise.dark_current_e_per_s` | 10.0 | e-/s | provisional |
| `noise.crosstalk_fraction` | 0.02 | fraction | provisional |
| `phase_screen.grid_size` | 256 | samples | FFT grid |
| `phase_screen.method` | `fft` | - | only method implemented |
| `phase_screen.screen_scale_factor` | 5.0 | - | screen size / pupil diameter; large enough that the 80-frame frozen-flow window stays inside the finite screen |
| `phase_screen.subharmonics` | `true` | - | low-frequency correction |
| `seeds.tuning_seeds` | `[101, 102, 103]` | - | tuning only |
| `seeds.test_seeds` | `[201, 202, 203]` | - | scoring only, disjoint |
| `seeds.demo_seed` | 202 | - | demo |

The `r0` and wind-speed placeholders are chosen so that the implied
`tau0 ~ 0.314 r0 / v` is of the same order as the stated ~10 ms atmospheric
change time. This is a design intent for the synthetic scenario, not a
measurement.

## ML (`configs/ml.yaml`)

All values are placeholders: input mode, epochs, batch size, learning rate,
hidden width, mode count, sample counts, seeds, predictor type, horizon, and
device. The models are intentionally small enough for CPU runs in minutes.

## Test fixtures

Known-answer tests need small explicit arrays (for example a Gaussian spot at a
chosen sub-pixel position, or a pure-tilt phase ramp). Those numbers live in
`tests/` and are labelled as synthetic test fixtures. They are not sensor, DM
or optical claims and are not used by production code.

## Numerical conventions that are definitions, not measurements

* Phase and wavefront are in radians at the sensing wavelength.
* Slopes are in radians of wavefront slope.
* Zernike coefficients use Noll indexing, unit RMS over the unit disk, and
  exclude piston.
* The Kolmogorov phase structure function is
  `D_phi(r) = 6.88 (r / r0)^(5/3)`.
* The temporal relations are the ones fixed by the requirements:
  `tau0 = 0.134 / fG`, `fG = 0.427 v / r0`, so `tau0 ~ 0.314 r0 / v`.
