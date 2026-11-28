# Requirements specification

## 1. Purpose

Develop and validate algorithms for wavefront reconstruction and turbulence
characterization from Shack-Hartmann wavefront-sensor (SH-WFS) time series, in
the context of a satellite optical ground station. This is an engineering and
methods-validation project. It does **not** claim algorithmic novelty. Every
algorithm is a provisional candidate: synthetic ground truth first, laboratory
frames last.

## 2. Inputs

* A time series of SH-WFS spot images (`.bmp`), a few milliseconds apart.
* The working assumption is that the atmospheric change time is about 10 ms, so
  per-frame processing must be shorter than the frame interval.
* Sensor, DM, pipeline, synthetic and ML parameters come from YAML. Every
  placeholder is labelled `# ASSUMED PLACEHOLDER`.

## 3. Per-frame outputs

1. Spot centroids and slopes.
2. A wavefront map `W(x, y)` on a Fried grid.
3. Zernike coefficients (Noll indexing).
4. A coupling-aware DM actuator map.
5. Per-stage timing entries.

## 4. Series-level outputs

* `r0` with an uncertainty.
* `tau0` with an uncertainty and an explicit validity flag when fewer than two
  lags fall below `tau0`.
* A predicted future wavefront at a configurable horizon.
* Timing tables and benchmark summaries.

## 5. Functional requirements

* **Setup/per-frame split.** `Gamma`, `R`, `Z+`, `H` and `C` are built once at
  setup. The per-frame path uses precomputed matrix multiplies and preallocated
  buffers; no per-frame allocation where practical.
* **Plain arrays.** Modules take and return NumPy arrays with documented
  layouts and shapes. Sizes come from one `PipelineConfig`. Inputs are
  validated at start-up so the per-frame path contains no checks.
* **Leakage control.** Tuning uses only `synthetic.seeds.tuning_seeds`; scoring
  uses only disjoint `test_seeds`. Lab frames are never used for tuning. The
  experiment runner must fail loudly on overlap or misuse.
* **Reproducibility.** All randomness is seeded. Every result table records
  seeds, the configuration hash, library versions and a hardware description.
* **Safety.** No code path may send commands to a physical mirror. Command
  code writes files only, enforces stroke limits, and requires
  `calibration_validated` (default `false`).
* **Fail-soft.** Unreadable frames are skipped and logged. Dark or
  out-of-window subapertures are flagged, replaced by a neighbour estimate, and
  counted per frame.
* **Timing.** The only hard numeric acceptance criterion is
  `per_frame_time < frame_interval_s`. The result is reported as pass/fail.
  All other thresholds are set from baseline runs and recorded afterwards.
* **No hidden numbers.** Sensor, DM and optical numbers live only in YAML.

## 6. Non-goals for the first pass

* Hardware control, real-time operation, and on-sky validation.
* A C implementation. A plan for a later C port is in `docs/c_port_plan.md`.
* Novelty claims or performance claims against other instruments.
* Cross-coupling-corrected `r0` fitting, crosstalk-aware modal fitting, and FFT
  reconstruction are stubs in the first pass.

## 7. Definition of done (first pass)

* `make install && make test` passes.
* `make demo` generates a synthetic series, runs the full pipeline, and writes
  wavefront maps, Zernike coefficients, actuator maps, `r0`/`tau0` with
  uncertainties, a prediction-versus-horizon plot and a per-stage timing table
  into `outputs/`.
* Unimplemented methods raise `NotImplementedError` with a TODO naming the
  objective they serve.
* `docs/assumptions.md` lists every placeholder.
