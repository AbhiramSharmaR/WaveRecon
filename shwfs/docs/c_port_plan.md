# C port plan (not implemented)

No C code is written in the first pass. This document lists the stages that are
candidates for a later C port and the criteria that would justify it.

## Candidates

| Stage | Why it is a candidate | Current fallback |
|---|---|---|
| Windowed centroiding (CoG / weighted / IWCoG) | per-pixel loops over every subaperture, every frame | NumPy vectorisation; optional Numba hook |
| Slope extraction and neighbour replacement | small-array indexing and masks | NumPy |
| `Gamma` / `R` matrix multiplies | dominant dense linear algebra per frame | BLAS-backed NumPy |
| Zernike derivative evaluation | polynomial evaluation per pupil point | NumPy, precomputed at setup |
| DM influence / command multiply | dense matrix-vector product per frame | BLAS-backed NumPy |
| Temporal structure function | O(n_lags * n_frames * n_modes) | NumPy |

## Criteria before porting

1. The NumPy baseline is profiled and the stage is a measured bottleneck.
2. The per-frame budget is violated after algorithmic and NumPy improvements.
3. The stage has a stable array contract and a reference test suite.
4. A C implementation can be validated bit-for-bit (or within a documented
   tolerance) against the NumPy path on the same synthetic seeds.

## Non-goals

* No C in the first pass.
* No hardware driver, no real-time scheduler, no GPU requirement.
* No premature optimisation before the synthetic and laboratory baselines are
  characterised.

## Optional Numba hook

`centroiding/cog.py` exposes a clearly marked optional Numba path. If Numba is
not installed, the pure-NumPy fallback is used. The hook is not a dependency
and must not change results beyond floating-point tolerance.
