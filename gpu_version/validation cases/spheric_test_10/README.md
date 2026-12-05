# SPHERIC Test 10 — 2D sloshing wave impact

[SPHERIC Test 10 specification](https://www.spheric-sph.org/tests/test-10)
(Souto-Iglesias & Botia-Vera, CEHINAV-UPM; Delorme et al., *Ocean Engineering* 36, 2009)
models a closed 2D rectangular tank (`900 mm × 508 mm`) undergoing measured periodic
roll motion about its bottom midpoint `(0, 0)`, recording wall impact pressures at
**Sensor 1** (lateral wall, `y = 93 mm`) for 18% fill (`H = 93 mm`) and **Sensor 3**
(roof, `25 mm` from the left wall) for 70% fill (`H = 355.6 mm`).

200 Hz resampled CEHINAV-UPM roll-angle and experimental pressure histories for all
four fluid/fill combinations are stored in [reference/](reference/sha256.toml).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_10/SloshingImpact.jl"
```

## Key settings in `SloshingImpact.jl`

- `case_name`: `"lateral_water"` (default), `"lateral_oil"`, `"roof_water"`, or `"roof_oil"`.
- `dx`: particle spacing in metres (`0.002` default).
- `open_paraview`: opens the animated rolling sloshing tank above the synchronized experimental vs GPU sensor pressure chart (`SloshingComparison_<case>.py` via [paraview_sloshing.py](paraview_sloshing.py)). Set to `false` for headless runs.
