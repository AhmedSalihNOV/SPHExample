# SPHERIC Test 04 — Oscillatory flow over a rippled bed

[SPHERIC Test 04 specification](https://www.spheric-sph.org/tests/test-04) models
oscillatory flow over three circular-arc ripples (`wavelength = 0.22 m`,
`radius = 0.19 m`) inside a `1.6 m × 0.5 m` x-periodic channel driven by a
spatially uniform sinusoidal body acceleration (`period = 8.46 s`).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_04/RippledBed.jl"
```

## Key settings in `RippledBed.jl`

- `oscillation`: `1`, `2`, or `3` for inviscid velocity amplitudes `0.131`, `0.196`, or `0.294 m/s`.
- `dx`: particle spacing in metres (default `0.0025`; must divide `1.6` and `0.5`).
- `boundary_mode`: `SimpleMDBC` (default) or `NoMDBC`.
- `open_paraview`: opens the combined particle + vortex circulation ParaView state (`circulation_paraview.pvsm` via `compare_circulation.py` and `paraview_circulation.py` when `python` and `pvpython` are on `PATH`, or `RippledBed_SingleVTKHDFStateFile.py` otherwise). Set to `false` for headless runs.
