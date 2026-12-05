# SPHERIC Test 03 — 2D lid-driven cavity without gravity

[SPHERIC Test 03 specification](https://www.spheric-sph.org/tests/test-03)
models a 2D square cavity (`L = 1 m`) filled with viscous fluid driven by a top lid
moving horizontally at `U_lid = 1 m/s` without gravity, compared against the
benchmark steady-state centerline velocity tables of Ghia, Ghia & Shin (*J. Comput. Phys.*
48, 387–411, 1982) stored in [reference/](reference/sha256.toml).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_03/LidDrivenCavity.jl"
```

## Key settings in `LidDrivenCavity.jl`

- `Re`: `100`, `400`, `1000` (default), or `10000`.
- `N`: fluid particles per side (`50`, `70`, or `100` per SPHERIC Test 03; default `100`).
- `boundary_mode`: `SimpleMDBC` (default), `UpdatedMDBC`, or `NoMDBC`.
- `open_paraview`: opens the animated 2D cavity above `u(0.5, y)`, `v(x, 0.5)` Ghia (1982) centerline comparisons and the kinetic-energy convergence plot (`CavityComparison_ReXXX.py` via [paraview_cavity.py](paraview_cavity.py)). Set to `false` for headless runs.
