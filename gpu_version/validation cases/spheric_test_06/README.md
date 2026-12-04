# SPHERIC Test 06 — 2D moving square in a closed tank

[SPHERIC Test 06 specification](https://www.spheric-sph.org/tests/test-06)
accelerates a `1 m × 1 m` square horizontally inside a `10 m × 5 m` closed tank
filled with viscous fluid at Reynolds numbers `50`, `100`, or `150`.

Official benchmark motion and finite-difference drag reference tables are stored
in [reference/](reference/README.md).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/MovingSquare.jl"
```

## Key settings in `MovingSquare.jl`

- `reynolds`: `50`, `100` (default), or `150`.
- `dx`: particle spacing in metres (default `0.0125`; must divide `10`, `5`, and `1`).
- `boundary_mode`: `NoMDBC` (default), `SimpleMDBC`, or `UpdatedMDBC`.
- `VisualizeInParaview`: set to `false` for headless/unattended runs.
