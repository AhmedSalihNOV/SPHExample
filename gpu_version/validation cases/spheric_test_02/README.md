# SPHERIC Test 02 — 3D dam break impacting a box obstacle

[SPHERIC Test 02 specification](https://www.spheric-sph.org/tests/test-02)
(Issa & Violeau; MARIN experiment by Kleefsman et al., *J. Comput. Phys.* 206, 2005)
models a 3D green-water dam break (`1.228 × 1.00 × 0.55 m` reservoir) collapsing down
a `3.22 × 1.00 × 1.00 m` open-roof tank onto a `0.161 × 0.403 × 0.161 m` box obstacle
centered `0.744 m` from the far wall.

200 Hz resampled MARIN experimental time histories for water-height probes `H1–H4` and
box pressure sensors `P1–P8` are stored in [reference/](reference/README.md).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_02/DamBreak3DObstacle.jl"
```

## Key settings in `DamBreak3DObstacle.jl`

- `dx`: particle spacing in metres (`0.02` default; `0.01833` matches the official SPHERIC Table 1 discretization `0.55 / 30`; `0.01` for fine resolution).
- `boundary_mode`: `UpdatedMDBC` (default, with exact 3D ghost reflection across the tank walls and the five exposed obstacle faces), `SimpleMDBC`, or `NoMDBC`.
- `open_paraview`: opens the animated 3D dam-break scene above synchronized `H4`, `H2`, `P1`, and `P3` comparison charts (`DamBreak3DComparison.py` via [paraview_dambreak3d.py](paraview_dambreak3d.py)). Set to `false` for headless runs (which still render `DamBreak3DComparison.png` via `pvpython` when available).
