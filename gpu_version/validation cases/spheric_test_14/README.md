# SPHERIC Test 14 — Free heave of rounded floats

[SPHERIC Test 14 specification](https://www.spheric-sph.org/tests/test-14) tracks
the free vertical heave of axisymmetric rounded floats released from rest.

| Release | Mass (kg) | Draft (m) | CoG above base (m) | Initial heave (mm) |
| --- | ---: | ---: | ---: | ---: |
| `float1_down` | 9.75 | 0.187 | 0.090 | -74 |
| `float1_up` | 9.75 | 0.187 | 0.090 | +76 |
| `float2_down` | 23.42 | 0.230 | 0.100 | -88 |

## Run

From the repository root with an NVIDIA GPU:

```powershell
# Full 3D free heave
julia --project=gpu_version "gpu_version/validation cases/spheric_test_14/FreeHeave3D.jl"

# 2D planar vertical section
julia --project=gpu_version "gpu_version/validation cases/spheric_test_14/FreeHeave2D.jl"
```

## Key settings in `FreeHeave3D.jl` and `FreeHeave2D.jl`

- `release_name`: `"float1_down"` (default), `"float1_up"`, or `"float2_down"`.
- `dx`: particle spacing in metres (`0.020` in 3D with a widened `half_width = 1.5 m`, `sponge_width = 0.6 m` tank, body-local float sampling, and exact Archimedes equilibrium draft; `0.0125` in 2D).
- `boundary_mode`: `UpdatedMDBC` (default), `NoMDBC`, `SimpleMDBC`, or `UpdatedMDBCNoPenetration`.
- `open_paraview`: opens the combined cutaway particle + synchronized heave comparison state (`FreeHeave_Comparison.py` via `paraview_heave.py`) when the official SPHERIC Test 14 reference files (`Fl1-0p074.txt`, `Fl1+0p76.txt`, `Fl2-0p088.txt`) are present in `reference/`, or the particle state file otherwise. Set to `false` for headless runs (which still render `FreeHeave_Comparison.png` via `pvpython` when available).
