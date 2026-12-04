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
- `dx`: particle spacing in metres (`0.025` in 3D, `0.0125` in 2D).
- `boundary_mode`: `UpdatedMDBC` (default), `NoMDBC`, `SimpleMDBC`, or `UpdatedMDBCNoPenetration`.
- `VisualizeInParaview`: set to `false` for headless/unattended runs.
