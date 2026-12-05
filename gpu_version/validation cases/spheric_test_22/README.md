# SPHERIC Test 22 — 2D Taylor-Green vortex for Weakly-Compressible SPH

[SPHERIC Test 22 specification](https://www.spheric-sph.org/tests/test-22)
(Antuono & Marrone, *Studies in Applied Mathematics*, 2024) provides an
$\mathcal{O}(\varepsilon)$ ($\varepsilon = \mathrm{Ma}^2$) weakly-compressible
analytical approximation of the 2D Taylor-Green vortex on the bi-periodic torus
$D = [0, 1]^2$, drastically reducing the spurious acoustic ringing produced by
classic incompressible initial conditions.

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
```

## Key settings in `TaylorGreenVortex.jl`

- `Re`: Reynolds number (`100.0` default; try `1000.0` or `Inf` for inviscid).
- `Ma`: Mach number `U₀ / c₀` (`0.1` default; try `0.2` or `0.3`).
- `N`: particles per side on `[0, 1]²` (`100` default, giving `dx = 0.01`).
- `weakly_compressible_ic`: `true` (Antuono & Marrone $\mathcal{O}(\varepsilon)$ IC) vs `false` (classic incompressible IC).
- `open_paraview`: opens the animated 2D periodic vortex above kinetic-energy and center-pressure analytical comparison charts (`TaylorGreenComparison.py` via [paraview_taylor_green.py](paraview_taylor_green.py)). Set to `false` for headless runs.
