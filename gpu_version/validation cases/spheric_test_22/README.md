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
- `SimDensityDiffusion = AntuonoDensityDiffusion()`: Antuono et al. (2010, 2012) MLS-renormalized $\delta$-SPH density diffusion ($\mathcal{O}(h^2 \nabla^4 \rho)$ hyper-diffusion that damps acoustic noise without diffusing the smooth Taylor-Green pressure profile).
- `ConsistentShifting(0.5; strength = 8.0, repulsion = 0.2, free_surface = false)` + `GPUTensileInstabilityControl = true` + `relax_iterations = 15`: Sun et al. (2019) consistent ALE shifting paired with periodic Colagrossi et al. (2012) initial particle packing keeps particle spacing isotropic across the hyperbolic stagnation points.
- `OutputTimes = 0.005`: resolves the $T_{\text{ac}} = 0.50$ and $T_{\text{ac}} = 1/\sqrt{2}$ standing acoustic modes without temporal aliasing.
- `open_paraview`: opens the animated 2D periodic vortex above kinetic-energy and center-pressure analytical comparison charts (`TaylorGreenComparison.py` via [paraview_taylor_green.py](paraview_taylor_green.py)). Set `TGV_OPEN_PARAVIEW=false` (or `open_paraview = false`) for headless runs.

## References

- Antuono, M., & Marrone, S. (2024). *Weakly Compressible Approximation of the Taylor–Green Vortex Solution*. Studies in Applied Mathematics, 153(4), e12792. https://doi.org/10.1111/sapm.12792
- Antuono, M., Colagrossi, A., Marrone, S., & Molteni, D. (2010). *Free-surface flows solved by means of SPH schemes with numerical diffusive terms*. Computer Physics Communications, 181(3), 532–549. https://doi.org/10.1016/j.cpc.2009.11.002
- Antuono, M., Colagrossi, A., & Marrone, S. (2012). *Numerical diffusive terms in weakly-compressible SPH schemes*. Computer Physics Communications, 183(12), 2570–2580. https://doi.org/10.1016/j.cpc.2012.07.006
- Sun, P. N., Colagrossi, A., Marrone, S., Antuono, M., & Zhang, A.-M. (2019). *A consistent approach to particle shifting in the $\delta$-Plus-SPH model*. Computer Methods in Applied Mechanics and Engineering, 348, 912–934. https://doi.org/10.1016/j.cma.2019.01.045

