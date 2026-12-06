module SimulationConstantsConfiguration

using ..SPHKernels
using Base: @kwdef

export SimulationConstants

"""
    struct SimulationConstants{T<:AbstractFloat}

SimulationConstants is a parameterized struct representing the constants and parameters used in a simulation. These constants are essential for configuring a Smoothed Particle Hydrodynamics (SPH) simulation. Viscosity parameters (`α`, `ν₀`, `SmagorinskyConstant`, `BlinConstant`) belong to the chosen `SPHViscosity` model (e.g. `ArtificialViscosity(α = 0.01)`, `Laminar(ν₀ = 1e-6)`, `LaminarSPS(ν₀ = 1e-6)`).

# Fields
- `ρ₀::T`: Reference density. Default is 1000.
- `dx::T`: Initial particle distance (grid spacing). Default is 0.02.
- `m₀::T`: Initial mass of particles. Default is computed as `ρ₀ * dx^2`.
- `g::T`: Gravitational constant (positive). Default is 9.81.
- `c₀::T`: Speed of sound (must be at least 10 times the highest velocity in the simulation). Default is computed based on `g`.
- `γ::T`: Adiabatic index. Default is 7.
- `γ⁻¹::T`: Reciprocal of `γ`.
- `δᵩ::T`: Coefficient for density diffusion. Default is 0.1.
- `CFL::T`: CFL (Courant-Friedrichs-Lewy) number (positive). Default is 0.2.
- `Cb::T`: Equation-of-state coefficient. Default is `c₀^2 * ρ₀ / γ`.
- `Cb⁻¹::T`: Reciprocal of `Cb`.

# Example
```julia
using SPHExample

# Create a SimulationConstants instance with custom parameters
constants = SimulationConstants(ρ₀=1017, dx=0.03)
viscosity = ArtificialViscosity(α=0.02)
```
"""
@kwdef struct SimulationConstants{T<:AbstractFloat}
    ρ₀::T  = 1000
    dx::T  = 0.02
    m₀::T  = ρ₀ * dx^2
    g::T   = 9.81
    c₀::T  = sqrt(g * 2) * 20
    γ::T   = 7
    γ⁻¹::T = 1 / γ
    δᵩ::T  = 0.1
    CFL::T = 0.2
    Cb::T  = (c₀^2 * ρ₀) / γ
    Cb⁻¹::T = inv(Cb)
end
end
