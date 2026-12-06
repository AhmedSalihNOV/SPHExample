module SPHViscosityModels

using StaticArrays, LinearAlgebra

export SPHViscosity, ZeroViscosity, ArtificialViscosity, Laminar, LaminarSPS, compute_viscosity

"""
    abstract type SPHViscosity end

Abstract supertype for all SPH viscosity models. Concrete models implement
`compute_viscosity` for their formulation.
"""
abstract type SPHViscosity end

"Represents a simulation with no viscous forces."
struct ZeroViscosity <: SPHViscosity end

"""
    ArtificialViscosity(α = 0.01)
    ArtificialViscosity(; α = 0.01)
    ArtificialViscosity(; alpha = 0.01)

Monaghan style artificial viscosity for shock capturing and preventing
particle interpenetration, parameterized by the dimensionless coefficient `α`.
"""
struct ArtificialViscosity <: SPHViscosity
    α::Float64
    function ArtificialViscosity(α::Real)
        isfinite(α) && α >= 0 || throw(ArgumentError("α must be finite and nonnegative"))
        return new(Float64(α))
    end
end

function ArtificialViscosity(; α = nothing, alpha = nothing)
    α !== nothing && alpha !== nothing && throw(ArgumentError("Specify only one of `α` or `alpha`"))
    val = α !== nothing ? α : alpha !== nothing ? alpha : 0.01
    return ArtificialViscosity(val)
end

"""
    Laminar(ν₀ = 1e-6)
    Laminar(; ν₀ = 1e-6)
    Laminar(; ν = 1e-6)
    Laminar(; nu = 1e-6)

Standard laminar viscosity governed by the kinematic viscosity `ν₀`.
"""
struct Laminar <: SPHViscosity
    ν₀::Float64
    function Laminar(ν₀::Real)
        isfinite(ν₀) && ν₀ >= 0 || throw(ArgumentError("ν₀ must be finite and nonnegative"))
        return new(Float64(ν₀))
    end
end

function Laminar(; ν₀ = nothing, ν = nothing, nu = nothing)
    count(!isnothing, (ν₀, ν, nu)) <= 1 || throw(ArgumentError("Specify only one of `ν₀`, `ν`, or `nu`"))
    val = ν₀ !== nothing ? ν₀ : ν !== nothing ? ν : nu !== nothing ? nu : 1e-6
    return Laminar(val)
end

"""
    LaminarSPS(ν₀ = 1e-6; SmagorinskyConstant = 0.12, BlinConstant = 0.0066)
    LaminarSPS(; ν₀ = 1e-6, SmagorinskyConstant = 0.12, BlinConstant = 0.0066)
    LaminarSPS(; ν = 1e-6, SmagorinskyConstant = 0.12, BlinConstant = 0.0066)
    LaminarSPS(; nu = 1e-6, SmagorinskyConstant = 0.12, BlinConstant = 0.0066)

Hybrid model combining `Laminar` viscosity (`ν₀`) with a Smagorinsky type
sub-particle scale turbulence closure.
"""
struct LaminarSPS <: SPHViscosity
    ν₀::Float64
    SmagorinskyConstant::Float64
    BlinConstant::Float64
    function LaminarSPS(ν₀::Real, SmagorinskyConstant::Real, BlinConstant::Real)
        isfinite(ν₀) && ν₀ >= 0 || throw(ArgumentError("ν₀ must be finite and nonnegative"))
        isfinite(SmagorinskyConstant) && SmagorinskyConstant >= 0 || throw(ArgumentError("SmagorinskyConstant must be finite and nonnegative"))
        isfinite(BlinConstant) && BlinConstant >= 0 || throw(ArgumentError("BlinConstant must be finite and nonnegative"))
        return new(Float64(ν₀), Float64(SmagorinskyConstant), Float64(BlinConstant))
    end
end

LaminarSPS(ν₀::Real; SmagorinskyConstant::Real = 0.12, BlinConstant::Real = 0.0066) =
    LaminarSPS(ν₀, SmagorinskyConstant, BlinConstant)

function LaminarSPS(; ν₀ = nothing, ν = nothing, nu = nothing,
                    SmagorinskyConstant::Real = 0.12, BlinConstant::Real = 0.0066)
    count(!isnothing, (ν₀, ν, nu)) <= 1 || throw(ArgumentError("Specify only one of `ν₀`, `ν`, or `nu`"))
    val = ν₀ !== nothing ? ν₀ : ν !== nothing ? ν : nu !== nothing ? nu : 1e-6
    return LaminarSPS(val, SmagorinskyConstant, BlinConstant)
end


"""
    compute_viscosity(model, SimKernel, SimConstants, SimParticles,
                      xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j)

Compute the viscous acceleration between particles `i` and `j` for the
selected viscosity `model`. Returns `(Πᵢ, Πⱼ)`.
"""

@inline compute_viscosity(model::SPHViscosity, SimKernel, SimConstants, SimParticles,
                          xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j, invdᵢⱼ²η²) =
    compute_viscosity(model, SimKernel, SimConstants, SimParticles,
                      xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j)

# No viscosity: return zero contributions.
@inline function compute_viscosity(::ZeroViscosity, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j,
                                   invdᵢⱼ²η² = one(eltype(xᵢⱼ)) / (d² + SimKernel.η²))
    return zero(xᵢⱼ), zero(xᵢⱼ)
end

# Artificial viscosity formulation.
@inline function compute_viscosity(model::ArtificialViscosity, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j,
                                   invdᵢⱼ²η² = one(eltype(SimParticles.Density)) / (d² + SimKernel.η²))
    (; m₀, c₀) = SimConstants
    (; h) = SimKernel
    T = typeof(m₀)
    α = T(model.α)

    ρᵢ = SimParticles.Density[i]
    ρⱼ = SimParticles.Density[j]

    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    if v_dot_x < 0
        ρ̄ = T(0.5) * (ρᵢ + ρⱼ)
        μᵢⱼ = h * v_dot_x * invdᵢⱼ²η²

        Π = -m₀ * (-α * c₀ * μᵢⱼ) / ρ̄ * ∇ᵢWᵢⱼ
        return Π, -Π
    end

    return zero(xᵢⱼ), zero(xᵢⱼ)
end

# Laminar viscosity formulation.
@inline function compute_viscosity(model::Laminar, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j,
                                   invdᵢⱼ²η² = one(eltype(SimParticles.Density)) / (d² + SimKernel.η²))
    (; m₀) = SimConstants
    T = typeof(m₀)
    ν₀ = T(model.ν₀)

    ρᵢ = SimParticles.Density[i]
    ρⱼ = SimParticles.Density[j]

    term = (4 * m₀ * ν₀ * dot(xᵢⱼ, ∇ᵢWᵢⱼ)) * invdᵢⱼ²η² / (ρᵢ + ρⱼ)
    return term * vᵢⱼ, -term * vᵢⱼ
end

# LaminarSPS: with sub-grid scale stresses.
@inline function compute_viscosity(model::LaminarSPS, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j,
                                   invdᵢⱼ²η² = one(eltype(SimParticles.Density)) / (d² + SimKernel.η²))
    (; m₀, dx) = SimConstants
    T = typeof(m₀)
    SmagorinskyConstant = T(model.SmagorinskyConstant)
    BlinConstant = T(model.BlinConstant)

    t1, t2 = compute_viscosity(Laminar(model.ν₀), SimKernel, SimConstants, SimParticles, xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², i, j, invdᵢⱼ²η²)
    

    ρᵢ  = SimParticles.Density[i]
    ρⱼ  = SimParticles.Density[j]

    vᵢ  = SimParticles.Velocity[i]
    vⱼ  = SimParticles.Velocity[j]


    Iᴹ       = diagm(one.(xᵢⱼ))
    #julia> a .- a'
    # 3×3 SMatrix{3, 3, Float64, 9} with indices SOneTo(3)×SOneTo(3):
    # 0.0  0.0  0.0
    # 0.0  0.0  0.0
    # 0.0  0.0  0.0
    # Strain *rate* tensor is the gradient of velocity
    Sᵢ = ∇vᵢ =  (m₀/ρⱼ) * (vⱼ - vᵢ) * ∇ᵢWᵢⱼ'
    norm_Sᵢ  = sqrt(2 * sum(Sᵢ .^ 2))
    νtᵢ      = (SmagorinskyConstant * dx)^2 * norm_Sᵢ
    trace_Sᵢ = sum(diag(Sᵢ))
    τᶿᵢ      = 2*νtᵢ*ρᵢ * (Sᵢ - (1/3) * trace_Sᵢ * Iᴹ) - (2/3) * ρᵢ * BlinConstant * dx^2 * norm_Sᵢ^2 * Iᴹ
    Sⱼ = ∇vⱼ =  (m₀/ρᵢ) * (vᵢ - vⱼ) * -∇ᵢWᵢⱼ'
    norm_Sⱼ  = sqrt(2 * sum(Sⱼ .^ 2))
    νtⱼ      = (SmagorinskyConstant * dx)^2 * norm_Sⱼ
    trace_Sⱼ = sum(diag(Sⱼ))
    τᶿⱼ      = 2*νtⱼ*ρⱼ * (Sⱼ - (1/3) * trace_Sⱼ * Iᴹ) - (2/3) * ρⱼ * BlinConstant * dx^2 * norm_Sⱼ^2 * Iᴹ

    # MATHEMATICALLY THIS IS DOT PRODUCT TO GO FROM TENSOR TO VECTOR, BUT USE * IN JULIA TO REPRESENT IT
    dτdtᵢ = (m₀/(ρⱼ * ρᵢ)) * (τᶿᵢ + τᶿⱼ) *  ∇ᵢWᵢⱼ 
    dτdtⱼ = -dτdtᵢ

    return t1 + dτdtᵢ, t2 + dτdtⱼ
end

end  # module SPHViscosityModels
