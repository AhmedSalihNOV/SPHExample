module GPUPPE

using CUDA
using StaticArrays
using LinearAlgebra: dot
using ..SPHKernels: SPHKernelInstance, ∇Wᵢⱼ
using ..SimulationGeometry: Fluid
using ..GPUCellGrid: CellGrid, cell_coords, linear_cell, row_range, load_grid

export PPEWorkspace, solve_ppe!, launch_ppe_rhs!, launch_ppe_apply!, launch_ppe_project!

"""
    PPEWorkspace{T}(n)

Reusable GPU scratch buffers for matrix-free Jacobi-Preconditioned Conjugate
Gradient (PCG) solution of the Incompressible SPH (ISPH) Pressure Poisson
Equation (Cummins & Rudman 1999; Lind et al. 2012):

    -∑_{j ∈ Fluid} 2 (m₀ / ρ₀) [(xᵢⱼ ⋅ ∇ᵢWᵢⱼ) / (‖xᵢⱼ‖² + η²)] (pᵢ - pⱼ)
        = -(ρ₀ / Δt) ∑_j (m₀ / ρ₀) (vⱼ* - vᵢ*) ⋅ ∇ᵢWᵢⱼ

The operator `-L` is symmetric positive semi-definite on fluid particles with
homogeneous Neumann wall conditions (∂p/∂n = 0).
"""
struct PPEWorkspace{T<:AbstractFloat}
    b::CuVector{T}      # RHS
    diag::CuVector{T}   # Jacobi diagonal D_i > 0
    r::CuVector{T}      # Residual
    z::CuVector{T}      # Preconditioned residual D^{-1} r
    d::CuVector{T}      # Search direction
    Ad::CuVector{T}     # Matrix-free operator output (-L) d
end

function PPEWorkspace{T}(n::Integer) where {T<:AbstractFloat}
    return PPEWorkspace{T}(
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
    )
end

@inline function _thread_id()
    return (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
end

# Build PPE RHS b_i and Jacobi diagonal D_i from intermediate velocities v*.
function ppe_rhs_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, T}},
    Velocity::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    inv_dt::T,
    fluid_code::Int32,
) where {D, T}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds if Int32(ParticleType[i]) != fluid_code
        b[i] = zero(T)
        diag[i] = one(T)
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds begin
        xi = Position[i]
        vi = Velocity[i]
    end
    inv_s = D == 2 ? (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R)) :
                     (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R), SimKernel.H⁻¹ * T(R))
    c = linear_cell(grid, cell_coords(xi, inv_s))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    div_v = zero(T)
    d_ii = zero(T)
    @inbounds for dz in dz_lo:dz_hi
        zoff = dz * ny
        for dy in Int32(-R):Int32(R)
            jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
            for j in jlo:jhi
                j == i && continue
                xij = xi - Position[j]
                d2 = sum(abs2, xij)
                (zero(T) < d2 < SimKernel.H²) || continue
                q = sqrt(d2) * SimKernel.h⁻¹
                gW = ∇Wᵢⱼ(SimKernel, q, xij)
                div_v += vol0 * dot(Velocity[j] - vi, gW)
                if Int32(ParticleType[j]) == fluid_code
                    d_ii += -T(2) * vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
                end
            end
        end
    end
    @inbounds begin
        b[i] = -(rho0 * inv_dt) * div_v
        diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
    end
    return nothing
end

# Matrix-free application of SPD operator (-L + gauge * I) to vector x.
function ppe_apply_kernel!(
    y::CuDeviceVector{T},
    x::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    gauge::T,
    fluid_code::Int32,
) where {D, T}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds if Int32(ParticleType[i]) != fluid_code
        y[i] = zero(T)
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds begin
        xi = Position[i]
        pi = x[i]
    end
    inv_s = D == 2 ? (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R)) :
                     (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R), SimKernel.H⁻¹ * T(R))
    c = linear_cell(grid, cell_coords(xi, inv_s))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    acc = gauge * pi
    @inbounds for dz in dz_lo:dz_hi
        zoff = dz * ny
        for dy in Int32(-R):Int32(R)
            jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
            for j in jlo:jhi
                j == i && continue
                Int32(ParticleType[j]) == fluid_code || continue
                xij = xi - Position[j]
                d2 = sum(abs2, xij)
                (zero(T) < d2 < SimKernel.H²) || continue
                q = sqrt(d2) * SimKernel.h⁻¹
                gW = ∇Wᵢⱼ(SimKernel, q, xij)
                w = -T(2) * vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
                acc += w * (pi - x[j])
            end
        end
    end
    @inbounds y[i] = acc
    return nothing
end

# Compute pressure-gradient acceleration a_p = -(1/ρ₀) ∑ (m₀/ρ₀) (p_i + p_j) ∇W_ij
# with Neumann wall pressure p_j = p_i for boundary neighbors.
function ppe_project_kernel!(
    Acc::CuDeviceVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    fluid_code::Int32,
) where {D, T}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds if Int32(ParticleType[i]) != fluid_code
        Acc[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds begin
        xi = Position[i]
        pi = Pressure[i]
    end
    inv_s = D == 2 ? (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R)) :
                     (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R), SimKernel.H⁻¹ * T(R))
    c = linear_cell(grid, cell_coords(xi, inv_s))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    coeff = -m0 / (rho0 * rho0)
    ap = zero(SVector{D, T})
    @inbounds for dz in dz_lo:dz_hi
        zoff = dz * ny
        for dy in Int32(-R):Int32(R)
            jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
            for j in jlo:jhi
                j == i && continue
                xij = xi - Position[j]
                d2 = sum(abs2, xij)
                (zero(T) < d2 < SimKernel.H²) || continue
                q = sqrt(d2) * SimKernel.h⁻¹
                gW = ∇Wᵢⱼ(SimKernel, q, xij)
                pj = Int32(ParticleType[j]) == fluid_code ? Pressure[j] : pi
                ap += coeff * (pi + pj) * gW
            end
        end
    end
    @inbounds Acc[i] = ap
    return nothing
end

function launch_ppe_rhs!(ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
                         SimKernel, m0::T, rho0::T, dt::T; threads::Int = 128) where {T}
    n = length(Position)
    @cuda threads=threads blocks=cld(n, threads) ppe_rhs_kernel!(
        ws.b, ws.diag, Position, Velocity, ParticleType, CellStart, grid,
        SimKernel, m0, rho0, inv(dt), Int32(Fluid),
    )
    return nothing
end

function launch_ppe_apply!(y, x, Position, ParticleType, CellStart, grid,
                           SimKernel, m0::T, rho0::T; gauge::T = T(1e-6), threads::Int = 128) where {T}
    n = length(Position)
    @cuda threads=threads blocks=cld(n, threads) ppe_apply_kernel!(
        y, x, Position, ParticleType, CellStart, grid,
        SimKernel, m0, rho0, gauge, Int32(Fluid),
    )
    return nothing
end

function launch_ppe_project!(Acc, Pressure, Position, ParticleType, CellStart, grid,
                             SimKernel, m0::T, rho0::T; threads::Int = 128) where {T}
    n = length(Position)
    @cuda threads=threads blocks=cld(n, threads) ppe_project_kernel!(
        Acc, Pressure, Position, ParticleType, CellStart, grid,
        SimKernel, m0, rho0, Int32(Fluid),
    )
    return nothing
end

"""
    solve_ppe!(Pressure, ws, Position, Velocity, ParticleType, CellStart, grid,
               SimKernel, SimConstants, dt;
               rtol = 1e-4, maxiter = 100, gauge = 1e-6, threads = 128)

Solve the ISPH Pressure Poisson Equation on the GPU using matrix-free
Jacobi-Preconditioned Conjugate Gradient (PCG), warm-started from `Pressure`.
Returns `(iterations, rel_residual)`.
"""
function solve_ppe!(
    Pressure::CuVector{T},
    ws::PPEWorkspace{T},
    Position,
    Velocity,
    ParticleType,
    CellStart,
    grid,
    SimKernel,
    SimConstants,
    dt::Real;
    rtol::Real = 1e-4,
    maxiter::Int = 100,
    gauge::Real = 1e-6,
    threads::Int = 128,
) where {T<:AbstractFloat}
    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    dt_T = T(dt)
    g_T = T(gauge)

    launch_ppe_rhs!(ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel, m0, rho0, dt_T; threads)
    # Enforce closed-domain Neumann compatibility: zero mean over fluid particles
    fluid_code = Int32(Fluid)
    n_fluid = Int(sum(ParticleType .== fluid_code))
    if n_fluid > 0
        b_mean = T(Float64(sum(ws.b)) / n_fluid)
        @. ws.b = ifelse(ParticleType == fluid_code, ws.b - b_mean, zero(T))
    end
    b_norm = sqrt(Float64(dot(ws.b, ws.b)))
    b_norm == 0.0 && return (0, 0.0)

    # r = b - A * p (warm-started from previous step's Pressure)
    launch_ppe_apply!(ws.Ad, Pressure, Position, ParticleType, CellStart, grid, SimKernel, m0, rho0; gauge = g_T, threads)
    @. ws.r = ws.b - ws.Ad
    r_norm = sqrt(Float64(dot(ws.r, ws.r)))
    if r_norm / b_norm <= rtol
        if n_fluid > 0
            p_mean = T(Float64(sum(Pressure)) / n_fluid)
            @. Pressure = ifelse(ParticleType == fluid_code, Pressure - p_mean, zero(T))
        end
        return (0, r_norm / b_norm)
    end

    @. ws.z = ws.r / (ws.diag + g_T)
    copyto!(ws.d, ws.z)
    rz_old = Float64(dot(ws.r, ws.z))

    iter = 0
    for k in 1:maxiter
        iter = k
        launch_ppe_apply!(ws.Ad, ws.d, Position, ParticleType, CellStart, grid, SimKernel, m0, rho0; gauge = g_T, threads)
        dAd = Float64(dot(ws.d, ws.Ad))
        dAd <= 0.0 && break
        α = T(rz_old / dAd)
        @. Pressure += α * ws.d
        @. ws.r -= α * ws.Ad
        r_norm = sqrt(Float64(dot(ws.r, ws.r)))
        if r_norm / b_norm <= rtol
            break
        end
        @. ws.z = ws.r / (ws.diag + g_T)
        rz_new = Float64(dot(ws.r, ws.z))
        β = T(rz_new / rz_old)
        @. ws.d = ws.z + β * ws.d
        rz_old = rz_new
    end

    if n_fluid > 0
        p_mean = T(Float64(sum(Pressure)) / n_fluid)
        @. Pressure = ifelse(ParticleType == fluid_code, Pressure - p_mean, zero(T))
    end

    return (iter, r_norm / b_norm)
end

end
