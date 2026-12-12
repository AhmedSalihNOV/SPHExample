module GPUPPE

using CUDA
using StaticArrays
using LinearAlgebra: dot
using ..SPHKernels: SPHKernelInstance, Wᵢⱼ, ∇Wᵢⱼ
using ..SPHViscosityModels: SPHViscosity, ZeroViscosity, ArtificialViscosity, Laminar, MonaghanGingold, LaminarSPS
using ..SimulationGeometry: ParticleType, Fluid, Fixed, Moving, Floating, Frozen
using ..OpenBoundaries: OpenChannel, ImpingingJet
using ..PeriodicBoundaries: AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox, wrap_periodic_position
using ..GPUCellGrid: CellGrid, cell_coords, linear_cell, row_range, load_grid, bin_scale, reach, x_reach

export PPEWorkspace, solve_ppe!, launch_ppe_rhs!, launch_ppe_apply!, launch_ppe_project!,
       launch_isph_viscous!, launch_adami_wall_pressure!, launch_isph_shift!,
       launch_isph_predictor_update!, launch_isph_corrector_update!, compute_isph_dt,
       launch_isph_open_inlet_pressure!, launch_isph_open_boundary_values!

"""
    PPEWorkspace{T}(n)

Reusable GPU scratch buffers for matrix-free Jacobi-Preconditioned Conjugate
Gradient (PCG) solution of the Incompressible SPH (ISPH) Pressure Poisson
Equation (Cummins & Rudman 1999; Lind et al. 2012; Asai et al. 2012).
"""
mutable struct PPEWorkspace{T<:AbstractFloat}
    b::CuVector{T}              # PPE RHS
    diag::CuVector{T}           # Jacobi diagonal D_i > 0
    r::CuVector{T}              # PCG residual
    z::CuVector{T}              # Preconditioned residual D^{-1} r
    d::CuVector{T}              # PCG search direction
    Ad::CuVector{T}             # Matrix-free operator output (-L) d
    free_surface::CuVector{UInt8} # 1 = Dirichlet p=0 free-surface fluid particle
    strain_rate::CuVector{T}    # |S| buffer for LaminarSPS (empty unless needed)
    max_speed2::CuVector{T}     # scratch for adaptive CFL reduction
    max_acc2::CuVector{T}       # scratch for adaptive CFL reduction
    total_pcg_iters::Int
    total_steps::Int
    max_rel_res::Float64
end

function PPEWorkspace{T}(n::Integer; sps::Bool = false) where {T<:AbstractFloat}
    return PPEWorkspace{T}(
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(UInt8, n),
        sps ? CUDA.zeros(T, n) : CuVector{T}(undef, 0),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        0,
        0,
        0.0,
    )
end

@inline function _thread_id()
    return (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
end

@inline function _gravity_vec(::Val{2}, ::Type{T}, g::T) where {T}
    return SVector{2, T}(zero(T), -g)
end
@inline function _gravity_vec(::Val{3}, ::Type{T}, g::T) where {T}
    return SVector{3, T}(zero(T), zero(T), -g)
end

# Number of periodic image shifts to test for a particle at `xi`.
@inline _periodic_shift_count(::Nothing) = Int32(1)
@inline _periodic_shift_count(::PeriodicBoundary) = Int32(3)
@inline _periodic_shift_count(::PeriodicBox{2}) = Int32(9)
@inline _periodic_shift_count(::PeriodicBox{3}) = Int32(27)

# Return `(active, shift_vec)` for periodic image index `img` (1-based).
@inline function _periodic_shift(xi::SVector{D, T}, H::T, ::Nothing, img::Int32) where {D, T}
    return (img == Int32(1), zero(SVector{D, T}))
end

@inline function _periodic_shift(xi::SVector{D, T}, H::T, per::PeriodicBoundary{D}, img::Int32) where {D, T}
    img == Int32(1) && return (true, zero(SVector{D, T}))
    ax = per.axis
    lo = T(per.lower)
    hi = T(per.upper)
    tr = SVector{D, T}(per.translation)
    if img == Int32(2)
        if xi[ax] - lo <= H
            return (true, -tr)
        end
        return (false, zero(SVector{D, T}))
    else
        if hi - xi[ax] <= H
            return (true, tr)
        end
        return (false, zero(SVector{D, T}))
    end
end

@inline function _periodic_shift(xi::SVector{2, T}, H::T, per::PeriodicBox{2}, img::Int32) where {T}
    img == Int32(1) && return (true, zero(SVector{2, T}))
    k = img - Int32(1)
    # Map k in 1..8 to (ox, oy) in {-1, 0, 1}^2 \ {(0,0)}
    idx = k >= Int32(5) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    oy = (idx ÷ Int32(3)) - Int32(1)
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - T(per.lower[1]) <= H) || (ox == Int32(-1) && T(per.upper[1]) - xi[1] <= H)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - T(per.lower[2]) <= H) || (oy == Int32(-1) && T(per.upper[2]) - xi[2] <= H)
    (ok_x && ok_y) || return (false, zero(SVector{2, T}))
    return (true, SVector{2, T}(T(ox) * T(per.lengths[1]), T(oy) * T(per.lengths[2])))
end

@inline function _periodic_shift(xi::SVector{3, T}, H::T, per::PeriodicBox{3}, img::Int32) where {T}
    img == Int32(1) && return (true, zero(SVector{3, T}))
    k = img - Int32(1)
    idx = k >= Int32(14) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    rem1 = idx ÷ Int32(3)
    oy = (rem1 % Int32(3)) - Int32(1)
    oz = (rem1 ÷ Int32(3)) - Int32(1)
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - T(per.lower[1]) <= H) || (ox == Int32(-1) && T(per.upper[1]) - xi[1] <= H)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - T(per.lower[2]) <= H) || (oy == Int32(-1) && T(per.upper[2]) - xi[2] <= H)
    ok_z = oz == Int32(0) || (oz == Int32(1) && xi[3] - T(per.lower[3]) <= H) || (oz == Int32(-1) && T(per.upper[3]) - xi[3] <= H)
    (ok_x && ok_y && ok_z) || return (false, zero(SVector{3, T}))
    return (true, SVector{3, T}(T(ox) * T(per.lengths[1]), T(oy) * T(per.lengths[2]), T(oz) * T(per.lengths[3])))
end

@inline function _cell_index_for(xq::SVector{D, T}, grid::CellGrid{D, R, Rx}, Hinv::T) where {D, T, R, Rx}
    inv_s = D == 2 ? (Hinv * T(Rx), Hinv * T(R)) :
                     (Hinv * T(Rx), Hinv * T(R), Hinv * T(R))
    return linear_cell(grid, cell_coords(xq, inv_s))
end

# Zero-overhead open-boundary role helpers (compile away when `open_cfg === nothing`)
@inline _group_at(::Nothing, i) = Int32(0)
@inline _group_at(groups, i) = @inbounds Int32(groups[i])

@inline _is_inlet_buffer(::Nothing, grp::Int32) = false
@inline _is_inlet_buffer(flow::OpenChannel, grp::Int32) = grp == flow.inlet_marker
@inline _is_inlet_buffer(::ImpingingJet, grp::Int32) = grp == Int32(2)

@inline _is_outlet_buffer(::Nothing, grp::Int32) = false
@inline _is_outlet_buffer(flow::OpenChannel, grp::Int32) = grp == flow.outlet_marker
@inline _is_outlet_buffer(::ImpingingJet, grp::Int32) = (grp == Int32(3)) | (grp == Int32(4))

@inline _is_interior_fluid(::Nothing, pti::Int32, grp::Int32) = pti == Int32(Fluid)
@inline _is_interior_fluid(flow::OpenChannel, pti::Int32, grp::Int32) = (pti == Int32(Fluid)) & (grp == flow.fluid_marker)
@inline _is_interior_fluid(::ImpingingJet, pti::Int32, grp::Int32) = (pti == Int32(Fluid)) & (grp == Int32(1))

@inline _inlet_velocity(::Nothing, ::Val{D}, ::Type{T}) where {D, T} = zero(SVector{D, T})
@inline _inlet_velocity(flow::OpenChannel, ::Val{2}, ::Type{T}) where {T} = SVector{2, T}(T(flow.velocity), zero(T))
@inline _inlet_velocity(flow::OpenChannel, ::Val{3}, ::Type{T}) where {T} = SVector{3, T}(T(flow.velocity), zero(T), zero(T))
@inline _inlet_velocity(flow::ImpingingJet, ::Val{2}, ::Type{T}) where {T} = SVector{2, T}(zero(T), -T(flow.velocity))

@inline _outlet_pressure(::Nothing, x::SVector{D, TP}, rho0::T, g::T) where {D, T, TP} = zero(T)
@inline _outlet_pressure(flow::OpenChannel, x::SVector{D, TP}, rho0::T, g::T) where {D, T, TP} =
    T(flow.outlet_pressure) + rho0 * g * max(zero(T), T(TP(flow.water_level) - x[D]))
@inline _outlet_pressure(flow::ImpingingJet, x::SVector{2, TP}, rho0::T, g::T) where {T, TP} = T(flow.outlet_pressure)

@inline _inlet_tangential_grav(::Nothing, grav::SVector{D, T}) where {D, T} = zero(SVector{D, T})
@inline _inlet_tangential_grav(::OpenChannel, grav::SVector{D, T}) where {D, T} = grav
@inline _inlet_tangential_grav(::ImpingingJet, grav::SVector{2, T}) where {T} = zero(SVector{2, T})

@inline _outlet_tangential_grav(::Nothing, grav::SVector{D, T}) where {D, T} = zero(SVector{D, T})
@inline _outlet_tangential_grav(::OpenChannel, grav::SVector{D, T}) where {D, T} = grav
@inline _outlet_tangential_grav(::ImpingingJet, grav::SVector{2, T}) where {T} = grav

# -----------------------------------------------------------------------------
# 1. Viscous + Gravity Predictor Kernel (all viscosity models + boundary forces)
# -----------------------------------------------------------------------------

@inline function _visc_pair_accel(
    ::ZeroViscosity, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    return zero(SVector{D, T})
end

@inline function _visc_pair_accel(
    visc::Laminar, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    # Morris (1997): 2 ν₀ Vⱼ (xᵢⱼ ⋅ ∇ᵢWᵢⱼ) / (d² + η²) vᵢⱼ
    w = T(2) * T(visc.ν₀) * vol0 * dot(xij, gW) / (d2 + eta2)
    return w * vij
end

@inline function _visc_pair_accel(
    visc::MonaghanGingold, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    # Monaghan & Gingold (1983): 2(D+2) ν₀ Vⱼ (vᵢⱼ ⋅ xᵢⱼ) / (d² + η²) ∇ᵢWᵢⱼ
    K = T(2 * (D + 2))
    return (K * T(visc.ν₀) * vol0 * dot(vij, xij) / (d2 + eta2)) * gW
end

@inline function _visc_pair_accel(
    visc::ArtificialViscosity, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    vx = dot(vij, xij)
    vx < zero(T) || return zero(SVector{D, T})
    factor = is_wall_pair ? T(visc.boundary_factor) : one(T)
    mu = h * vx / (d2 + eta2)
    pi_ij = (-T(visc.α) * c0 * mu) * factor
    return (-vol0 * pi_ij) * gW
end

@inline function _visc_pair_accel(
    visc::LaminarSPS, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    nu_eff = T(visc.ν₀) + T(0.5) * (nu_sps_i + nu_sps_j)
    w = T(2) * nu_eff * vol0 * dot(xij, gW) / (d2 + eta2)
    return w * vij
end

# Compute Smagorinsky eddy viscosity ν_t = (C_s Δ)² |S| for LaminarSPS
function isph_sps_strain_kernel!(
    nu_t::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    cs_dx2::T,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi)
            nu_t[i] = zero(T)
            return nothing
        end
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        vi = Velocity[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    g = zero(SMatrix{D, D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    Int32(ParticleType[j]) == Int32(Frozen) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                    dv = Velocity[j] - vi
                    g += vol0 * (dv * gW')
                end
            end
        end
    end
    sym = T(0.5) * (g + g')
    s2 = T(2) * sum(abs2, sym)
    @inbounds nu_t[i] = cs_dx2 * sqrt(s2)
    return nothing
end

function isph_viscous_kernel!(
    Acc::CuDeviceVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    visc::SPHViscosity,
    nu_sps::CuDeviceVector{T},
    m0::T,
    rho0::T,
    c0::T,
    grav::SVector{D, T},
    boundary_forces::Bool,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
    end
    is_fluid = _is_interior_fluid(open_cfg, pti, grpi)
    is_active_body = (pti == Int32(Moving) || pti == Int32(Floating)) || (boundary_forces && pti == Int32(Fixed))
    if !is_fluid && !is_active_body
        @inbounds Acc[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        vi = Velocity[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    use_sps = visc isa LaminarSPS && length(nu_sps) == length(Position)
    nu_i = use_sps ? (@inbounds nu_sps[i]) : zero(T)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    av = is_fluid ? grav : zero(SVector{D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = Int32(ParticleType[j])
                    ptj == Int32(Frozen) && continue
                    # Boundary particles only accumulate viscous force from fluid neighbors
                    if !is_fluid && ptj != Int32(Fluid)
                        continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                    vij = vi - Velocity[j]
                    nu_j = use_sps ? nu_sps[j] : zero(T)
                    av += _visc_pair_accel(visc, xij, vij, d2, gW, vol0, SimKernel.η²,
                        SimKernel.h, c0, nu_i, nu_j, !is_fluid || ptj != Int32(Fluid))
                end
            end
        end
    end
    @inbounds Acc[i] = av
    return nothing
end

# -----------------------------------------------------------------------------
# 2. Predictor & Corrector Position / Velocity Update Kernels
# -----------------------------------------------------------------------------

function isph_predictor_update_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    dt::T,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        pti == Int32(Fluid) || return nothing
        grpi = _group_at(GroupMarker, i)
        if _is_inlet_buffer(open_cfg, grpi)
            v_in = _inlet_velocity(open_cfg, Val(D), T)
            Velocity[i] = v_in
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_in), per)
        elseif _is_outlet_buffer(open_cfg, grpi)
            v_out = Velocity[i]
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_out), per)
        else
            v_star = Velocity[i] + dt * Acc[i]
            Velocity[i] = v_star
            x_new = Position[i] + SVector{D, TP}(dt * v_star)
            Position[i] = wrap_periodic_position(x_new, per)
        end
    end
    return nothing
end

function isph_corrector_update_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    AccProj::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    dt::T,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if _is_interior_fluid(open_cfg, pti, grpi)
            ap = AccProj[i]
            Velocity[i] = Velocity[i] + dt * ap
            x_new = Position[i] + SVector{D, TP}((T(0.5) * dt * dt) * ap)
            Position[i] = wrap_periodic_position(x_new, per)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 3. PPE RHS, Free-Surface Detection, Outlet Dirichlet & Density-Invariant Kernel
# -----------------------------------------------------------------------------

function ppe_rhs_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Density::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    dt::T,
    inv_dt::T,
    g_scalar::T,
    grav::SVector{D, T},
    detect_fs::Bool,
    fs_thresh::T,
    density_inv::Bool,
    alpha_rho::T,
    update_density::Bool,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi)
            b[i] = zero(T)
            diag[i] = one(T)
            # UInt8(2) marks outlet-buffer Dirichlet particles (p = p_out)
            free_surface[i] = (pti == Int32(Fluid) && _is_outlet_buffer(open_cfg, grpi)) ? UInt8(2) : UInt8(0)
            return nothing
        end
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        vi = Velocity[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    div_v = zero(T)
    d_ii = zero(T)
    dirichlet_rhs = zero(T)
    # Self-contribution W(0) to normalized kernel sum λ_i = ∑ V_j W_ij
    w_sum = (detect_fs || density_inv || update_density) ? vol0 * Wᵢⱼ(SimKernel, zero(T)) : one(T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = Int32(ParticleType[j])
                    ptj == Int32(Frozen) && continue
                    xj = Position[j]
                    xij = SVector{D, T}(xq - xj)
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    if detect_fs || density_inv || update_density
                        w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                    end
                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                    vj = Velocity[j]
                    grpj = _group_at(GroupMarker, j)
                    is_in_j = (ptj == Int32(Fluid)) && _is_inlet_buffer(open_cfg, grpj)
                    is_out_j = (ptj == Int32(Fluid)) && _is_outlet_buffer(open_cfg, grpj)
                    if is_in_j
                        vj = vj + dt * _inlet_tangential_grav(open_cfg, grav)
                    elseif is_out_j
                        vj = vj + dt * _outlet_tangential_grav(open_cfg, grav)
                    end
                    div_v += vol0 * dot(vj - vi, gW)
                    if ptj == Int32(Fluid) && !is_in_j
                        w = -T(2) * vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
                        d_ii += w
                        if is_out_j
                            # Move known Dirichlet outlet term -w * p_out(x_j) to RHS
                            dirichlet_rhs += w * _outlet_pressure(open_cfg, xj, rho0, g_scalar)
                        end
                    end
                end
            end
        end
    end
    is_fs = detect_fs && (w_sum < fs_thresh)
    @inbounds begin
        free_surface[i] = is_fs ? UInt8(1) : UInt8(0)
        if update_density
            Density[i] = rho0 * w_sum
        end
        if is_fs
            # Dirichlet boundary condition p_i = 0 on free surface
            b[i] = zero(T)
            diag[i] = one(T)
        else
            rhs = -(rho0 * inv_dt) * div_v + dirichlet_rhs
            if density_inv
                # Asai et al. (2012): add -α (ρ₀ - ρ*) / Δt²
                rho_star = rho0 * w_sum
                rhs -= alpha_rho * (rho0 - rho_star) * (inv_dt * inv_dt)
            end
            b[i] = rhs
            diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 4. Matrix-Free SPD PPE Operator (-L + gauge * I) with Free-Surface & Outlet Dirichlet
# -----------------------------------------------------------------------------

function ppe_apply_kernel!(
    y::CuDeviceVector{T},
    x::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    gauge::T,
    use_dirichlet::Bool,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if use_dirichlet && free_surface[i] != UInt8(0)
            y[i] = x[i]
            return nothing
        end
        if !_is_interior_fluid(open_cfg, pti, grpi)
            y[i] = zero(T)
            return nothing
        end
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        pi = x[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    acc = gauge * pi
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    Int32(ParticleType[j]) == Int32(Fluid) || continue
                    if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                        continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                    w = -T(2) * vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
                    pj = (use_dirichlet && free_surface[j] != UInt8(0)) ? zero(T) : x[j]
                    acc += w * (pi - pj)
                end
            end
        end
    end
    @inbounds y[i] = acc
    return nothing
end

function ppe_mask_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    open_cfg,
    use_dirichlet::Bool,
) where {T}
    i = _thread_id()
    i <= length(Pressure) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        keep = _is_interior_fluid(open_cfg, pti, grpi) && (!use_dirichlet || free_surface[i] == UInt8(0))
        if !keep
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

function ppe_set_dirichlet_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    open_cfg,
    rho0::T,
    g_scalar::T,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Pressure) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        fs = free_surface[i]
        if fs == UInt8(2) && pti == Int32(Fluid) && _is_outlet_buffer(open_cfg, grpi)
            Pressure[i] = _outlet_pressure(open_cfg, Position[i], rho0, g_scalar)
        elseif !_is_interior_fluid(open_cfg, pti, grpi) || fs != UInt8(0)
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 5. Open-Boundary Inlet Pressure Extrapolation, Outlet Velocity & Adami Walls
# -----------------------------------------------------------------------------

function isph_open_inlet_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    g_scalar::T,
    grav::SVector{D, T},
    clamp_negative::Bool,
    flow,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = Int32(GroupMarker[i])
        if pti != Int32(Fluid) || !_is_inlet_buffer(flow, grpi)
            return nothing
        end
        xi = Position[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    # Sample right on the inlet plane for true zero-normal-gradient (∂p/∂n = 0)
    # extension across all buffer layers without a mirrored tent kink.
    ghost = flow isa OpenChannel ?
        setindex(xi, TP(flow.inlet), 1) :
        SVector{2, TP}(xi[1], TP(flow.inlet[3]))
    cg = cell_coords(ghost, bin_scale(grid, TP(SimKernel.H⁻¹)))
    lx = cg[1] - grid.origin[1]
    ly = cg[2] - grid.origin[2]
    lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
    xlo = max(Int32(0), lx - Rx)
    xhi = min(grid.dims[1] - Int32(1), lx + Rx)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    num = zero(T)
    den = zero(T)
    @inbounds if xlo <= xhi
        for dz in dz_lo:dz_hi
            z = lz + dz
            (D == 2 || (Int32(0) <= z < grid.dims[3])) || continue
            zbase = D == 3 ? grid.dims[1] * grid.dims[2] * z : Int32(0)
            for dy in -R:R
                y = ly + dy
                (Int32(0) <= y < grid.dims[2]) || continue
                first_cell = Int32(1) + xlo + grid.dims[1] * y + zbase
                jlo = max(CellStart[first_cell] + Int32(1), fz_start)
                jhi = CellStart[first_cell + (xhi - xlo) + Int32(1)]
                for j in jlo:jhi
                    if _is_interior_fluid(flow, Int32(ParticleType[j]), Int32(GroupMarker[j]))
                        xj = Position[j]
                        delta = SVector{D, T}(xj - ghost)
                        d2 = sum(abs2, delta)
                        if d2 <= SimKernel.H²
                            w = Wᵢⱼ(SimKernel, sqrt(d2) * SimKernel.h⁻¹)
                            p_ext = flow isa OpenChannel ? (Pressure[j] + rho0 * dot(grav, SVector{D, T}(xi - xj))) : Pressure[j]
                            num += p_ext * w
                            den += w
                        end
                    end
                end
            end
        end
    end
    p_in = den > T(1e-12) ? (num / den) : _outlet_pressure(flow, xi, rho0, g_scalar)
    if clamp_negative && flow.outlet_pressure >= zero(T) && p_in < zero(T)
        p_in = zero(T)
    end
    @inbounds Pressure[i] = p_in
    return nothing
end

function isph_open_boundary_values_kernel!(
    Velocity::CuDeviceVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    g_scalar::T,
    flow,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        if pti == Int32(Frozen)
            Velocity[i] = zero(SVector{D, T})
            Pressure[i] = zero(T)
            return nothing
        end
        pti == Int32(Fluid) || return nothing
        grpi = Int32(GroupMarker[i])
        if _is_inlet_buffer(flow, grpi)
            Velocity[i] = _inlet_velocity(flow, Val(D), T)
            return nothing
        end
        _is_outlet_buffer(flow, grpi) || return nothing
        xi = Position[i]
        prev_v = Velocity[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    plane = flow isa OpenChannel ? flow.outlet : (grpi == Int32(3) ? flow.outlets[1] : flow.outlets[2])
    ghost = setindex(xi, TP(plane), 1)
    cg = cell_coords(ghost, bin_scale(grid, TP(SimKernel.H⁻¹)))
    lx = cg[1] - grid.origin[1]
    ly = cg[2] - grid.origin[2]
    lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
    xlo = max(Int32(0), lx - Rx)
    xhi = min(grid.dims[1] - Int32(1), lx + Rx)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    v_num = zero(SVector{D, T})
    den = zero(T)
    @inbounds if xlo <= xhi
        for dz in dz_lo:dz_hi
            z = lz + dz
            (D == 2 || (Int32(0) <= z < grid.dims[3])) || continue
            zbase = D == 3 ? grid.dims[1] * grid.dims[2] * z : Int32(0)
            for dy in -R:R
                y = ly + dy
                (Int32(0) <= y < grid.dims[2]) || continue
                first_cell = Int32(1) + xlo + grid.dims[1] * y + zbase
                jlo = max(CellStart[first_cell] + Int32(1), fz_start)
                jhi = CellStart[first_cell + (xhi - xlo) + Int32(1)]
                for j in jlo:jhi
                    if _is_interior_fluid(flow, Int32(ParticleType[j]), Int32(GroupMarker[j]))
                        delta = SVector{D, T}(Position[j] - ghost)
                        d2 = sum(abs2, delta)
                        if d2 <= SimKernel.H²
                            w = Wᵢⱼ(SimKernel, sqrt(d2) * SimKernel.h⁻¹)
                            v_num += w * Velocity[j]
                            den += w
                        end
                    end
                end
            end
        end
    end
    @inbounds begin
        Velocity[i] = den > T(1e-12) ? (v_num / den) : prev_v
        Pressure[i] = _outlet_pressure(flow, xi, rho0, g_scalar)
    end
    return nothing
end

function adami_wall_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    grav::SVector{D, T},
    clamp_negative::Bool,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        if pti == Int32(Fluid)
            return nothing
        end
        if pti == Int32(Frozen)
            Pressure[i] = zero(T)
            return nothing
        end
        xi = Position[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    num = zero(T)
    den = zero(T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    Int32(ParticleType[j]) == Int32(Fluid) || continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    w = Wᵢⱼ(SimKernel, q)
                    # Adami et al. (2012): p_w = (∑ p_f W_wf + ρ₀ (g ⋅ ∑ x_wf W_wf)) / ∑ W_wf
                    num += (Pressure[j] + rho0 * dot(grav, xij)) * w
                    den += w
                end
            end
        end
    end
    pw = den > T(1e-12) ? (num / den) : zero(T)
    if clamp_negative && pw < zero(T)
        pw = zero(T)
    end
    @inbounds Pressure[i] = pw
    return nothing
end

# -----------------------------------------------------------------------------
# 6. Pressure-Gradient Projection + Pairwise Boundary/Floating Force Kernel
# -----------------------------------------------------------------------------

function ppe_project_kernel!(
    AccProj::CuDeviceVector{SVector{D, T}},
    AccTotal::CuDeviceVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    use_difference::Bool,
    use_adami::Bool,
    boundary_forces::Bool,
    accumulate_total::Bool,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
    end
    is_fluid = _is_interior_fluid(open_cfg, pti, grpi)
    is_active_body = (pti == Int32(Moving) || pti == Int32(Floating)) || (boundary_forces && pti == Int32(Fixed))
    if !is_fluid && !is_active_body
        @inbounds AccProj[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        pi = Pressure[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    coeff = -m0 / (rho0 * rho0)
    ap = zero(SVector{D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = Int32(ParticleType[j])
                    ptj == Int32(Frozen) && continue
                    if !is_fluid && ptj != Int32(Fluid)
                        continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                    if is_fluid
                        pj = (ptj == Int32(Fluid) || use_adami) ? Pressure[j] : pi
                        p_term = use_difference ? (pj - pi) : (pi + pj)
                        ap += coeff * p_term * gW
                    else
                        # Exact Newton's 3rd law opposite to the force felt by fluid particle j
                        pj_f = Pressure[j]
                        pw_i = use_adami ? pi : pj_f
                        ap += coeff * (pw_i + pj_f) * gW
                    end
                end
            end
        end
    end
    @inbounds begin
        AccProj[i] = ap
        if accumulate_total
            AccTotal[i] = AccTotal[i] + ap
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 7. Free-Surface-Safe 2nd-Order Lind et al. (2012) Fickian Shifting Kernel
# -----------------------------------------------------------------------------

@inline _zero_sym_b(::Val{2}, ::Type{T}) where {T} = SVector{3, T}(zero(T), zero(T), zero(T))
@inline _zero_sym_b(::Val{3}, ::Type{T}) where {T} = SVector{6, T}(zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

@inline function _accum_sym_b(B::SVector{3, T}, x::SVector{2, T}, g_vol::SVector{2, T}) where {T}
    return SVector{3, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - T(0.5) * (x[1] * g_vol[2] + x[2] * g_vol[1]),
        B[3] - x[2] * g_vol[2],
    )
end

@inline function _accum_sym_b(B::SVector{6, T}, x::SVector{3, T}, g_vol::SVector{3, T}) where {T}
    return SVector{6, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - T(0.5) * (x[1] * g_vol[2] + x[2] * g_vol[1]),
        B[3] - T(0.5) * (x[1] * g_vol[3] + x[3] * g_vol[1]),
        B[4] - x[2] * g_vol[2],
        B[5] - T(0.5) * (x[2] * g_vol[3] + x[3] * g_vol[2]),
        B[6] - x[3] * g_vol[3],
    )
end

@inline function _sym_min_eigenvalue(B::SVector{3, T}) where {T}
    m = T(0.5) * (B[1] + B[3])
    d = T(0.5) * (B[1] - B[3])
    return m - sqrt(d * d + B[2] * B[2])
end

@inline function _sym_min_eigenvalue(B::SVector{6, T}) where {T}
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    p1 = b12 * b12 + b13 * b13 + b23 * b23
    if p1 <= T(1e-12)
        return min(b11, min(b22, b33))
    end
    q = (b11 + b22 + b33) / T(3)
    d11 = b11 - q
    d22 = b22 - q
    d33 = b33 - q
    p2 = d11 * d11 + d22 * d22 + d33 * d33 + T(2) * p1
    p = sqrt(p2 / T(6))
    inv_p = inv(p)
    k11 = d11 * inv_p
    k12 = b12 * inv_p
    k13 = b13 * inv_p
    k22 = d22 * inv_p
    k23 = b23 * inv_p
    k33 = d33 * inv_p
    detK = k11 * (k22 * k33 - k23 * k23) -
           k12 * (k12 * k33 - k23 * k13) +
           k13 * (k12 * k23 - k22 * k13)
    r = clamp(T(0.5) * detK, -one(T), one(T))
    phi = acos(r) / T(3)
    return q + T(2) * p * cos(phi + T(2 * pi / 3))
end

@inline function _sym_solve_or_fallback(B::SVector{3, T}, rhs::SVector{2, T}, min_eig::T) where {T}
    _sym_min_eigenvalue(B) >= min_eig || return rhs
    detB = B[1] * B[3] - B[2] * B[2]
    abs(detB) > T(1e-6) || return rhs
    inv_det = inv(detB)
    return SVector{2, T}(
        (B[3] * rhs[1] - B[2] * rhs[2]) * inv_det,
        (-B[2] * rhs[1] + B[1] * rhs[2]) * inv_det,
    )
end

@inline function _sym_solve_or_fallback(B::SVector{6, T}, rhs::SVector{3, T}, min_eig::T) where {T}
    _sym_min_eigenvalue(B) >= min_eig || return rhs
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    abs(detB) > T(1e-6) || return rhs
    inv_det = inv(detB)
    return SVector{3, T}(
        (c11 * rhs[1] + c12 * rhs[2] + c13 * rhs[3]) * inv_det,
        (c12 * rhs[1] + c22 * rhs[2] + c23 * rhs[3]) * inv_det,
        (c13 * rhs[1] + c23 * rhs[2] + c33 * rhs[3]) * inv_det,
    )
end

function isph_shift_kernel!(
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity,
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    dx_nom::T,
    shift_coeff::T,
    max_shift::T,
    use_fs::Bool,
    wall_normal_proj::Bool,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    do_vel = (Velocity !== nothing) && (VelShift !== nothing)
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi) || (use_fs && free_surface[i] == UInt8(1))
            Shift[i] = zero(SVector{D, T})
            if do_vel
                VelShift[i] = zero(SVector{D, T})
            end
            return nothing
        end
        xi = Position[i]
        fz_start = CellStart[Int32(2)] + Int32(1)
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    vi = do_vel ? (@inbounds Velocity[i]) : zero(SVector{D, T})
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    gradC = zero(SVector{D, T})
    wall_dir = zero(SVector{D, T})
    d2_wall_min = SimKernel.H²
    xij_wall_min = zero(SVector{D, T})
    B = _zero_sym_b(Val(D), T)
    G = zero(SMatrix{D, D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                jlo = max(jlo, fz_start)
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = Int32(ParticleType[j])
                    ptj == Int32(Frozen) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                    gradC += g_vol
                    if wall_normal_proj && ptj != Int32(Fluid)
                        wall_dir += g_vol
                        if d2 < d2_wall_min
                            d2_wall_min = d2
                            xij_wall_min = xij
                        end
                    end
                    if do_vel
                        B = _accum_sym_b(B, xij, g_vol)
                        dv = Velocity[j] - vi
                        G += dv * g_vol'
                    end
                end
            end
        end
    end
    dx_s = -shift_coeff * gradC
    # Clearance-aware solid-wall normal projection: wall_dir = ∑_{j∈wall} Vⱼ ∇ᵢWᵢⱼ
    # points into the solid boundary and d_n = -dot(xᵢ - x_{j_min}, n̂_w) is the
    # perpendicular distance to the nearest solid wall-particle plane. Clamping
    # inward normal shifting to max(0, d_n - Δx) enforces exact tangential shifting
    # (δxᵢ ⋅ n̂_w = 0) for wall-adjacent particles (d_n ≤ Δx) without ratcheting
    # deeper fluid rows (d_n > Δx) or blocking restorative outward shifts when
    # fluid is compressed against an advancing Moving/Floating boundary.
    if wall_normal_proj
        w2 = dot(wall_dir, wall_dir)
        if w2 > T(1e-12) * (SimKernel.h⁻¹ * SimKernel.h⁻¹)
            nw = wall_dir * (one(T) / sqrt(w2))
            dn = dot(dx_s, nw)
            if dn > zero(T)
                d_n_wall = -dot(xij_wall_min, nw)
                dn_max = max(zero(T), d_n_wall - dx_nom)
                if dn > dn_max
                    dx_s = dx_s - (dn - dn_max) * nw
                end
            end
        end
    end
    n2 = sum(abs2, dx_s)
    if n2 > max_shift * max_shift
        dx_s = dx_s * (max_shift / sqrt(n2))
    end
    @inbounds Shift[i] = dx_s
    if do_vel
        # 2nd-order Taylor velocity remap (Xu et al. 2009 Eq. 31; Lind et al. 2012 Eq. 25):
        # vᵢ' = vᵢ + (∇vᵢ) ⋅ δxᵢ with Bonet-Lok renormalized gradient Gᵢ Bᵢ⁻¹ when Bᵢ is
        # well-conditioned (exact for linear velocity fields even on disordered particles).
        dv_s = n2 > zero(T) ? (G * _sym_solve_or_fallback(B, dx_s, T(0.25))) : zero(SVector{D, T})
        @inbounds VelShift[i] = dv_s
    end
    return nothing
end

function isph_apply_shift_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity,
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift,
    ParticleType::CuDeviceVector,
    GroupMarker,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds if _is_interior_fluid(open_cfg, Int32(ParticleType[i]), _group_at(GroupMarker, i))
        Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(Shift[i]), per)
        if Velocity !== nothing && VelShift !== nothing
            Velocity[i] = Velocity[i] + VelShift[i]
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 8. Adaptive ISPH CFL Timestep Helper
# -----------------------------------------------------------------------------

function isph_cfl_norms_kernel!(
    speed2::CuDeviceVector{T},
    acc2::CuDeviceVector{T},
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
) where {D, T}
    i = _thread_id()
    i <= length(Velocity) || return nothing
    @inbounds begin
        pt = Int32(ParticleType[i])
        if pt == Int32(Fluid) || pt == Int32(Moving) || pt == Int32(Floating)
            speed2[i] = sum(abs2, Velocity[i])
            acc2[i] = pt == Int32(Fluid) ? sum(abs2, Acc[i]) : zero(T)
        else
            speed2[i] = zero(T)
            acc2[i] = zero(T)
        end
    end
    return nothing
end

@inline _effective_nu(::ZeroViscosity, ::Any, ::Any) = 0.0
@inline _effective_nu(v::Laminar, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::MonaghanGingold, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::LaminarSPS, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::ArtificialViscosity, h, c0) = 0.125 * Float64(v.α) * Float64(h) * Float64(c0)

function compute_isph_dt(
    ws::PPEWorkspace{T},
    Velocity,
    Acc,
    ParticleType,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    threads::Int = 128,
) where {T}
    if scheme.fixed_dt !== nothing
        return Float64(scheme.fixed_dt)
    end
    n = length(Velocity)
    @cuda threads=threads blocks=cld(n, threads) isph_cfl_norms_kernel!(
        ws.max_speed2, ws.max_acc2, Velocity, Acc, ParticleType,
    )
    u_max = sqrt(Float64(maximum(ws.max_speed2)))
    a_max = sqrt(Float64(maximum(ws.max_acc2)))
    dx = Float64(SimConstants.dx)
    h = Float64(SimKernel.h)
    g = abs(Float64(SimConstants.g))
    u_floor = max(u_max, g > 0.0 ? sqrt(g * h) : 1.0)
    dt_conv = scheme.cfl_convective * dx / max(u_floor, 1e-6)
    nu_eff = _effective_nu(visc, h, SimConstants.c₀)
    dt_visc = nu_eff > 0.0 ? (scheme.cfl_viscous * h * h / nu_eff) : Inf
    a_eff = max(a_max, g)
    dt_force = a_eff > 1e-12 ? (scheme.cfl_force * sqrt(h / a_eff)) : Inf
    dt = min(dt_conv, dt_visc, dt_force, Float64(scheme.max_dt))
    return isfinite(dt) && dt > 0.0 ? dt : (0.1 * dx)
end

# -----------------------------------------------------------------------------
# 9. Public Launch Wrappers & Matrix-Free PCG Solver
# -----------------------------------------------------------------------------

function launch_isph_viscous!(
    Acc, ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, visc::SPHViscosity;
    boundary_forces::Bool = false, GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, threads::Int = 128,
) where {D, T}
    n = length(Position)
    blocks = cld(n, threads)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    if visc isa LaminarSPS && length(ws.strain_rate) == n
        cs_dx2 = T((Float64(visc.SmagorinskyConstant) * Float64(SimConstants.dx))^2)
        @cuda threads=threads blocks=blocks isph_sps_strain_kernel!(
            ws.strain_rate, Position, Velocity, ParticleType, GroupMarker, CellStart, grid,
            SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀), cs_dx2, open_cfg, periodicity,
        )
    end
    grav = _gravity_vec(Val(D), T, T(SimConstants.g))
    @cuda threads=threads blocks=blocks isph_viscous_kernel!(
        Acc, Position, Velocity, ParticleType, GroupMarker, CellStart, grid, SimKernel, visc,
        ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀),
        grav, boundary_forces, open_cfg, periodicity,
    )
    return nothing
end

function launch_isph_predictor_update!(
    Position, Velocity, Acc, ParticleType, dt::T;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(n, threads) isph_predictor_update_kernel!(
        Position, Velocity, Acc, ParticleType, GroupMarker, dt, open_cfg, periodicity,
    )
    return nothing
end

function launch_isph_corrector_update!(
    Position, Velocity, AccProj, ParticleType, dt::T;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(n, threads) isph_corrector_update_kernel!(
        Position, Velocity, AccProj, ParticleType, GroupMarker, dt, open_cfg, periodicity,
    )
    return nothing
end

function launch_ppe_rhs!(
    ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T, dt::T;
    Density = ws.b, free_surface::Bool = false, free_surface_threshold::Real = 0.75,
    density_invariant::Bool = false, density_relaxation::Real = 0.01,
    update_density::Bool = false, g::Real = zero(T),
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, threads::Int = 128,
) where {D, T}
    n = length(Position)
    g_T = T(g)
    grav = _gravity_vec(Val(D), T, g_T)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(n, threads) ppe_rhs_kernel!(
        ws.b, ws.diag, ws.free_surface, Density, Position, Velocity, ParticleType, GroupMarker,
        CellStart, grid, SimKernel, m0, rho0, dt, inv(dt), g_T, grav, free_surface,
        T(free_surface_threshold), density_invariant, T(density_relaxation),
        update_density, open_cfg, periodicity,
    )
    return nothing
end

function launch_ppe_apply!(
    y, x, ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel, m0::T, rho0::T;
    gauge::T = T(1e-6), free_surface::Bool = false,
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(n, threads) ppe_apply_kernel!(
        y, x, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, grid,
        SimKernel, m0, rho0, gauge, free_surface, open_cfg, periodicity,
    )
    return nothing
end

# Backward-compatible 9-arg signature without `ws` (used by standalone callers)
function launch_ppe_apply!(
    y, x, Position, ParticleType, CellStart, grid,
    SimKernel, m0::T, rho0::T;
    gauge::T = T(1e-6), GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    dummy_fs = CUDA.zeros(UInt8, n)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(n, threads) ppe_apply_kernel!(
        y, x, dummy_fs, Position, ParticleType, GroupMarker, CellStart, grid,
        SimKernel, m0, rho0, gauge, false, open_cfg, periodicity,
    )
    return nothing
end

function launch_isph_open_inlet_pressure!(
    Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, open_boundary;
    clamp_negative::Bool = false, threads::Int = 128,
) where {D, T}
    open_boundary === nothing && return nothing
    flow = hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary
    n = length(Position)
    g_T = T(SimConstants.g)
    grav = _gravity_vec(Val(D), T, g_T)
    @cuda threads=threads blocks=cld(n, threads) isph_open_inlet_pressure_kernel!(
        Pressure, Position, ParticleType, GroupMarker, CellStart, grid, SimKernel,
        T(SimConstants.ρ₀), g_T, grav, clamp_negative, flow,
    )
    return nothing
end

function launch_isph_open_boundary_values!(
    Velocity, Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, open_boundary;
    threads::Int = 128,
) where {D, T}
    open_boundary === nothing && return nothing
    flow = hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary
    n = length(Position)
    @cuda threads=threads blocks=cld(n, threads) isph_open_boundary_values_kernel!(
        Velocity, Pressure, Position, ParticleType, GroupMarker, CellStart, grid, SimKernel,
        T(SimConstants.ρ₀), T(SimConstants.g), flow,
    )
    return nothing
end

function launch_adami_wall_pressure!(
    Pressure, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants;
    clamp_negative::Bool = false, periodicity = nothing, threads::Int = 128,
) where {D, T}
    n = length(Position)
    grav = _gravity_vec(Val(D), T, T(SimConstants.g))
    @cuda threads=threads blocks=cld(n, threads) adami_wall_pressure_kernel!(
        Pressure, Position, ParticleType, CellStart, grid, SimKernel,
        T(SimConstants.ρ₀), grav, clamp_negative, periodicity,
    )
    return nothing
end

function launch_ppe_project!(
    AccProj, Pressure, Position, ParticleType, CellStart, grid,
    SimKernel, m0::T, rho0::T;
    AccTotal = AccProj, pressure_gradient::Symbol = :symmetric,
    boundary_pressure_bc::Symbol = :neumann, boundary_forces::Bool = false,
    accumulate_total::Bool = false, GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(n, threads) ppe_project_kernel!(
        AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
        SimKernel, m0, rho0, pressure_gradient === :difference,
        boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
    )
    return nothing
end

"""
    launch_isph_shift!(Shift, VelShift, ws, Position, Velocity, ParticleType,
                       CellStart, grid, SimKernel, m0, rho0, shift_coeff, max_shift;
                       free_surface = false, velocity_correction = true,
                       wall_normal_projection = true, GroupMarker = nothing,
                       open_boundary = nothing, periodicity = nothing,
                       threads = 128)

Compute and apply 2nd-order accurate Lind et al. (2012) Fickian particle
shifting for ISPH fluid particles: shifts `Position` by `δxᵢ = -shift_coeff ∇Cᵢ`
(zeroed on free-surface particles when `free_surface = true`, with
clearance-aware solid wall-normal projection near boundary particles when
`wall_normal_projection = true` so inward normal shifting cannot cross inside
nominal wall clearance `Δx = (m₀/ρ₀)^(1/D)`, and magnitude clamping
`‖δxᵢ‖ ≤ max_shift`) and remaps `Velocity` via the 1st-order Taylor expansion
`vᵢ ← vᵢ + (∇vᵢ) ⋅ δxᵢ` using the Bonet-Lok renormalized gradient `Gᵢ Bᵢ⁻¹`
when well-conditioned (2nd-order `O(‖δxᵢ‖²)` accurate).
"""
function launch_isph_shift!(
    Shift, VelShift, ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T, shift_coeff::T, max_shift::T;
    free_surface::Bool = false,
    velocity_correction::Bool = true,
    wall_normal_projection::Bool = true,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    blocks = cld(n, threads)
    vol0_f64 = Float64(m0) / Float64(rho0)
    dx_nom = T(D == 2 ? sqrt(vol0_f64) : cbrt(vol0_f64))
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    vel_arg = (velocity_correction && Velocity !== nothing) ? Velocity : nothing
    vshift_arg = vel_arg === nothing ? nothing : (VelShift === nothing ? similar(Velocity) : VelShift)
    @cuda threads=threads blocks=blocks isph_shift_kernel!(
        Shift, vshift_arg, ws.free_surface, Position, vel_arg, ParticleType, GroupMarker, CellStart, grid,
        SimKernel, m0, rho0, dx_nom, shift_coeff, max_shift, free_surface, wall_normal_projection,
        open_cfg, periodicity,
    )
    @cuda threads=threads blocks=blocks isph_apply_shift_kernel!(
        Position, vel_arg, Shift, vshift_arg, ParticleType, GroupMarker, open_cfg, periodicity,
    )
    return nothing
end

# Backward-compatible 11-arg signature without positional `VelShift`/`Velocity`.
function launch_isph_shift!(
    Shift, ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel, m0::T, rho0::T, shift_coeff::T, max_shift::T;
    Velocity = nothing,
    VelShift = nothing,
    free_surface::Bool = false,
    velocity_correction::Bool = Velocity !== nothing,
    wall_normal_projection::Bool = true,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    threads::Int = 128,
) where {T}
    return launch_isph_shift!(
        Shift, VelShift, ws, Position, Velocity, ParticleType, CellStart, grid,
        SimKernel, m0, rho0, shift_coeff, max_shift;
        free_surface, velocity_correction, wall_normal_projection, GroupMarker, open_boundary, periodicity, threads,
    )
end

"""
    solve_ppe!(Pressure, ws, Position, Velocity, ParticleType, CellStart, grid,
               SimKernel, SimConstants, dt;
               rtol = 1e-4, maxiter = 150, gauge = 1e-6,
               free_surface = false, free_surface_threshold = 0.75,
               density_invariant = false, density_relaxation = 0.01,
               Density = ws.b, update_density = false,
               GroupMarker = nothing, open_boundary = nothing,
               periodicity = nothing, threads = 128)

Solve the ISPH Pressure Poisson Equation on the GPU using warm-started
matrix-free Jacobi-Preconditioned Conjugate Gradient (PCG).
When `open_boundary` is supplied (`OpenChannel` or `ImpingingJet`), inlet buffer
particles act as homogeneous Neumann boundaries and outlet buffer particles
prescribe exact Dirichlet pressure `p = p_out` (+ hydrostatic head when `g ≠ 0`
for `OpenChannel`).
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
    maxiter::Int = 150,
    gauge::Real = 1e-6,
    free_surface::Bool = false,
    free_surface_threshold::Real = 0.75,
    density_invariant::Bool = false,
    density_relaxation::Real = 0.01,
    Density = ws.b,
    update_density::Bool = false,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    threads::Int = 128,
) where {T<:AbstractFloat}
    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    g_T = T(SimConstants.g)
    dt_T = T(dt)
    n = length(Position)
    blocks = cld(n, threads)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)

    launch_ppe_rhs!(
        ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel, m0, rho0, dt_T;
        Density, free_surface, free_surface_threshold, density_invariant, density_relaxation,
        update_density, g = g_T, GroupMarker, open_boundary = open_cfg, periodicity, threads,
    )

    n_dir = (free_surface || open_cfg !== nothing) ? Int(sum(ws.free_surface)) : 0
    has_dirichlet = n_dir > 0
    g_reg = has_dirichlet ? zero(T) : T(gauge)

    @cuda threads=threads blocks=blocks ppe_mask_pressure_kernel!(
        Pressure, ws.free_surface, ParticleType, GroupMarker, open_cfg, has_dirichlet,
    )
    if !has_dirichlet
        # Closed Neumann domain: enforce compatibility ∑ b_i = 0 over fluid particles
        n_fluid = Int(sum(Int32.(ParticleType) .== Int32(Fluid)))
        if n_fluid > 0
            b_mean = T(Float64(sum(ws.b)) / n_fluid)
            @. ws.b = ifelse(Int32(ParticleType) == Int32(Fluid), ws.b - b_mean, zero(T))
        end
    end

    b_norm = sqrt(Float64(dot(ws.b, ws.b)))
    if b_norm == 0.0 || !isfinite(b_norm)
        fill!(Pressure, zero(T))
        if has_dirichlet
            @cuda threads=threads blocks=blocks ppe_set_dirichlet_pressure_kernel!(
                Pressure, ws.free_surface, Position, ParticleType, GroupMarker, open_cfg, rho0, g_T,
            )
        end
        ws.total_steps += 1
        return (0, 0.0)
    end

    launch_ppe_apply!(ws.Ad, Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel, m0, rho0;
        gauge = g_reg, free_surface = has_dirichlet, GroupMarker, open_boundary = open_cfg, periodicity, threads)
    @. ws.r = ws.b - ws.Ad
    r_norm = sqrt(Float64(dot(ws.r, ws.r)))
    if r_norm / b_norm <= rtol
        if has_dirichlet
            @cuda threads=threads blocks=blocks ppe_set_dirichlet_pressure_kernel!(
                Pressure, ws.free_surface, Position, ParticleType, GroupMarker, open_cfg, rho0, g_T,
            )
        else
            n_fluid = Int(sum(Int32.(ParticleType) .== Int32(Fluid)))
            if n_fluid > 0
                p_mean = T(Float64(sum(Pressure)) / n_fluid)
                @. Pressure = ifelse(Int32(ParticleType) == Int32(Fluid), Pressure - p_mean, zero(T))
            end
        end
        ws.total_steps += 1
        ws.max_rel_res = max(ws.max_rel_res, r_norm / b_norm)
        return (0, r_norm / b_norm)
    end

    @. ws.z = ws.r / (ws.diag + g_reg)
    copyto!(ws.d, ws.z)
    rz_old = Float64(dot(ws.r, ws.z))

    iter = 0
    for k in 1:maxiter
        iter = k
        launch_ppe_apply!(ws.Ad, ws.d, ws, Position, ParticleType, CellStart, grid, SimKernel, m0, rho0;
            gauge = g_reg, free_surface = has_dirichlet, GroupMarker, open_boundary = open_cfg, periodicity, threads)
        dAd = Float64(dot(ws.d, ws.Ad))
        (dAd <= 0.0 || !isfinite(dAd)) && break
        α = T(rz_old / dAd)
        @. Pressure += α * ws.d
        @. ws.r -= α * ws.Ad
        r_norm = sqrt(Float64(dot(ws.r, ws.r)))
        if r_norm / b_norm <= rtol
            break
        end
        @. ws.z = ws.r / (ws.diag + g_reg)
        rz_new = Float64(dot(ws.r, ws.z))
        β = T(rz_new / rz_old)
        @. ws.d = ws.z + β * ws.d
        rz_old = rz_new
    end

    if has_dirichlet
        # Preserve Dirichlet p = 0 on free surface and p = p_out on outlet buffers
        @cuda threads=threads blocks=blocks ppe_set_dirichlet_pressure_kernel!(
            Pressure, ws.free_surface, Position, ParticleType, GroupMarker, open_cfg, rho0, g_T,
        )
    else
        n_fluid = Int(sum(Int32.(ParticleType) .== Int32(Fluid)))
        if n_fluid > 0
            p_mean = T(Float64(sum(Pressure)) / n_fluid)
            @. Pressure = ifelse(Int32(ParticleType) == Int32(Fluid), Pressure - p_mean, zero(T))
        end
    end

    rel = r_norm / b_norm
    ws.total_pcg_iters += iter
    ws.total_steps += 1
    ws.max_rel_res = max(ws.max_rel_res, rel)
    return (iter, rel)
end

end

