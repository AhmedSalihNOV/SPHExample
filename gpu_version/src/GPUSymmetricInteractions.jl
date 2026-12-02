#---------------------------------------------------------------
# Newton's 3rd Law Half-Stencil Warp-Subgroup Interactions
#---------------------------------------------------------------

"""
    symmetric_interactions_supported(kernel, diffusion, viscosity) -> Bool

Whether the opt-in Newton's-3rd-law half-stencil interaction kernel
(`symmetric_interaction_kernel!`) is implemented for this combination:
2D/3D `Float32` `WendlandC2`, zero/linear density diffusion, and
zero/artificial/laminar viscosity.
"""
symmetric_interactions_supported(kernel, diffusion, viscosity) = false
function symmetric_interactions_supported(::SPHKernelInstance{<:WendlandC2, D, Float32},
                                          ::Union{ZeroDensityDiffusion, LinearDensityDiffusion, ZeroGravityLinearDensityDiffusion},
                                          ::Union{ZeroViscosity, ArtificialViscosity, Laminar}) where {D}
    return D in (2, 3)
end

const SYMMETRIC_GROUP_SIZE = 4
const SYMMETRIC_LANES_PER_PARTICLE = 8
const SYMMETRIC_DEFAULT_THREADS = 256

"""
    symmetric_interaction_blocks(n, threads = SYMMETRIC_DEFAULT_THREADS) -> Int

Grid block count for `launch_symmetric_interactions!` on `n` particles.
Each 32-thread warp processes `SYMMETRIC_GROUP_SIZE` (4) consecutive cell-sorted
particles across `SYMMETRIC_LANES_PER_PARTICLE` (8) neighbor lanes.
"""
@inline function symmetric_interaction_blocks(n::Integer, threads::Integer = SYMMETRIC_DEFAULT_THREADS)
    n <= 0 && return 0
    warps_per_block = max(1, Int(threads) ÷ 32)
    return cld(cld(Int(n), SYMMETRIC_GROUP_SIZE), warps_per_block)
end

@inline _shfl_down_vec(v::SVector{D, Float32}, delta::Int32) where {D} =
    SVector{D, Float32}(ntuple(k -> CUDA.shfl_down_sync(FULL_MASK, @inbounds(v[k]), delta), Val(D)))

@inline function _red_add_global_f32_ptr!(ptr::UInt64, val::Float32)
    Base.llvmcall(
        ("""
         define void @entry(i64 %p, float %v) alwaysinline {
             call void asm sideeffect "red.relaxed.gpu.global.add.f32 [\$0], \$1;", "l,f"(i64 %p, float %v)
             ret void
         }
         """, "entry"),
        Nothing, Tuple{UInt64, Float32}, ptr, val)
    return nothing
end

@inline function _red_add_acc!(acc::CuDeviceVector{SVector{2, Float32}, 1}, idx::Int32, v::SVector{2, Float32})
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base, v[1])
    _red_add_global_f32_ptr!(base + UInt64(4), v[2])
    return nothing
end

@inline function _red_add_acc!(acc::CuDeviceVector{SVector{3, Float32}, 1}, idx::Int32, v::SVector{3, Float32})
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base, v[1])
    _red_add_global_f32_ptr!(base + UInt64(4), v[2])
    _red_add_global_f32_ptr!(base + UInt64(8), v[3])
    return nothing
end

@inline function _red_add_rate!(dr::CuDeviceVector{Float32, 1}, idx::Int32, val::Float32)
    _red_add_global_f32_ptr!(UInt64(reinterpret(UInt, pointer(dr, idx))), val)
    return nothing
end

@inline function _red_add_rate!(dr::AccRateRateView{3, Float32}, idx::Int32, val::Float32)
    base = UInt64(reinterpret(UInt, pointer(dr.data, idx)))
    _red_add_global_f32_ptr!(base + UInt64(12), val)
    return nothing
end

@inline function _symmetric_pair_eval(
    xᵢⱼ::SVector{D, Float32}, r2::Float32,
    vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32, wallᵢ::Bool, forceᵢ::Bool,
    vⱼ::SVector{D, Float32}, ρⱼ::Float32, ρⱼ⁻¹::Float32, Pⱼ::Float32, wallⱼ::Bool, forceⱼ::Bool,
    SimDensityDiffusion, SimViscosity,
    h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, α::Float32, ν₀::Float32,
    diff_coeff::Float32, hydro_coeff::Float32,
    boundary_visc_factor::Float32, ::Val{UnitBoundaryVisc}, ::Val{TrackSignal}
) where {D, UnitBoundaryVisc, TrackSignal}
    d = sqrt(r2)
    q = d * h⁻¹
    qm2 = q - 2.0f0
    rf = αD_grad * (qm2 * qm2 * qm2)
    inv_d2 = 1.0f0 / (r2 + η²)

    vᵢⱼ = vᵢ - vⱼ
    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    pr = TrackSignal ? (v_dot_x * inv_d2) : 0.0f0

    sym = rf * v_dot_x
    wall_pair = wallᵢ & wallⱼ
    c_scale = wall_pair ? 0.0f0 : (m₀ * sym)
    dᵢ = c_scale * (ρᵢ * ρⱼ⁻¹)
    dⱼ = c_scale * (ρⱼ * ρᵢ⁻¹)

    if SimDensityDiffusion isa LinearDensityDiffusion
        if (!wallᵢ) & (!wallⱼ)
            diff_rho = (ρⱼ - ρᵢ) - hydro_coeff * xᵢⱼ[D]
            contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
            D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
            dᵢ += D_ij
            dⱼ -= D_ij
        end
    elseif SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        diff_rho = ρⱼ - ρᵢ
        contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
        D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
        dᵢ += D_ij
        dⱼ -= D_ij
    end

    if forceᵢ | forceⱼ
        Pfac = (Pᵢ + Pⱼ) * (ρᵢ⁻¹ * ρⱼ⁻¹)
        if SimViscosity isa ArtificialViscosity
            visc = 0.0f0
            if v_dot_x < 0.0f0
                mean_rho = 0.5f0 * (ρᵢ + ρⱼ)
                mu = h * v_dot_x * inv_d2
                visc = -m₀ * (-α * c₀ * mu) / mean_rho
                if !UnitBoundaryVisc && (wallᵢ | wallⱼ)
                    visc *= boundary_visc_factor
                end
            end
            f_vec = ((-m₀ * Pfac + visc) * rf) * xᵢⱼ
        elseif SimViscosity isa Laminar
            ∇W = rf * xᵢⱼ
            term = (4.0f0 * m₀ * ν₀ * (rf * r2)) * inv_d2 / (ρᵢ + ρⱼ)
            f_vec = (-m₀ * Pfac) * ∇W + term * vᵢⱼ
        else
            f_vec = (-m₀ * Pfac * rf) * xᵢⱼ
        end
    else
        f_vec = zero(SVector{D, Float32})
    end
    return f_vec, dᵢ, dⱼ, pr
end

@inline function _symmetric_eos(rho::Float32, inv_rho0::Float32, Cb::Float32, p_bg::Float32, ::Val{HasBg}) where {HasBg}
    r = rho * inv_rho0
    r2 = r * r
    r4 = r2 * r2
    p = Cb * (r4 * r2 * r - 1.0f0)
    return HasBg ? (p + p_bg) : p
end

@inline _symmetric_pressure(::Nothing, j::Int32, rho::Float32, inv_rho0::Float32, Cb::Float32, p_bg::Float32, has_bg::Val) =
    _symmetric_eos(rho, inv_rho0, Cb, p_bg, has_bg)
@inline _symmetric_pressure(cache, j::Int32, rho::Float32, inv_rho0::Float32, Cb::Float32, p_bg::Float32, has_bg::Val) =
    @inbounds cache[j]

@inline function _symmetric_row_scan!(
    acc_i::SVector{D, Float32}, dr_i::Float32, pr_i::Float32,
    jlo::Int32, jhi::Int32, i::Int32, valid_i::Bool,
    xᵢ::SVector{D, Float32}, vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    wallᵢ::Bool, forceᵢ::Bool,
    p::Int32, l::Int32, sub_mask::UInt32,
    AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, α::Float32, ν₀::Float32,
    ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32, diff_coeff::Float32, hydro_coeff::Float32,
    boundary_visc_factor::Float32, ::Val{UnitBoundaryVisc}, ::Val{HasBg},
    ::Val{BoundaryForces}, ::Val{FrozenParticles}, ::Val{CheckGt}, ::Val{TrackSignal}
) where {D, UnitBoundaryVisc, HasBg, BoundaryForces, FrozenParticles, CheckGt, TrackSignal}
    j_base = jlo
    while j_base <= jhi
        j = j_base + l
        in_bounds = j <= jhi
        hit = false
        xᵢⱼ = zero(SVector{D, Float32})
        r2 = 0.0f0
        if in_bounds
            xⱼ = load_vec(Position, j)
            xᵢⱼ = xᵢ - xⱼ
            r2 = dot(xᵢⱼ, xᵢⱼ)
            hit = CheckGt ? (valid_i & (j > i) & (r2 <= H²)) : (valid_i & (r2 <= H²))
        end
        ballot = CUDA.vote_ballot_sync(FULL_MASK, hit)
        if ballot != UInt32(0)
            f_j = zero(SVector{D, Float32})
            d_j = 0.0f0
            if hit
                @inbounds typeⱼ = ParticleType[j]
                if !FrozenParticles || typeⱼ != Frozen
                    wallⱼ = is_wall(typeⱼ)
                    forceⱼ = BoundaryForces | (typeⱼ == Fluid) | (typeⱼ == Floating)
                    if !(wallᵢ & wallⱼ & !BoundaryForces)
                        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                            vrⱼ = load_vel_rho(vel_rho, j)
                            vⱼ, ρⱼ, Pⱼ = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
                        else
                            vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                            Pⱼ = _symmetric_pressure(Pressure, j, ρⱼ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
                        end
                        ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                        f_vec, dᵢ, dⱼ_val, pr = _symmetric_pair_eval(
                            xᵢⱼ, r2, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ,
                            vⱼ, ρⱼ, ρⱼ⁻¹, Pⱼ, wallⱼ, forceⱼ,
                            SimDensityDiffusion, SimViscosity,
                            h, h⁻¹, η², αD_grad, m₀, c₀, α, ν₀, diff_coeff, hydro_coeff,
                            boundary_visc_factor, Val(UnitBoundaryVisc), Val(TrackSignal))
                        if TrackSignal
                            pr_i = max(pr_i, pr)
                        end
                        if forceᵢ
                            acc_i += f_vec
                        end
                        dr_i += dᵢ
                        if forceⱼ
                            f_j = -f_vec
                        end
                        d_j = dⱼ_val
                    end
                end
            end
            # Subgroup reduction across the 4 contiguous particle slots (p = 0..3)
            # using full-warp shuffles (zero sub-warp serialization).
            f_j = f_j + _shfl_down_vec(f_j, Int32(2))
            d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(2))
            f_j = f_j + _shfl_down_vec(f_j, Int32(1))
            d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(1))
            if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                if BoundaryForces || !iszero(f_j)
                    _red_add_acc!(AccOut, j, f_j)
                end
                if BoundaryForces || d_j != 0.0f0
                    _red_add_rate!(dρdtI, j, d_j)
                end
            end
        end
        j_base += Int32(SYMMETRIC_LANES_PER_PARTICLE)
    end
    return acc_i, dr_i, pr_i
end

@inline function _symmetric_warp_range(c::Int32, valid_i::Bool)
    active = valid_i & (c > Int32(1))
    c_min = active ? c : typemax(Int32)
    c_max = active ? c : Int32(0)
    c_min = min(c_min, CUDA.shfl_xor_sync(FULL_MASK, c_min, Int32(2)))
    c_max = max(c_max, CUDA.shfl_xor_sync(FULL_MASK, c_max, Int32(2)))
    c_min = min(c_min, CUDA.shfl_xor_sync(FULL_MASK, c_min, Int32(1)))
    c_max = max(c_max, CUDA.shfl_xor_sync(FULL_MASK, c_max, Int32(1)))
    return c_min, c_max
end

function symmetric_interaction_kernel!(
    AccOut, dρdtI, Position::AbstractVector{SVector{D, Float32}},
    Density::AbstractVector{Float32}, Velocity::AbstractVector{SVector{D, Float32}},
    ParticleType, CellStart, CellID, gridarg, step,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, α::Float32, ν₀::Float32,
    ρ₀::Float32, ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32,
    diff_coeff::Float32, hydro_coeff::Float32,
    InvDensity, Pressure, vel_rho, n::Int32,
    ::Val{BoundaryForces}, ::Val{FrozenParticles},
    pair_signal, boundary_visc_factor::Float32,
    ::Val{UnitBoundaryVisc}, ::Val{HasBg}
) where {D, BoundaryForces, FrozenParticles, UnitBoundaryVisc, HasBg}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    n = step_particle_count(step, n)

    tid = threadIdx().x - Int32(1)
    warp_in_blk = tid >> Int32(5)
    lane = tid & Int32(31)
    p = lane & Int32(SYMMETRIC_GROUP_SIZE - 1)
    l = lane >> Int32(2)

    chunk = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + warp_in_blk
    p_lo = chunk * Int32(SYMMETRIC_GROUP_SIZE) + Int32(1)
    i = p_lo + p
    valid_i = i <= n

    xᵢ = zero(SVector{D, Float32})
    vᵢ = zero(SVector{D, Float32})
    ρᵢ = ρ₀
    ρᵢ⁻¹ = ρ₀⁻¹
    Pᵢ = 0.0f0
    wallᵢ = true
    forceᵢ = false
    c = Int32(1)
    if valid_i
        @inbounds typeᵢ = ParticleType[i]
        if !FrozenParticles || typeᵢ != Frozen
            xᵢ = load_vec(Position, i)
            wallᵢ = is_wall(typeᵢ)
            forceᵢ = BoundaryForces | (typeᵢ == Fluid) | (typeᵢ == Floating)
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                vrᵢ = load_vel_rho(vel_rho, i)
                vᵢ, ρᵢ = vrᵢ.vel, vrᵢ.rho
                Pᵢ = forceᵢ ? vrᵢ.p : 0.0f0
            else
                vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, i)
                Pᵢ = forceᵢ ? _symmetric_pressure(Pressure, i, ρᵢ, ρ₀⁻¹, Cb, p_bg, Val(HasBg)) : 0.0f0
            end
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
            @inbounds c = CellID[i]
        else
            valid_i = false
        end
    end

    c_min, c_max = if FrozenParticles
        _symmetric_warp_range(c, valid_i)
    elseif p_lo <= n
        cmn = CUDA.shfl_sync(FULL_MASK, c, Int32(1))
        last_p = min(Int32(SYMMETRIC_GROUP_SIZE - 1), n - p_lo)
        cmx = CUDA.shfl_sync(FULL_MASK, c, last_p + Int32(1))
        cmn, cmx
    else
        Int32(2), Int32(0)
    end

    acc_i = zero(SVector{D, Float32})
    dr_i = 0.0f0
    pr_i = 0.0f0
    track_signal = Val(pair_signal !== nothing)

    if c_max > Int32(1)
        Rx = x_reach(grid)
        n1 = grid.dims[1]
        sub_mask = UInt32(0xf) << (l * Int32(SYMMETRIC_GROUP_SIZE))
        @inbounds fz_start = FrozenParticles ? (CellStart[Int32(2)] + Int32(1)) : Int32(1)

        if D == 2
            @inbounds begin
                r0_lo = FrozenParticles ? max(p_lo + Int32(1), fz_start) : (p_lo + Int32(1))
                r0_hi = CellStart[c_max + Rx + Int32(1)]
                r1_lo = max(CellStart[c_min + n1 - Rx] + Int32(1), max(r0_hi, p_lo + Int32(SYMMETRIC_GROUP_SIZE - 1)) + Int32(1))
                r1_hi = CellStart[c_max + n1 + Rx + Int32(1)]
            end
            acc_i, dr_i, pr_i = _symmetric_row_scan!(
                acc_i, dr_i, pr_i, r0_lo, r0_hi, i, valid_i,
                xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
                AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
                SimDensityDiffusion, SimViscosity,
                H², h, h⁻¹, η², αD_grad, m₀, c₀, α, ν₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                Val(BoundaryForces), Val(FrozenParticles), Val(true), track_signal)
            acc_i, dr_i, pr_i = _symmetric_row_scan!(
                acc_i, dr_i, pr_i, r1_lo, r1_hi, i, valid_i,
                xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
                AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
                SimDensityDiffusion, SimViscosity,
                H², h, h⁻¹, η², αD_grad, m₀, c₀, α, ν₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                Val(BoundaryForces), Val(FrozenParticles), Val(false), track_signal)
        else
            n12 = n1 * grid.dims[2]
            @inbounds begin
                r0_lo = FrozenParticles ? max(p_lo + Int32(1), fz_start) : (p_lo + Int32(1))
                r0_hi = CellStart[c_max + Rx + Int32(1)]
            end
            running_hi = max(r0_hi, p_lo + Int32(SYMMETRIC_GROUP_SIZE - 1))
            acc_i, dr_i, pr_i = _symmetric_row_scan!(
                acc_i, dr_i, pr_i, r0_lo, r0_hi, i, valid_i,
                xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
                AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
                SimDensityDiffusion, SimViscosity,
                H², h, h⁻¹, η², αD_grad, m₀, c₀, α, ν₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                Val(BoundaryForces), Val(FrozenParticles), Val(true), track_signal)
            for row in Int32(1):Int32(4)
                off = row == Int32(1) ? n1 :
                      row == Int32(2) ? (n12 - n1) :
                      row == Int32(3) ? n12 : (n12 + n1)
                @inbounds begin
                    jlo = max(CellStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                    jhi = CellStart[c_max + off + Rx + Int32(1)]
                end
                running_hi = max(running_hi, jhi)
                acc_i, dr_i, pr_i = _symmetric_row_scan!(
                    acc_i, dr_i, pr_i, jlo, jhi, i, valid_i,
                    xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
                    AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
                    SimDensityDiffusion, SimViscosity,
                    H², h, h⁻¹, η², αD_grad, m₀, c₀, α, ν₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                    boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                    Val(BoundaryForces), Val(FrozenParticles), Val(false), track_signal)
            end
        end

        # Reduce particle i's contributions across the 8 lanes (strides 4, 8, 16)
        acc_i = acc_i + _shfl_down_vec(acc_i, Int32(4))
        dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(4))
        acc_i = acc_i + _shfl_down_vec(acc_i, Int32(8))
        dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(8))
        acc_i = acc_i + _shfl_down_vec(acc_i, Int32(16))
        dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(16))

        if valid_i && l == Int32(0)
            if forceᵢ
                _red_add_acc!(AccOut, i, acc_i)
            end
            _red_add_rate!(dρdtI, i, dr_i)
        end
    end

    store_pair_signal!(pair_signal, pr_i)
    return nothing
end

"""
    launch_symmetric_interactions!(AccOut, dρdtI, Position, Density, Velocity, ParticleType,
                                   CellStart, CellID, grid, step, SimDensityDiffusion, SimViscosity,
                                   SimKernel, SimConstants; ...)

Launch the Newton's-3rd-law half-stencil interaction kernel (`symmetric_interaction_kernel!`).
`AccOut` and `dρdtI` must be zeroed prior to launch (in the simulation loop,
`half_step_kernel!` and `final_step_kernel!` zero them on consume without extra launches).
"""
function launch_symmetric_interactions!(
    AccOut, dρdtI, Position, Density, Velocity, ParticleType,
    CellStart, CellID, grid, step,
    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants;
    threads::Integer = SYMMETRIC_DEFAULT_THREADS,
    boundary_forces::Val = Val(true),
    inverse_density = nothing, pressure = nothing,
    frozen_particles::Val = Val(false),
    always_inline::Bool = true, fastmath::Bool = true,
    pair_signal = nothing, vel_rho = nothing, l2_policy = nothing
)
    n = length(Position)
    n == 0 && return nothing
    thr = threads >= 32 && threads % 32 == 0 ? Int(threads) : SYMMETRIC_DEFAULT_THREADS
    blocks = symmetric_interaction_blocks(n, thr)
    if pair_signal isa PairSignalPartials && length(pair_signal.values) < blocks
        throw(ArgumentError("Pair signal partials require at least $blocks slots for symmetric interactions"))
    end
    boundary_visc_factor = SimViscosity isa ArtificialViscosity ? Float32(SimViscosity.boundary_factor) : 1.0f0
    unit_bvisc = Val(boundary_visc_factor == 1.0f0)
    ρ₀ = Float32(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    c₀ = Float32(SimConstants.c₀)
    Cb = Float32((Float64(SimConstants.c₀)^2 * Float64(SimConstants.ρ₀)) / 7.0)
    p_bg = Float32(SimConstants.BackgroundPressure)
    has_bg = Val(!iszero(p_bg))
    diff_coeff = Float32(SimConstants.δᵩ * SimKernel.h * SimConstants.c₀ * SimConstants.m₀)
    hydro_coeff = Float32(SimConstants.ρ₀ * SimConstants.g * (SimConstants.ρ₀ / (SimConstants.Cb * SimConstants.γ)))
    l2_win = resolve_l2_window(l2_policy, Position, Velocity, vel_rho, CellStart, AccOut, dρdtI)
    with_l2_window(CUDA.stream(), l2_win) do
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=blocks symmetric_interaction_kernel!(
            AccOut, dρdtI, Position, Density, Velocity, ParticleType,
            CellStart, CellID, grid, step,
            SimDensityDiffusion, SimViscosity,
            Float32(SimKernel.H²), Float32(SimKernel.h), Float32(SimKernel.h⁻¹), Float32(SimKernel.η²), Float32(SimKernel.αD_grad),
            Float32(SimConstants.m₀), c₀, Float32(SimConstants.α), Float32(SimConstants.ν₀),
            ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
            inverse_density, pressure, vel_rho, Int32(n),
            boundary_forces, frozen_particles, pair_signal, boundary_visc_factor, unit_bvisc, has_bg)
    end
    return nothing
end
