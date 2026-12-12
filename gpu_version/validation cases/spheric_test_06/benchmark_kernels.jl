# Kernel accuracy & speed study on SPHERIC Test 06 (Moving Square, Re = 100)
# across multiple resolutions (levels of accuracy).
#
# Usage from repo root:
#   julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/benchmark_kernels.jl" 0.05 0.025
#
using CUDA
using Printf
using Statistics
using TimerOutputs
using SPHExampleGPU

const SVector = SPHExampleGPU.SVector
const h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
const CSV = SPHExampleGPU.SimulationGeometry.CSV

function load_reference_force(reynolds::Int)
    re_tag = lpad(string(reynolds), 3, '0')
    path = joinpath(@__DIR__, "reference", "Force_Re$(re_tag).dat")
    ts = Float64[]
    cdp = Float64[]
    cdv = Float64[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || !occursin(r"^[+-]?[0-9.]", s)) && continue
        cols = parse.(Float64, split(s))
        push!(ts, cols[1])
        push!(cdp, cols[2])
        push!(cdv, cols[3])
    end
    return ts, cdp, cdv
end

function interp_linear(xs::Vector{Float64}, ys::Vector{Float64}, x::Float64)
    x <= xs[1] && return ys[1]
    x >= xs[end] && return ys[end]
    idx = searchsortedlast(xs, x)
    idx >= length(xs) && return ys[end]
    x0, x1 = xs[idx], xs[idx + 1]
    t = (x - x0) / (x1 - x0)
    return ys[idx] + t * (ys[idx + 1] - ys[idx])
end

function load_motion_trajectory()
    motion_times = Float64[]
    motion_speeds = Float64[]
    for line in eachline(joinpath(@__DIR__, "reference", "Motion_Body.dat"))
        stripped = strip(line)
        (isempty(stripped) || !occursin(r"^[+-]?[0-9.]", stripped)) && continue
        cols = parse.(Float64, split(stripped))
        push!(motion_times, cols[1])
        push!(motion_speeds, cols[3])
    end
    motion_offsets = [SVector(0.0, 0.0)]
    for i in 2:length(motion_times)
        dx_step = 0.5 * (motion_speeds[i - 1] + motion_speeds[i]) * (motion_times[i] - motion_times[i - 1])
        push!(motion_offsets, motion_offsets[end] + SVector(dx_step, 0.0))
    end
    return motion_times, motion_offsets, motion_speeds
end

function run_moving_square_kernel(kernel_name::String, k32, k64;
        dx::Float64 = 0.05,
        reynolds::Int = 100,
        sim_time::Float64 = 8.0,
        output_dt::Float64 = 0.05,
        coefh::Float64 = 2.0,
        out_root::String = joinpath(@__DIR__, "runs", "kernel_benchmark"))

    Dimensions = 2
    FloatType = Float32
    boundary_mode = UpdatedMDBC

    tank_size = SVector(10.0, 5.0)
    body_center = SVector(1.5, 2.5)
    body_size = SVector(1.0, 1.0)

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 0.0,
        c₀ = 160.0,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    h_val = coefh * sqrt(2.0) * dx
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(k32; h = FloatType(h_val))

    nx, ny = round.(Int, tank_size ./ dx)
    body_cells = round.(Int, body_size ./ dx)
    body_start = round.(Int, (body_center - body_size / 2) ./ dx)
    layers = ceil(Int, Float64(SimKernel.H) / dx) + 1

    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    body = SVector{2, Float64}[]
    for j in -layers:ny+layers-1, i in -layers:nx+layers-1
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if !(0 <= i < nx && 0 <= j < ny)
            push!(walls, p)
        elseif body_start[1] <= i < body_start[1] + body_cells[1] &&
                body_start[2] <= j < body_start[2] + body_cells[2]
            push!(body, p)
        else
            push!(fluid, p)
        end
    end

    function make_wall(points, marker, type)
        offsets = map(points) do p
            if type == Fixed
                return SVector(
                    p[1] < 0.0 ? -2 * p[1] : p[1] > tank_size[1] ? 2 * (tank_size[1] - p[1]) : 0.0,
                    p[2] < 0.0 ? -2 * p[2] : p[2] > tank_size[2] ? 2 * (tank_size[2] - p[2]) : 0.0,
                )
            end
            rel = p - body_center
            gap = body_size / 2 - abs.(rel)
            return SVector(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-12) ?
                2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
        end
        particles = particle_struct_array(points, SimConstants.ρ₀;
            GhostPoints = points .+ offsets,
            GhostNormals = SVector{Dimensions, FloatType}.(offsets),
        )
        return SPHGeometry{Dimensions, FloatType}(Particles = particles, GroupMarker = marker, Type = type)
    end

    Tank = make_wall(walls, 1, Fixed)
    Water = SPHGeometry{Dimensions, FloatType}(fluid; Density = SimConstants.ρ₀, GroupMarker = 2, Type = Fluid)
    Square = make_wall(body, 3, Moving)
    SimulationGeometry = [Tank, Water, Square]

    motion_times, motion_offsets, motion_speeds = load_motion_trajectory()
    SquareMotion = PrescribedMotion(Square.GroupMarker;
        translation = SampledTrajectory(motion_times, motion_offsets;
            velocities = [SVector(u, 0.0) for u in motion_speeds]),
    )

    n_body = round(Int, body_size[1] / dx)
    save_dir = joinpath(out_root, "Re$(reynolds)_n$(lpad(string(n_body), 3, '0'))_$(kernel_name)")
    mkpath(save_dir)
    CleanUpSimulationFolder(save_dir)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        ConsistentShifting,
        NoKernelOutput,
        boundary_mode,
        NoLog,
    }(
        SimulationName = "MovingSquare",
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = output_dt,
        OutputVariables = ["Density", "Pressure", "Velocity", "Type", "GroupMarker"],
        GPUDoublePosition = true,
        GPUTensileInstabilityControl = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = false,
    )

    SimViscosity = Laminar(ν₀ = 1.0 / reynolds)
    SimDensityDiffusion = AntuonoDensityDiffusion()
    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    t0 = time()
    res = RunSimulation(
        SimGeometry = SimulationGeometry,
        SimMetaData = SimMetaData,
        SimConstants = SimConstants,
        SimLogger = SimLogger,
        SimParticles = SimParticles,
        SimKernel = SimKernel,
        SimViscosity = SimViscosity,
        SimDensityDiffusion = SimDensityDiffusion,
        SimTimeStepping = RK4TimeStepping(),
        SimMotion = SquareMotion,
    )
    CUDA.synchronize()
    wall_s = time() - t0
    steps = res.performance.steps

    # Compute pressure & viscous drag histories using the matching kernel in Float64
    c64 = SimulationConstants{Float64}(Dimensions; dx = dx, ρ₀ = Float64(SimConstants.ρ₀),
        g = Float64(SimConstants.g), c₀ = Float64(SimConstants.c₀), δᵩ = Float64(SimConstants.δᵩ),
        BackgroundPressure = Float64(SimConstants.BackgroundPressure))
    inst64 = SPHKernelInstance{Dimensions, Float64}(k64; h = Float64(SimKernel.h))

    sim_t = Float64[]
    sim_cdp = Float64[]
    sim_cdv = Float64[]

    h5open(joinpath(save_dir, "MovingSquare.vtkhdf"), "r") do file
        root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
        times = read(root["Steps/Values"])
        offsets = read(root["Steps/PointOffsets"])
        counts = read(root["NumberOfPoints"])
        for frame in eachindex(times)
            cols = offsets[frame] + 1 : offsets[frame] + counts[frame]
            pos = [SVector{2, Float64}(x[1], x[2]) for x in eachcol(root["Points"][:, cols])]
            vel = [SVector{2, Float64}(v[1], v[2]) for v in eachcol(root["PointData/Velocity"][:, cols])]
            rho = Float64.(root["PointData/Density"][cols])
            types = root["PointData/Type"][cols]
            markers = root["PointData/GroupMarker"][cols]
            fluid_cells = Dict{Tuple{Int, Int}, Vector{Int}}()
            cell(x) = (floor(Int, x[1] / inst64.H), floor(Int, x[2] / inst64.H))
            for j in eachindex(types)
                types[j] == Int(Fluid) && push!(get!(() -> Int[], fluid_cells, cell(pos[j])), j)
            end
            pf = zero(SVector{2, Float64})
            vf = zero(pf)
            bc_sum = zero(SVector{2, Float64})
            bc_cnt = 0
            for i in eachindex(types)
                if markers[i] == Square.GroupMarker && types[i] == Int(Moving)
                    bc_sum += pos[i]
                    bc_cnt += 1
                end
            end
            bc_cur = bc_cnt > 0 ? bc_sum / bc_cnt : body_center
            for i in eachindex(types)
                (markers[i] == Square.GroupMarker && types[i] == Int(Moving)) || continue
                ix, iy = cell(pos[i])
                pi = EquationOfStateGamma7(rho[i], c64.c₀, c64.ρ₀, inv(c64.ρ₀), c64.BackgroundPressure)
                v_visc_i = vel[i]
                rel = pos[i] - bc_cur
                gap = body_size / 2 - abs.(rel)
                off = SVector(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-10) ?
                    2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
                off_n = sqrt(sum(abs2, off))
                if off_n > 1e-12
                    gp = pos[i] + off
                    n_hat = off / off_n
                    gix, giy = cell(gp)
                    vnum = zero(SVector{2, Float64}); wden = 0.0
                    for cy in giy-1:giy+1, cx in gix-1:gix+1
                        nbs = get(fluid_cells, (cx, cy), nothing)
                        nbs === nothing && continue
                        for j in nbs
                            d2g = sum(abs2, gp - pos[j])
                            0 < d2g < inst64.H² || continue
                            wg = Wᵢⱼ(inst64, sqrt(d2g) * inst64.h⁻¹) * (c64.m₀ / rho[j])
                            vnum += wg * vel[j]; wden += wg
                        end
                    end
                    if wden > 0.0
                        dv_rel = (vnum / wden) - vel[i]
                        dv_t = dv_rel - (dv_rel[1] * n_hat[1] + dv_rel[2] * n_hat[2]) * n_hat
                        v_visc_i = vel[i] - dv_t
                    end
                end
                for cy in iy-1:iy+1, cx in ix-1:ix+1
                    neighbors = get(fluid_cells, (cx, cy), nothing)
                    neighbors === nothing && continue
                    for j in neighbors
                        sep = pos[i] - pos[j]
                        d2 = sum(abs2, sep)
                        0 < d2 < inst64.H² || continue
                        grad = ∇Wᵢⱼ(inst64, sqrt(d2) * inst64.h⁻¹, sep)
                        pj = EquationOfStateGamma7(rho[j], c64.c₀, c64.ρ₀, inv(c64.ρ₀), c64.BackgroundPressure)
                        pf += -c64.m₀^2 * (pi + pj) / (rho[i] * rho[j]) * grad
                        visc, _ = compute_viscosity(SimViscosity, inst64, c64, nothing, sep,
                            v_visc_i - vel[j], grad, d2, rho[i], rho[j], inv(rho[i]), inv(rho[j]), 1, 2)
                        vf += c64.m₀ * visc
                    end
                end
            end
            scale = -2.0 / (c64.ρ₀ * body_size[1])
            push!(sim_t, times[frame])
            push!(sim_cdp, scale * pf[1])
            push!(sim_cdv, scale * vf[1])
        end
    end

    # Remove large VTKHDF file after extracting drag history to save disk space
    rm(joinpath(save_dir, "MovingSquare.vtkhdf"); force = true)

    ref_t, ref_cdp, ref_cdv = load_reference_force(reynolds)
    err_p = Float64[]
    err_v = Float64[]
    err_tot = Float64[]
    steady_sim = Float64[]
    steady_ref = Float64[]
    for k in eachindex(sim_t)
        t = sim_t[k]
        t < ref_t[1] && continue
        t > ref_t[end] && continue
        rp = interp_linear(ref_t, ref_cdp, t)
        rv = interp_linear(ref_t, ref_cdv, t)
        ep = sim_cdp[k] - rp
        ev = sim_cdv[k] - rv
        push!(err_p, ep)
        push!(err_v, ev)
        push!(err_tot, (sim_cdp[k] + sim_cdv[k]) - (rp + rv))
        if t >= 4.0
            push!(steady_sim, sim_cdp[k] + sim_cdv[k])
            push!(steady_ref, rp + rv)
        end
    end

    rmse_p = sqrt(mean(abs2, err_p))
    rmse_v = sqrt(mean(abs2, err_v))
    rmse_tot = sqrt(mean(abs2, err_tot))
    peak_p_sim = maximum(sim_cdp)
    peak_p_ref = maximum(ref_cdp)
    peak_p_rel_err = 100.0 * (peak_p_sim - peak_p_ref) / peak_p_ref
    steady_mean_sim = mean(steady_sim)
    steady_mean_ref = mean(steady_ref)
    steady_rel_err = 100.0 * (steady_mean_sim - steady_mean_ref) / steady_mean_ref

    CSV.write(joinpath(save_dir, "drag_history.csv"),
        [(; time = sim_t[i], cd_pressure = sim_cdp[i], cd_viscous = sim_cdv[i]) for i in eachindex(sim_t)])

    return (;
        dx = dx,
        n_body = n_body,
        n_fluid = length(fluid),
        kernel = kernel_name,
        wall_s = wall_s,
        steps = steps,
        ms_per_step = 1e3 * wall_s / max(steps, 1),
        rmse_cdp = rmse_p,
        rmse_cdv = rmse_v,
        rmse_cdtot = rmse_tot,
        peak_cdp = peak_p_sim,
        peak_cdp_err_pct = peak_p_rel_err,
        steady_cdtot = steady_mean_sim,
        steady_cdtot_err_pct = steady_rel_err,
    )
end

function main()
    dxs = isempty(ARGS) ? [0.05, 0.04] : parse.(Float64, ARGS)
    coefh = parse(Float64, get(ENV, "SPH_COEFH", "2.0"))
    kernel_filter = strip(get(ENV, "SPH_KERNELS", ""))
    all_kernels = (
        ("WendlandC0",   WendlandC0(),          WendlandC0()),
        ("WendlandC2",   WendlandC2(),          WendlandC2()),
        ("WendlandC4",   WendlandC4(),          WendlandC4()),
        ("WendlandC6",   WendlandC6(),          WendlandC6()),
        ("WendlandCM05", WendlandCM05(),        WendlandCM05()),
        ("WendlandCM04", WendlandCM04(),        WendlandCM04()),
        ("CubicSpline",  CubicSpline{Float32}(), CubicSpline{Float64}()),
    )
    kernels = isempty(kernel_filter) ? all_kernels :
        Tuple(k for k in all_kernels if k[1] in split(kernel_filter, ","))

    dev = CUDA.name(CUDA.device())
    println("Moving Square (SPHERIC Test 06, Re=100) Kernel Accuracy & Speed Study on $dev")
    println("Resolutions dx = $(dxs), coefh = $(coefh)")
    println()

    out_root = joinpath(@__DIR__, "runs", "kernel_benchmark")
    mkpath(out_root)
    all_rows = NamedTuple[]

    for dx in dxs
        n_body = round(Int, 1.0 / dx)
        println("=== Resolution dx = $dx (n = $n_body across 1m square, coefh = $coefh) ===")
        @printf("%-14s | %7s | %6s | %6s | %9s | %9s | %9s | %8s | %8s\n",
            "Kernel", "Wall(s)", "Steps", "ms/st", "RMSE_CdP", "RMSE_CdV", "RMSE_Tot", "PeakP%", "Stdy4-8%")
        println("-"^97)
        dx_rows = NamedTuple[]
        for (name, k32, k64) in kernels
            row = run_moving_square_kernel(name, k32, k64; dx = dx, coefh = coefh, out_root = out_root)
            push!(all_rows, row)
            push!(dx_rows, row)
            @printf("%-14s | %7.2f | %6d | %6.3f | %9.5f | %9.5f | %9.5f | %+7.2f%% | %+7.2f%%\n",
                row.kernel, row.wall_s, row.steps, row.ms_per_step,
                row.rmse_cdp, row.rmse_cdv, row.rmse_cdtot,
                row.peak_cdp_err_pct, row.steady_cdtot_err_pct)
            flush(stdout)
        end
        CSV.write(joinpath(out_root, "summary_dx$(dx)_coefh$(coefh).csv"), dx_rows)
        println()
    end

    csv_path = joinpath(out_root, "summary.csv")
    CSV.write(csv_path, all_rows)
    println("Saved summary to $csv_path")
end

main()
