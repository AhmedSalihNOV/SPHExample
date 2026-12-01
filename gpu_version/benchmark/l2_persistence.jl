# Paired warmed alternating A/B benchmark for CUDA L2 Cache Persistence / Access Policy Windows
# (CUDA Best Practices §10.2.2) across medium (50k-200k) and large (500k+) 3D SPH cases.
#
# Usage:
#   julia --project=gpu_version gpu_version/benchmark/l2_persistence.jl [--rounds 5] [--cases duckling,dambreak171k,dambreak517k] [--verify]

using SPHExampleGPU
using SPHExampleGPU.GPUL2Policy: L2AccessPolicy, l2_persistence_capabilities, activate_l2_set_aside!, restore_l2_set_aside!
using CUDA
using StaticArrays
using Printf
using Statistics
using TimerOutputs

include(joinpath(@__DIR__, "cases.jl"))

function print_l2_device_summary()
    dev = CUDA.device()
    cc = CUDA.capability(dev)
    sms = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    caps = l2_persistence_capabilities(dev)
    @printf("Device: %s (sm_%d%d, %d SMs, %.2f MiB L2, %.2f MiB max persisting L2, %.2f MiB max window, supported=%s)\n",
        CUDA.name(dev), cc.major, cc.minor, sms,
        caps.l2_bytes / 2^20, caps.max_persist_bytes / 2^20, caps.max_window_bytes / 2^20,
        string(caps.supported))
    flush(stdout)
    return caps
end

function dambreak_3d_517k(::Type{T}, save; dx = T(0.006)) where {T}
    Lx, Ly, Lz = 1.6, 0.67, 0.40
    Wx, Wy, Wz = 0.40, 0.67, 0.30
    nx = floor(Int, Lx / Float64(dx))
    ny = floor(Int, Ly / Float64(dx))
    nz = floor(Int, Lz / Float64(dx))
    nwx = floor(Int, Wx / Float64(dx))
    nwz = floor(Int, Wz / Float64(dx))
    wall_pts = SVector{3, T}[]
    fluid_pts = SVector{3, T}[]
    for ix in -1:(nx + 1), iy in -1:(ny + 1), iz in -1:nz
        is_wall = (iz <= 0) || (ix <= 0) || (ix >= nx) || (iy <= 0) || (iy >= ny)
        if is_wall
            if (iz <= 0 && ix >= -1 && ix <= nx + 1 && iy >= -1 && iy <= ny + 1) ||
               (iz > 0 && ((ix <= 0) || (ix >= nx) || (iy <= 0) || (iy >= ny)))
                push!(wall_pts, SVector{3, T}(ix * dx, iy * dx, iz * dx))
            end
        elseif ix >= 1 && ix <= nwx && iy >= 1 && iy <= ny - 1 && iz >= 1 && iz <= nwz
            push!(fluid_pts, SVector{3, T}(ix * dx, iy * dx, iz * dx))
        end
    end
    geom = [
        SPHGeometry{3, T}(wall_pts; Density = 1000, GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(fluid_pts; Density = 1000, GroupMarker = 2, Type = Fluid),
    ]
    consts = SimulationConstants{T}(dx = dx, c₀ = T(33.14), α = T(0.1), m₀ = T(1000) * dx^3, CFL = T(0.2))
    meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "DamBreak3D_517k", SaveLocation = save,
        SimulationTime = T(0.008), OutputTimes = T(0.008),
        VisualizeInParaview = false, OpenLogFile = false,
        ExportSingleVTKHDF = true, ExportGridCells = false,
    )
    return (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
              SimKernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(sqrt(3 * Float64(dx)^2))),
              SimViscosity = ArtificialViscosity(),
              SimDensityDiffusion = LinearDensityDiffusion(),
              SimTimeStepping = SymplecticTimeStepping(),
              ParticleNormalsPath = nothing)
end

function to_nolog(meta::SimulationMetaData{D, T, S, K, B, L}) where {D, T, S, K, B, L}
    return SimulationMetaData{D, T, S, K, B, NoLog}(
        SimulationName = meta.SimulationName,
        SaveLocation = meta.SaveLocation,
        OutputEach = meta.OutputEach,
        OutputTimes = meta.OutputTimes,
        SimulationTime = meta.SimulationTime,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = meta.ExportSingleVTKHDF,
        ExportGridCells = false,
        OutputVariables = copy(meta.OutputVariables),
        OpenLogFile = false,
        TimeSteppingMode = meta.TimeSteppingMode,
        GPUBoundaryForces = meta.GPUBoundaryForces,
        GPUAsyncOutput = true,
    )
end

function run_l2_case(build;
                     R::Int = 1,
                     Rx::Int = 4,
                     double_position::Bool = false,
                     pack_position::Bool = false,
                     sim_time = nothing,
                     l2_policy::Union{Nothing, L2AccessPolicy} = nothing,
                     warmup::Bool = false,
                     return_state::Bool = false)
    save = mktempdir()
    logger = nothing
    try
        kw = build(Float32, save)
        meta = to_nolog(kw.SimMetaData)
        if warmup
            meta.SimulationTime = Float32(1e-7)
            meta.OutputTimes = Float32(1e-7)
        elseif sim_time !== nothing
            meta.SimulationTime = Float32(sim_time)
            meta.OutputTimes = [Float32(sim_time)]
        end
        meta.GPUDoublePosition = double_position
        meta.GPUOriginShift = !double_position
        meta.GPUPackVelRho = true
        meta.GPUPackPosition = pack_position && !double_position
        meta.GPUPartitionedCellList = true
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUSphericalRowClip = (R >= 2)
        meta.GPUUseGraph = true
        meta.GPUAsyncOutput = true
        particles = AllocateDataStructures(kw.SimGeometry, meta)
        logger = SimulationLogger(save)
        CUDA.synchronize()
        res = redirect_stdout(devnull) do
            RunSimulation(; kw..., SimMetaData = meta, SimLogger = logger, SimParticles = particles,
                            SimL2Policy = l2_policy)
        end
        CUDA.synchronize()
        pos = nothing
        rho = nothing
        if return_state
            ord = sortperm(particles.ID)
            pos = copy(particles.Position[ord])
            rho = copy(particles.Density[ord])
        end
        return (; n = length(particles),
                  iters = meta.Iteration,
                  rebuilds = res.diagnostics.cell_list_rebuilds,
                  readbacks = res.diagnostics.step_state_readbacks,
                  graphs = res.diagnostics.captured_graphs,
                  graph_batches = res.configuration.execution.graph_batches,
                  direct_batches = res.configuration.execution.direct_batches,
                  capture_failures = res.configuration.execution.graph_capture_failures,
                  loop = loop_time(meta.HourGlass),
                  pos, rho)
    finally
        logger !== nothing && try close(logger.LoggerIo) catch end
        try rm(save; recursive = true, force = true) catch end
    end
end

function paired_ab_l2(label::String, build, base_kw::NamedTuple, policy::L2AccessPolicy; rounds::Int = 5)
    # Warm compilation and CUDA graphs outside timing
    run_l2_case(build; base_kw..., l2_policy = nothing, warmup = true)
    run_l2_case(build; base_kw..., l2_policy = policy, warmup = true)
    # One full warm run each + exact state/count verification
    wa = run_l2_case(build; base_kw..., l2_policy = nothing, return_state = true)
    wb = run_l2_case(build; base_kw..., l2_policy = policy, return_state = true)

    wa.iters == wb.iters || error("Step count mismatch for $label: A=$(wa.iters) vs B=$(wb.iters)")
    wa.rebuilds == wb.rebuilds || error("Rebuild count mismatch for $label: A=$(wa.rebuilds) vs B=$(wb.rebuilds)")
    wa.readbacks == wb.readbacks || error("Readback count mismatch for $label: A=$(wa.readbacks) vs B=$(wb.readbacks)")
    wb.capture_failures == 0 || error("CUDA graph capture failed for $label: failures=$(wb.capture_failures)")
    wb.direct_batches == 0 || error("Unexpected direct batches for $label: direct=$(wb.direct_batches)")
    max_dpos = maximum(i -> maximum(abs.(wa.pos[i] .- wb.pos[i])), eachindex(wa.pos))
    max_drho = maximum(abs.(wa.rho .- wb.rho))
    (max_dpos == 0 && max_drho == 0) ||
        @warn "Non-zero state diff for $label" max_dpos max_drho

    ta, tb = Float64[], Float64[]
    for r in 1:rounds
        if isodd(r)
            ra = run_l2_case(build; base_kw..., l2_policy = nothing)
            rb = run_l2_case(build; base_kw..., l2_policy = policy)
        else
            rb = run_l2_case(build; base_kw..., l2_policy = policy)
            ra = run_l2_case(build; base_kw..., l2_policy = nothing)
        end
        push!(ta, ra.loop)
        push!(tb, rb.loop)
        GC.gc(); CUDA.reclaim()
    end
    ratios = tb ./ ta
    med_a = median(ta)
    med_b = median(tb)
    med_r = median(ratios)
    q25 = quantile(ratios, 0.25)
    q75 = quantile(ratios, 0.75)
    @printf("%-44s | A=%.4fs B=%.4fs (%d st, %d rb, %d gr) | speedup=%.3fx med(B/A)=%.4f IQR=[%.4f, %.4f] dpos=%.1e drho=%.1e\n",
        label, med_a, med_b, wb.iters, wb.rebuilds, wb.graphs,
        med_a / med_b, med_r, q25, q75, Float64(max_dpos), Float64(max_drho))
    flush(stdout)
    return (; label, med_a, med_b, speedup = med_a / med_b, med_r, q25, q75, max_dpos, max_drho)
end

function verify_policies()
    println("=== Verification: Graph Capture + Bit-Exact Parity + Context Cleanup ===")
    c = only(select_cases(["Duckling3D_MDBC_dp0.01"]))
    CC = CUDA.CUDACore
    before = Ref{Csize_t}(0)
    CC.cuCtxGetLimit(before, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
    base_kw = (; R = 1, Rx = 4, sim_time = 0.005)
    ref = run_l2_case(c.build; base_kw..., l2_policy = nothing, return_state = true)
    for (name, pol) in [
        ("pairs(auto)",            L2AccessPolicy(target = :pairs)),
        ("pairs(auto,miss=STR)",   L2AccessPolicy(target = :pairs, miss_streaming = true)),
        ("vel_rho(auto)",          L2AccessPolicy(target = :vel_rho)),
        ("cell_start(auto)",       L2AccessPolicy(target = :cell_start)),
        ("outputs_streaming",      L2AccessPolicy(target = :outputs_streaming)),
    ]
        res = run_l2_case(c.build; base_kw..., l2_policy = pol, return_state = true)
        after = Ref{Csize_t}(0)
        CC.cuCtxGetLimit(after, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
        max_dpos = maximum(i -> maximum(abs.(ref.pos[i] .- res.pos[i])), eachindex(ref.pos))
        max_drho = maximum(abs.(ref.rho .- res.rho))
        @printf("  %-24s | iters=%d/%d rb=%d/%d gr=%d fail=%d | dpos=%.1e drho=%.1e | limit_restored=%s\n",
            name, res.iters, ref.iters, res.rebuilds, ref.rebuilds, res.graphs, res.capture_failures,
            Float64(max_dpos), Float64(max_drho), string(after[] == before[]))
        @assert res.iters == ref.iters && res.rebuilds == ref.rebuilds && res.capture_failures == 0
        @assert max_dpos == 0 && max_drho == 0 && after[] == before[]
    end
    println("Verification PASSED!\n")
    flush(stdout)
end

function run_suite(; rounds::Int = 5, selected::Vector{String} = String[])
    print_l2_device_summary()

    policies_full = [
        ("pairs (auto hitRatio, miss=NORM)",      L2AccessPolicy(target = :pairs, hit_ratio = 0.0, miss_streaming = false)),
        ("pairs (hitRatio=1.0, miss=NORM)",       L2AccessPolicy(target = :pairs, hit_ratio = 1.0, miss_streaming = false)),
        ("pairs (auto hitRatio, miss=STREAM)",    L2AccessPolicy(target = :pairs, hit_ratio = 0.0, miss_streaming = true)),
        ("pairs (half-auto hitRatio=0.25)",       L2AccessPolicy(target = :pairs, hit_ratio = 0.25, miss_streaming = false)),
        ("vel_rho (auto hitRatio, miss=NORM)",    L2AccessPolicy(target = :vel_rho, hit_ratio = 0.0, miss_streaming = false)),
        ("vel_rho (hitRatio=1.0, miss=NORM)",     L2AccessPolicy(target = :vel_rho, hit_ratio = 1.0, miss_streaming = false)),
        ("vel_rho (auto hitRatio, miss=STREAM)",  L2AccessPolicy(target = :vel_rho, hit_ratio = 0.0, miss_streaming = true)),
        ("cell_start (auto hitRatio, miss=NORM)", L2AccessPolicy(target = :cell_start, hit_ratio = 0.0, miss_streaming = false)),
        ("cell_start (auto hitRatio, miss=STR)",  L2AccessPolicy(target = :cell_start, hit_ratio = 0.0, miss_streaming = true)),
        ("outputs_streaming (AccRate STREAM)",    L2AccessPolicy(target = :outputs_streaming)),
    ]

    default_cases = [
        ("duckling_r1",      "Duckling3D_MDBC_dp0.01 (N=55k, R=1,Rx=4)",
         (T, s) -> duckling_3d_mdbc(T, s; dx = 0.01), (; R = 1, Rx = 4, double_position = false, sim_time = 0.03)),
        ("duckling_r2",      "Duckling3D_MDBC_dp0.01 (N=55k, R=2,Rx=4+SphClip)",
         (T, s) -> duckling_3d_mdbc(T, s; dx = 0.01), (; R = 2, Rx = 4, double_position = false, sim_time = 0.03)),
        ("dambreak171k_r1",  "DamBreak3D_dp0.0085 (N=171k, R=1,Rx=4)",
         (T, s) -> dambreak_3d(T, s; dx = 0.0085),    (; R = 1, Rx = 4, double_position = false, sim_time = 0.02)),
        ("dambreak171k_r2",  "DamBreak3D_dp0.0085 (N=171k, R=2,Rx=4+SphClip)",
         (T, s) -> dambreak_3d(T, s; dx = 0.0085),    (; R = 2, Rx = 4, double_position = false, sim_time = 0.02)),
        ("dambreak171k_poscell", "DamBreak3D_dp0.0085 (N=171k, PosCells, R=1,Rx=4)",
         (T, s) -> dambreak_3d(T, s; dx = 0.0085),    (; R = 1, Rx = 4, double_position = true,  sim_time = 0.02)),
        ("dambreak517k_r1",  "DamBreak3D_517k (N=517k, R=1,Rx=4)",
         (T, s) -> dambreak_3d_517k(T, s; dx = T(0.006)), (; R = 1, Rx = 4, double_position = false, sim_time = 0.008)),
        ("dambreak517k_r2",  "DamBreak3D_517k (N=517k, R=2,Rx=4+SphClip)",
         (T, s) -> dambreak_3d_517k(T, s; dx = T(0.006)), (; R = 2, Rx = 4, double_position = false, sim_time = 0.008)),
    ]
    desktop_cases = [
        ("dambreak1m_r1",    "DamBreak3D_1M (dx=0.0048, ~1.0M, R=1,Rx=4)",
         (T, s) -> dambreak_3d_517k(T, s; dx = T(0.0048)), (; R = 1, Rx = 4, double_position = false, sim_time = 0.005)),
        ("dambreak1m_r2",    "DamBreak3D_1M (dx=0.0048, ~1.0M, R=2,Rx=4+SphClip)",
         (T, s) -> dambreak_3d_517k(T, s; dx = T(0.0048)), (; R = 2, Rx = 4, double_position = false, sim_time = 0.005)),
        ("dambreak2m_r1",    "DamBreak3D_2M (dx=0.0038, ~2.0M, R=1,Rx=4)",
         (T, s) -> dambreak_3d_517k(T, s; dx = T(0.0038)), (; R = 1, Rx = 4, double_position = false, sim_time = 0.004)),
        ("dambreak2m_r2",    "DamBreak3D_2M (dx=0.0038, ~2.0M, R=2,Rx=4+SphClip)",
         (T, s) -> dambreak_3d_517k(T, s; dx = T(0.0038)), (; R = 2, Rx = 4, double_position = false, sim_time = 0.004)),
    ]
    all_cases = isempty(selected) ? default_cases : vcat(default_cases, desktop_cases)

    for (key, title, build, base_kw) in all_cases
        if !isempty(selected) && !any(s -> occursin(s, key), selected)
            continue
        end
        println("\n=== $title (rounds=$rounds) ===")
        for (label, pol) in policies_full
            paired_ab_l2(label, build, base_kw, pol; rounds)
        end
    end
end

function parse_int_arg(args, flag, default)
    i = findfirst(==(flag), args)
    i === nothing && return default
    return parse(Int, args[i + 1])
end

function parse_list_arg(args, flag)
    i = findfirst(==(flag), args)
    i === nothing && return String[]
    return String.(split(args[i + 1], ","))
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--verify" in ARGS
        print_l2_device_summary()
        verify_policies()
    else
        rounds = parse_int_arg(ARGS, "--rounds", 5)
        selected = parse_list_arg(ARGS, "--cases")
        run_suite(; rounds, selected)
    end
end
