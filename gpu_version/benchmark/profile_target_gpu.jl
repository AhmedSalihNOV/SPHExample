# Desktop / high-L2 GPU heuristic tuning sweep and Nsight Compute (`ncu`) driver.
#
# Usage:
#   1. Paired warmed alternating A/B heuristic sweep (for example on RTX 5080 / sm_120):
#        julia --project=gpu_version gpu_version/benchmark/profile_target_gpu.jl --sweep [--rounds 5]
#
#   2. Targeted Nsight Compute profiling pass (warms JIT + CUDA graphs outside profiling,
#      then enables CUDA profiler only across a short steady-state step window):
#        ncu --profile-from-start off --set full --target-processes all -o target_gpu_profile ^
#            julia --project=gpu_version gpu_version/benchmark/profile_target_gpu.jl --ncu-profile ^
#            [--case dambreak3d|duckling3d] [--pack-position] [--r2] [--sparse] [--lanes 2] [--threads 128]
#
#   On Linux/macOS replace `^` with `\`. Inspect `target_gpu_profile.ncu-rep` in Nsight Compute UI
#   or summarize with `ncu --import target_gpu_profile.ncu-rep --page details`.

using SPHExampleGPU
using CUDA
using Printf
using Statistics
using TimerOutputs

include(joinpath(@__DIR__, "cases.jl"))

function print_device_summary()
    dev = CUDA.device()
    cc = CUDA.capability(dev)
    l2 = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
    sms = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    vram = CUDA.totalmem(dev)
    @printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2, %.2f GiB VRAM)\n",
        CUDA.name(dev), cc.major, cc.minor, sms, l2 / 2^20, vram / 2^30)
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

function run_configured(case::BenchCase;
                        pack_position::Bool = false,
                        R::Int = 1,
                        Rx::Int = 4,
                        sparse::Bool = false,
                        lanes::Int = 0,
                        threads::Int = 128,
                        short_row_bit_walk::Bool = false,
                        cache_fields::Bool = false,
                        sim_time = nothing,
                        warmup::Bool = false)
    save = mktempdir()
    logger = nothing
    try
        kw = case.build(Float32, save)
        meta = to_nolog(kw.SimMetaData)
        if warmup
            meta.SimulationTime = Float32(1e-7)
            meta.OutputTimes = Float32(1e-7)
        elseif sim_time !== nothing
            meta.SimulationTime = Float32(sim_time)
            meta.OutputTimes = [Float32(sim_time)]
        end
        meta.GPUDoublePosition = false
        meta.GPUOriginShift = true
        meta.GPUPackVelRho = true
        meta.GPUPackPosition = pack_position
        meta.GPUPartitionedCellList = true
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUSphericalRowClip = (R >= 2)
        meta.GPUSparseGrid = sparse
        meta.GPULanesPerParticle = lanes
        meta.GPUInteractionThreads = threads
        meta.GPUShortRowBitWalk = short_row_bit_walk
        meta.GPUCacheInteractionFields = cache_fields
        meta.GPUAsyncOutput = true
        particles = AllocateDataStructures(kw.SimGeometry, meta)
        logger = SimulationLogger(save)
        res = redirect_stdout(devnull) do
            RunSimulation(; kw..., SimMetaData = meta, SimLogger = logger, SimParticles = particles)
        end
        return (; n = length(particles),
                  iters = meta.Iteration,
                  rebuilds = res.diagnostics.cell_list_rebuilds,
                  readbacks = res.diagnostics.step_state_readbacks,
                  loop = loop_time(meta.HourGlass),
                  eff = res.configuration.effective)
    finally
        logger !== nothing && try close(logger.LoggerIo) catch end
        try rm(save; recursive = true, force = true) catch end
    end
end

function paired_ab(label::String, case::BenchCase, cfg_a::NamedTuple, cfg_b::NamedTuple; rounds::Int = 5)
    run_configured(case; cfg_a..., warmup = true)
    run_configured(case; cfg_b..., warmup = true)
    wa = run_configured(case; cfg_a...)
    wb = run_configured(case; cfg_b...)
    ta, tb = Float64[], Float64[]
    for r in 1:rounds
        if isodd(r)
            ra = run_configured(case; cfg_a...)
            rb = run_configured(case; cfg_b...)
        else
            rb = run_configured(case; cfg_b...)
            ra = run_configured(case; cfg_a...)
        end
        push!(ta, ra.loop)
        push!(tb, rb.loop)
        GC.gc(); CUDA.reclaim()
    end
    ratios = tb ./ ta
    @printf("%-46s | A=%.4fs (%d st, %d rb) | B=%.4fs (%d st, %d rb) | speedup=%.3fx med(B/A)=%.4f IQR=[%.4f, %.4f]\n",
        label, median(ta), wa.iters, wa.rebuilds, median(tb), wb.iters, wb.rebuilds,
        median(ta) / median(tb), median(ratios), quantile(ratios, 0.25), quantile(ratios, 0.75))
    flush(stdout)
end

function run_sweep(; rounds::Int = 5)
    print_device_summary()
    base = (; pack_position = false, R = 1, Rx = 4, sparse = false, lanes = 0, threads = 128,
              short_row_bit_walk = false, cache_fields = false)
    for cname in ("DamBreak3D_dp0.0085", "Duckling3D_MDBC_dp0.01")
        c = only(select_cases([cname]))
        println("\n=== Heuristic Sweep: $(c.name) (rounds=$rounds) ===")
        paired_ab("Pos4 (GPUPackPosition=true) @ R=1,Rx=4", c, base, merge(base, (; pack_position = true)); rounds)
        r2 = merge(base, (; R = 2, Rx = 4))
        paired_ab("R=2,Rx=4+SphClip vs R=1,Rx=4", c, base, r2; rounds)
        paired_ab("Pos4 @ R=2,Rx=4+SphClip", c, r2, merge(r2, (; pack_position = true)); rounds)
        paired_ab("GPUSparseGrid @ R=2,Rx=4+SphClip", c, r2, merge(r2, (; sparse = true)); rounds)
        paired_ab("GPULanesPerParticle=1 vs auto", c, base, merge(base, (; lanes = 1)); rounds)
        paired_ab("GPULanesPerParticle=4 vs auto", c, base, merge(base, (; lanes = 4)); rounds)
        paired_ab("GPUInteractionThreads=256 vs 128", c, base, merge(base, (; threads = 256)); rounds)
        paired_ab("GPUShortRowBitWalk=true vs false", c, base, merge(base, (; short_row_bit_walk = true)); rounds)
        paired_ab("GPUCacheInteractionFields=true vs false", c, base, merge(base, (; cache_fields = true)); rounds)
    end
end

function run_ncu_profile(; case_key::String = "dambreak3d",
                         pack_position::Bool = false,
                         R::Int = 1,
                         Rx::Int = 4,
                         sparse::Bool = false,
                         lanes::Int = 0,
                         threads::Int = 128)
    print_device_summary()
    cname = lowercase(case_key) == "duckling3d" ? "Duckling3D_MDBC_dp0.01" : "DamBreak3D_dp0.0085"
    c = only(select_cases([cname]))
    @printf("NCU profile target: %s | pack_position=%s R=%d Rx=%d sparse=%s lanes=%d threads=%d\n",
        c.name, string(pack_position), R, Rx, string(sparse), lanes, threads)
    # Warm compilation and allocator outside CUDA profiler range.
    run_configured(c; pack_position, R, Rx, sparse, lanes, threads, warmup = true)
    CUDA.synchronize()

    save = mktempdir()
    logger = nothing
    try
        kw = c.build(Float32, save)
        meta = to_nolog(kw.SimMetaData)
        meta.SimulationTime = Float32(0.0006)
        meta.OutputTimes = [Float32(0.0006)]
        meta.GPUDoublePosition = false
        meta.GPUOriginShift = true
        meta.GPUPackVelRho = true
        meta.GPUPackPosition = pack_position
        meta.GPUPartitionedCellList = true
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUSphericalRowClip = (R >= 2)
        meta.GPUSparseGrid = sparse
        meta.GPULanesPerParticle = lanes
        meta.GPUInteractionThreads = threads
        meta.GPUUseGraph = false # Direct launches expose per-kernel Nsight Compute metrics cleanly.
        meta.GPUAsyncOutput = false
        particles = AllocateDataStructures(kw.SimGeometry, meta)
        logger = SimulationLogger(save)

        CUDA.synchronize()
        res = CUDA.@profile external=true begin
            redirect_stdout(devnull) do
                RunSimulation(; kw..., SimMetaData = meta, SimLogger = logger, SimParticles = particles)
            end
        end
        CUDA.synchronize()
        @printf("Profiled %d steps (%d rebuilds) on N=%d particles in %.4fs.\n",
            meta.Iteration, res.diagnostics.cell_list_rebuilds, length(particles), loop_time(meta.HourGlass))
    finally
        logger !== nothing && try close(logger.LoggerIo) catch end
        try rm(save; recursive = true, force = true) catch end
    end
end

function parse_int_arg(args, flag, default)
    i = findfirst(==(flag), args)
    i === nothing && return default
    return parse(Int, args[i + 1])
end

function parse_str_arg(args, flag, default)
    i = findfirst(==(flag), args)
    i === nothing && return default
    return args[i + 1]
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--ncu-profile" in ARGS
        r2 = "--r2" in ARGS
        run_ncu_profile(
            case_key = parse_str_arg(ARGS, "--case", "dambreak3d"),
            pack_position = "--pack-position" in ARGS,
            R = r2 ? 2 : 1,
            Rx = 4,
            sparse = "--sparse" in ARGS,
            lanes = parse_int_arg(ARGS, "--lanes", 0),
            threads = parse_int_arg(ARGS, "--threads", 128),
        )
    else
        run_sweep(rounds = parse_int_arg(ARGS, "--rounds", 5))
    end
end
