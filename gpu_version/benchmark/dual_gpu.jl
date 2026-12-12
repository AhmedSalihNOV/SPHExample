# Paired Single-GPU vs Dual-GPU benchmark and link-bandwidth diagnostic.
#
# Run on a Dual-GPU PC (e.g. Dual RTX 5080):
#     julia --project=gpu_version gpu_version/benchmark/dual_gpu.jl
#
# Optional arguments:
#     --dx=0.0085,0.005      particle spacings for synthetic 3D DamBreak scaling
#     --simtime=0.05         physical simulation time per timed run
#     --rounds=3             paired alternating A/B rounds
#     --devices=0,1          explicit 0-based CUDA device pair (use 0,0 on 1-GPU machines)
#     --no-overlap           also compare overlap_communication=false vs true
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra
using Printf
using TimerOutputs

include(joinpath(@__DIR__, "..", "example", "DualGPUDamBreak3D.jl"))

function _parse_args(args)
    dxs = [0.015, 0.0085]
    simtime = 0.04
    rounds = 3
    devices = nothing
    compare_overlap = false
    for a in args
        if startswith(a, "--dx=")
            dxs = [parse(Float64, strip(s)) for s in split(a[6:end], ",") if !isempty(strip(s))]
        elseif startswith(a, "--simtime=")
            simtime = parse(Float64, a[11:end])
        elseif startswith(a, "--rounds=")
            rounds = parse(Int, a[10:end])
        elseif startswith(a, "--devices=")
            parts = split(a[11:end], ",")
            devices = (parse(Int, strip(parts[1])), parse(Int, strip(parts[2])))
        elseif a == "--compare-overlap"
            compare_overlap = true
        end
    end
    return (; dxs, simtime, rounds, devices, compare_overlap)
end

function _bench_run(dx::Float64, simtime::Float64, sim_dual)
    save = mktempdir()
    T = Float32
    consts = SimulationConstants{T}(dx = dx, c₀ = 33.14, δᵩ = 0.1, CFL = 0.2, m₀ = 1000 * dx^3)
    kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(sqrt(3 * dx^2)))
    geom = build_3d_dambreak_geometry(T, dx, consts)
    meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "BenchDual3D",
        SaveLocation = save,
        SimulationTime = simtime,
        OutputTimes = simtime,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPURadialInteractions = true,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
        GPUUseGraph = true,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPUSphericalRowClip = true,
        GPUPackVelRho = true,
    )
    particles = AllocateDataStructures(geom, meta)
    logger = SimulationLogger(save)
    res = try
        RunSimulation(
            SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
            SimKernel = kernel, SimLogger = logger, SimParticles = particles,
            SimViscosity = ArtificialViscosity(α = 0.1),
            SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(),
            SimDualGPU = sim_dual,
        )
    finally
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        rm(save; recursive = true, force = true)
    end
    hg = res.performance.phase_timings
    loop_key = haskey(hg.inner_timers, "00 Dual-GPU SimulationLoop") ? "00 Dual-GPU SimulationLoop" : "00 SimulationLoop"
    loop_s = haskey(hg.inner_timers, loop_key) ? TimerOutputs.time(hg[loop_key]) / 1e9 : res.performance.wall_time_seconds
    return (; res, loop_s)
end

function main()
    opts = _parse_args(ARGS)
    info = dual_gpu_devices()
    println("=== SPHExampleGPU Dual-GPU Benchmark ===")
    println("Detected $(info.count) CUDA device(s):")
    for d in info.devices
        @printf("  GPU %d: %s (sm_%d%d, %.2f GiB VRAM)\n",
            d.index, d.name, d.capability.major, d.capability.minor, d.total_memory_bytes / 1024^3)
    end
    devices = opts.devices === nothing ? (info.count >= 2 ? (0, 1) : (0, 0)) : opts.devices
    if devices[1] == devices[2]
        println("Note: running virtual dual-partition mode devices=$(devices) (single physical GPU).")
    end

    println("\n--- Link Bandwidth Probe (16 MiB bidirectional) ---")
    link = benchmark_dual_gpu_link(; devices, bytes = 16 * 1024^2, rounds = 5)
    @printf("  Devices: %s | peer_access=%s | recommended=%s\n",
        string(link.devices), string(link.peer_access), string(link.recommended_mode))
    @printf("  Bidirectional P2P/D2D:      %7.2f GB/s\n", link.bidirectional_p2p_gb_s)
    @printf("  Bidirectional Host-Staged:  %7.2f GB/s\n", link.bidirectional_host_staged_gb_s)

    for dx in opts.dxs
        println("\n--- 3D DamBreak dx=$(dx), simtime=$(opts.simtime)s ---")
        dual_cfg = DualGPUConfig(; devices, transfer_mode = :auto, overlap_communication = true, rebalance_every = 8)
        # Warmup both variants before alternating paired timings.
        w1 = _bench_run(dx, min(opts.simtime, 0.005), nothing)
        w2 = _bench_run(dx, min(opts.simtime, 0.005), dual_cfg)
        npts = w1.res.diagnostics.particle_count
        p1 = w1.res.final_state.particles[sortperm(w1.res.final_state.particles.ID)]
        p2 = w2.res.final_state.particles[sortperm(w2.res.final_state.particles.ID)]
        pos_err = maximum(norm.(p1.Position .- p2.Position))
        rho_err = maximum(abs.(p1.Density .- p2.Density))
        @printf("  Particles: %d | Warmup parity: max|Δx|=%.2e, max|Δρ|=%.2e\n", npts, pos_err, rho_err)

        t_single = Float64[]
        t_dual = Float64[]
        last_dual = nothing
        last_single = nothing
        for round in 1:opts.rounds
            if isodd(round)
                r1 = _bench_run(dx, opts.simtime, nothing)
                r2 = _bench_run(dx, opts.simtime, dual_cfg)
            else
                r2 = _bench_run(dx, opts.simtime, dual_cfg)
                r1 = _bench_run(dx, opts.simtime, nothing)
            end
            push!(t_single, r1.loop_s)
            push!(t_dual, r2.loop_s)
            last_single = r1.res
            last_dual = r2.res
        end
        sort!(t_single); sort!(t_dual)
        med_s = t_single[cld(length(t_single), 2)]
        med_d = t_dual[cld(length(t_dual), 2)]
        speedup = med_s / med_d
        dg = last_dual.diagnostics.dual_gpu
        @printf("  Single-GPU median loop: %8.3f s (%d steps, %.3f ms/step)\n",
            med_s, last_single.performance.steps, 1e3 * med_s / max(1, last_single.performance.steps))
        @printf("  Dual-GPU   median loop: %8.3f s (%d steps, %.3f ms/step) | speedup = %.2fx\n",
            med_d, last_dual.performance.steps, 1e3 * med_d / max(1, last_dual.performance.steps), speedup)
        @printf("  Mode=%s | fuse=(P:%s,C:%s) graph=%s (batches=%d, readbacks=%d) | owned=%s | halo=%s | migrated=%d | rebalances=%d\n",
            string(dg.transfer_mode),
            string(last_dual.configuration.effective.fuse_predictor),
            string(last_dual.configuration.effective.fuse_corrector),
            string(last_dual.configuration.effective.use_graph),
            last_dual.configuration.execution.graph_batches,
            last_dual.diagnostics.step_state_readbacks,
            string(dg.final_owned_counts), string(dg.final_halo_counts),
            dg.total_migrated_particles, dg.rebalances)
        @printf("  Halo traffic=%.2f MiB (%d exchanges) | VRAM/GPU=(%.1f, %.1f) MiB | Host staging=%.2f MiB\n",
            dg.total_halo_bytes / 1024^2, dg.halo_exchanges,
            dg.device_memory_bytes[1] / 1024^2, dg.device_memory_bytes[2] / 1024^2,
            dg.host_staging_bytes / 1024^2)

        if opts.compare_overlap
            dual_no_ov = DualGPUConfig(; devices, transfer_mode = :auto, overlap_communication = false, rebalance_every = 8)
            _bench_run(dx, min(opts.simtime, 0.005), dual_no_ov)
            r_no = _bench_run(dx, opts.simtime, dual_no_ov)
            @printf("  Dual-GPU (overlap=false): %8.3f s (overlap gain = %.2fx)\n", r_no.loop_s, r_no.loop_s / med_d)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
