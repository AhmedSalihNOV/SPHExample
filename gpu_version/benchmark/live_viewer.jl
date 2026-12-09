# Paired warmed alternating A/B benchmark measuring end-to-end solver overhead
# of LiveViewer (with an actively connected WebGPU browser client rendering
# live frames) versus baseline RunSimulation (SimLiveViewer = nothing).
#
# Run from the repository root:
#     julia --project=gpu_version -t 1,1 gpu_version/benchmark/live_viewer.jl
using SPHExampleGPU
using CUDA
using Printf
using Statistics
using StaticArrays

function _build_still_wedge_2d(save_dir::String; sim_time::Float64 = 4.0)
    dx = Float32(0.02)
    consts = SimulationConstants{Float32}(dx = dx, c₀ = Float32(42.48576250492629), δᵩ = Float32(0.1), CFL = Float32(0.5))
    bound = SPHGeometry{2, Float32}(CSVFile = "./input/still_wedge/StillWedge_Dp0.02_Bound.csv", GroupMarker = 1, Type = Fixed)
    fluid = SPHGeometry{2, Float32}(CSVFile = "./input/still_wedge/StillWedge_Dp0.02_Fluid.csv", GroupMarker = 2, Type = Fluid)
    geom = [bound, fluid]
    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "BenchStillWedge2D",
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = 0.01,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPURadialInteractions = true,
        GPUFuseCorrector = true,
        GPUBoundaryForces = false,
        GPUXCellSubdivision = 4,
        GPUOutputQueueBytes = 8 * 1024^2,
    )
    kernel = SPHKernelInstance{2, Float32}(WendlandC2(); dx = dx)
    return (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kernel,
              SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
              SimTimeStepping = SymplecticTimeStepping())
end

function _build_dambreak_3d(save_dir::String; sim_time::Float64 = 0.30)
    dx = 0.0085
    consts = SimulationConstants{Float32}(3; dx = dx, c₀ = 33.14, CFL = 0.2)
    bound = SPHGeometry{3, Float32}(CSVFile = "./input/dam_break_3d/DamBreak3d_Dp$(dx)_Bound.csv", GroupMarker = 1, Type = Fixed)
    fluid = SPHGeometry{3, Float32}(CSVFile = "./input/dam_break_3d/DamBreak3d_Dp$(dx)_Fluid.csv", GroupMarker = 2, Type = Fluid)
    geom = [bound, fluid]
    meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "BenchDamBreak3D",
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = 0.01,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPULanesPerParticle = 1,
        GPUDoublePosition = false,
    )
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(1 * sqrt(3 * dx^2)))
    return (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kernel,
              SimViscosity = ArtificialViscosity(α = 0.1), SimDensityDiffusion = LinearDensityDiffusion(),
              SimTimeStepping = SymplecticTimeStepping())
end

function _run_once(builder, viewer)
    save_dir = mktempdir()
    kw = builder(save_dir)
    particles = AllocateDataStructures(kw.SimGeometry, kw.SimMetaData)
    logger = SimulationLogger(save_dir)
    CUDA.synchronize()
    t0 = time_ns()
    res = redirect_stdout(devnull) do
        RunSimulation(; kw..., SimLogger = logger, SimParticles = particles, SimLiveViewer = viewer)
    end
    CUDA.synchronize()
    wall_ms = (time_ns() - t0) / 1e6
    isopen(logger.LoggerIo) && close(logger.LoggerIo)
    rm(save_dir; force = true, recursive = true)
    return (; wall_ms, solver_ms = res.performance.wall_time_seconds * 1e3,
              steps = res.performance.steps, rebuilds = res.diagnostics.cell_list_rebuilds,
              readbacks = res.diagnostics.step_state_readbacks,
              frames = res.diagnostics.output_frames,
              max_pos = maximum(p -> maximum(abs, p), particles.Position))
end

function run_benchmark(;
    port::Int = parse(Int, get(ENV, "SPH_BENCH_PORT", "8095")),
    wait_client::Float64 = parse(Float64, get(ENV, "SPH_BENCH_WAIT", "0")),
    rounds::Int = parse(Int, get(ENV, "SPH_BENCH_ROUNDS", "5")),
)
    viewer = LiveViewer(; port = port, open_browser = false, keep_alive = true, max_fps = 20.0, title = "A/B Benchmark")
    println("BENCH_VIEWER_READY ", live_viewer_url(viewer))
    flush(stdout)

    if wait_client > 0
        t0 = time()
        while live_viewer_stats(viewer).connected_clients == 0 && (time() - t0) < wait_client
            sleep(0.1)
        end
    end
    println("Connected WebGPU browser clients: ", live_viewer_stats(viewer).connected_clients)
    println("CUDA device: ", CUDA.name(CUDA.device()))
    flush(stdout)

    cases = [
        ("StillWedge2D (N=3,027, 401 frames)", dir -> _build_still_wedge_2d(dir; sim_time = 4.0)),
        ("DamBreak3D (N=171,496, 31 frames)",  dir -> _build_dambreak_3d(dir; sim_time = 0.30)),
    ]

    for (label, builder) in cases
        println("\n=== ", label, " ===")
        # Warmup both variants (compile kernels & CUDA graphs)
        _run_once(builder, nothing)
        _run_once(builder, viewer)

        base_ms = Float64[]
        live_ms = Float64[]
        base_solver = Float64[]
        live_solver = Float64[]

        for r in 1:rounds
            if isodd(r)
                rb = _run_once(builder, nothing)
                rl = _run_once(builder, viewer)
            else
                rl = _run_once(builder, viewer)
                rb = _run_once(builder, nothing)
            end
            @assert rb.steps == rl.steps "Step count mismatch: $(rb.steps) vs $(rl.steps)"
            @assert rb.rebuilds == rl.rebuilds "Rebuild count mismatch: $(rb.rebuilds) vs $(rl.rebuilds)"
            @assert rb.readbacks == rl.readbacks "Readback count mismatch"
            @assert rb.max_pos == rl.max_pos "Particle state mismatch: $(rb.max_pos) vs $(rl.max_pos)"

            push!(base_ms, rb.wall_ms)
            push!(live_ms, rl.wall_ms)
            push!(base_solver, rb.solver_ms)
            push!(live_solver, rl.solver_ms)
            @printf("  Round %d (%s): baseline=%.2f ms, live=%.2f ms, delta=%+.2f%% (steps=%d, rebuilds=%d, frames=%d)\n",
                r, isodd(r) ? "A->B" : "B->A", rb.solver_ms, rl.solver_ms,
                100.0 * (rl.solver_ms - rb.solver_ms) / rb.solver_ms,
                rb.steps, rb.rebuilds, rb.frames)
            flush(stdout)
        end

        med_b = median(base_solver)
        med_l = median(live_solver)
        pct = 100.0 * (med_l - med_b) / med_b
        st = live_viewer_stats(viewer)
        @printf("  MEDIAN solver time: baseline=%.2f ms vs live=%.2f ms (delta=%+.2f%%) | clients=%d, published=%d, broadcast=%d, skipped=%d\n",
            med_b, med_l, pct, st.connected_clients, st.frames_published, st.frames_broadcast, st.frames_dropped)
        flush(stdout)
    end

    close(viewer)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmark()
end
