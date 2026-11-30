module SparseBrickGridBenchmark

using SPHExampleGPU, CUDA, StaticArrays, LinearAlgebra, Printf, Statistics
using SPHExampleGPU.SimulationLoggerConfiguration: device_buffer_bytes

include(joinpath(@__DIR__, "cases.jl"))

find_bench_case(name) = only(filter(c -> c.name == name, BENCH_CASES))

function sparse_flume_3d(::Type{T}, save; dx = T(0.02), splash = true) where {T}
    # Shallow 3D water channel (4.0 m x 1.0 m x 0.24 m water inside a tall domain,
    # plus a high splash droplet at z = 2.4 m) -> ~10-15% bounding-box occupancy.
    nx = round(Int, 4.0 / Float64(dx))
    ny = round(Int, 1.0 / Float64(dx))
    nz_w = 8
    wall_pts = SVector{3, T}[]
    fluid_pts = SVector{3, T}[]
    for ix in 0:nx, iy in 0:ny
        push!(wall_pts, SVector{3, T}(ix * dx, iy * dx, zero(T)))
        push!(wall_pts, SVector{3, T}(ix * dx, iy * dx, -dx))
    end
    for ix in 2:(nx - 2), iy in 2:(ny - 2), iz in 1:nz_w
        push!(fluid_pts, SVector{3, T}(ix * dx, iy * dx, iz * dx))
    end
    if splash
        # Add a small 2x2x2 airborne splash droplet high above the flume.
        for sx in 0:1, sy in 0:1, sz in 0:1
            push!(fluid_pts, SVector{3, T}(T(2.0) + sx * dx, T(0.5) + sy * dx, T(2.4) + sz * dx))
        end
    end
    geom = [
        SPHGeometry{3, T}(wall_pts; Density = 1000, GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(fluid_pts; Density = 1000, GroupMarker = 2, Type = Fluid),
    ]
    consts = SimulationConstants{T}(dx = dx, c₀ = T(35), g = T(9.81), m₀ = T(1000) * dx^3)
    meta = SimulationMetaData{3, T}(
        SimulationName = "SparseFlume3D", SaveLocation = save,
        SimulationTime = 0.02, OutputTimes = 0.02,
        VisualizeInParaview = false, OpenLogFile = false,
        GPUUseGraph = true, GPUAsyncOutput = false)
    return (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
              SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
              SimViscosity = ArtificialViscosity(),
              SimDensityDiffusion = LinearDensityDiffusion(),
              SimTimeStepping = SymplecticTimeStepping(),
              ParticleNormalsPath = nothing)
end

function measure_grid_memory(build, ::Type{T}; R, Rx, sparse) where {T}
    return mktempdir() do save
        kw = build(T, save)
        meta = kw.SimMetaData
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUSparseGrid = sparse
        host = AllocateDataStructures(kw.SimGeometry, meta)
        gpu = upload_particles(host, meta)
        cl = CellListWorkspace{3, position_float_type(meta)}(length(host);
            reach = R, x_reach = Rx, max_cells = meta.GPUMaxCells,
            partitioned = meta.GPUPartitionedCellList, sparse)
        sup = GPUSupportArrays{3, T}(gpu, meta; kernel = kw.SimKernel)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kw.SimKernel.H⁻¹;
            support = sup, constants = kw.SimConstants, kernel = kw.SimKernel)
        CUDA.synchronize()
        cells_bytes = device_buffer_bytes(cl)
        total_bytes = device_buffer_bytes((gpu, sup, cl))
        dense_fine_cells = prod(Int64.(cl.grid.dims))
        active_cells = active_cell_count(cl)
        active_bricks = active_brick_count(cl)
        n_fluid = count(==(Fluid), host.Type)
        n_total = length(host)
        return (; n_total, n_fluid, dense_fine_cells, active_cells, active_bricks,
                  cells_mib = cells_bytes / 2.0^20, total_mib = total_bytes / 2.0^20)
    end
end

function run_timed(build, ::Type{T}, sim_time; R, Rx, sparse, sph_clip) where {T}
    return mktempdir() do save
        kw = build(T, save)
        meta = kw.SimMetaData
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUSparseGrid = sparse
        meta.GPUSphericalRowClip = sph_clip
        meta.GPUUseGraph = true
        meta.GPUAsyncOutput = false
        meta.SimulationTime = sim_time
        meta.OutputTimes = sim_time
        host = AllocateDataStructures(kw.SimGeometry, meta)
        logger = SimulationLogger(save)
        CUDA.synchronize()
        t0 = time_ns()
        res = try
            redirect_stdout(devnull) do
                RunSimulation(; kw..., SimParticles = host, SimLogger = logger)
            end
        finally
            close(logger.LoggerIo)
        end
        CUDA.synchronize()
        elapsed_s = (time_ns() - t0) * 1e-9
        ord = sortperm(host.ID)
        return (; elapsed_s, steps = meta.Iteration,
                  rebuilds = res.diagnostics.cell_list_rebuilds,
                  readbacks = res.diagnostics.step_state_readbacks,
                  graph_batches = res.configuration.execution.graph_batches,
                  pos = copy(host.Position[ord]),
                  rho = copy(host.Density[ord]))
    end
end

function benchmark_case(name, build, sim_time; rounds = 3)
    variants = [
        ("Dense R=1,Rx=4",          (R = 1, Rx = 4, sparse = false, sph_clip = false)),
        ("Dense R=2,Rx=4+SphClip",  (R = 2, Rx = 4, sparse = false, sph_clip = true)),
        ("Sparse R=2,Rx=4+SphClip", (R = 2, Rx = 4, sparse = true,  sph_clip = true)),
    ]
    println("\n=== $name (Float32, OriginShift=true, sim_time=$(sim_time)s, $rounds paired rounds) ===")

    mem = Dict{String, Any}()
    for (label, cfg) in variants
        GC.gc(); CUDA.reclaim()
        mem[label] = measure_grid_memory(build, Float32; R = cfg.R, Rx = cfg.Rx, sparse = cfg.sparse)
    end

    # Warmup every variant once
    for (label, cfg) in variants
        run_timed(build, Float32, min(sim_time, 0.005); cfg...)
        GC.gc(); CUDA.reclaim()
    end

    times = Dict(label => Float64[] for (label, _) in variants)
    last_res = Dict{String, Any}()
    for r in 1:rounds
        order = isodd(r) ? variants : reverse(variants)
        for (label, cfg) in order
            GC.gc(); CUDA.reclaim()
            res = run_timed(build, Float32, sim_time; cfg...)
            push!(times[label], res.elapsed_s)
            last_res[label] = res
        end
    end

    m0 = mem["Dense R=1,Rx=4"]
    @printf("Particles: %d total (%d fluid, %d boundary)\n", m0.n_total, m0.n_fluid, m0.n_total - m0.n_fluid)
    @printf("%-26s %10s %10s %10s %11s %11s %8s %7s %7s\n",
        "Variant", "Med (s)", "Speedup", "Cell MiB", "Total MiB", "ActiveCells", "Bricks", "Steps", "Reblds")
    base_t = median(times["Dense R=1,Rx=4"])
    for (label, _) in variants
        mt = median(times[label])
        m = mem[label]
        r = last_res[label]
        @printf("%-26s %10.4f %9.2fx %10.2f %11.2f %11d %8d %7d %7d\n",
            label, mt, base_t / mt, m.cells_mib, m.total_mib, m.active_cells, m.active_bricks, r.steps, r.rebuilds)
    end

    r_dense2 = last_res["Dense R=2,Rx=4+SphClip"]
    r_sparse2 = last_res["Sparse R=2,Rx=4+SphClip"]
    max_dpos = maximum(norm.(r_sparse2.pos .- r_dense2.pos))
    max_drho = maximum(abs.(r_sparse2.rho .- r_dense2.rho))
    @printf("Parity (Sparse vs Dense R=2,Rx=4): max |dx| = %.3e m, max |drho| = %.3e kg/m^3\n", max_dpos, max_drho)
end

function main()
    println("Device: ", CUDA.name(CUDA.device()))
    println("Measuring warmed, alternating whole-solver elapsed time and alias-aware live GPU buffer bytes.")
    benchmark_case("DamBreak3D_dp0.02 (17k, compact)", find_bench_case("DamBreak3D_dp0.02").build, 0.10; rounds = 3)
    benchmark_case("Duckling3D_MDBC_dp0.01 (55k, sparse mDBC)", find_bench_case("Duckling3D_MDBC_dp0.01").build, 0.05; rounds = 3)
    benchmark_case("DamBreak3D_dp0.0085 (171k, compact)", find_bench_case("DamBreak3D_dp0.0085").build, 0.04; rounds = 3)
    benchmark_case("SparseFlume3D_splash (95k, 4x1x2.4m splash)", (T, s) -> sparse_flume_3d(T, s; dx = T(0.02), splash = true), 0.02; rounds = 3)
    benchmark_case("LargeSparseFlume3D_splash (250k, 8x2x5m splash)",
        (T, s) -> begin
            dx = T(0.02); nx = 400; ny = 100; nz_w = 5
            wall_pts = SVector{3, T}[SVector{3, T}(ix * dx, iy * dx, zero(T)) for ix in 0:nx for iy in 0:ny]
            fluid_pts = SVector{3, T}[SVector{3, T}(ix * dx, iy * dx, iz * dx) for ix in 2:(nx - 2) for iy in 2:(ny - 2) for iz in 1:nz_w]
            for sx in 0:1, sy in 0:1, sz in 0:1
                push!(fluid_pts, SVector{3, T}(T(4.0) + sx * dx, T(1.0) + sy * dx, T(5.0) + sz * dx))
            end
            geom = [
                SPHGeometry{3, T}(wall_pts; Density = 1000, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, T}(fluid_pts; Density = 1000, GroupMarker = 2, Type = Fluid),
            ]
            consts = SimulationConstants{T}(dx = dx, c₀ = T(35), g = T(9.81), m₀ = T(1000) * dx^3)
            meta = SimulationMetaData{3, T}(
                SimulationName = "LargeSparseFlume3D", SaveLocation = s,
                SimulationTime = 0.015, OutputTimes = 0.015,
                VisualizeInParaview = false, OpenLogFile = false,
                GPUUseGraph = true, GPUAsyncOutput = false)
            (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
               SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
               SimViscosity = ArtificialViscosity(),
               SimDensityDiffusion = LinearDensityDiffusion(),
               SimTimeStepping = SymplecticTimeStepping(),
               ParticleNormalsPath = nothing)
        end, 0.015; rounds = 3)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    SparseBrickGridBenchmark.main()
end
