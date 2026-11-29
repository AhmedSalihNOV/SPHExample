module PartitionedCellListTests

using Test, SPHExampleGPU, CUDA, StaticArrays, LinearAlgebra

const G = SPHExampleGPU.GPUCellGrid
const K = SPHExampleGPU.GPUKernels
const DRIVER = SPHExampleGPU.SPHCellList

@testset "partitioned cell-list workspace and unique_cells_host" begin
    grid = CellGrid{2}((Int32(0), Int32(0)), (Int32(4), Int32(4)), Int32(16))
    for sample in (
        Int32[],
        Int32[3],
        Int32[1, 1, 4, 9, 9],
        Int32[2, 5, 5, 10, 1, 5, 7, 10],         # overlapping two-run merge with duplicates
        Int32[6, 7, 8, 1, 2, 3],                 # disjoint two-run (second run strictly smaller)
        Int32[1, 3, 5, 5, 2, 2, 2],              # duplicate-heavy second run ending before first run's tail
        Int32[2, 4, 1, 6, 3, 8],                 # 3 runs (descent during merge -> fallback)
        Int32[1, 2, 1, 5, 9, 4],                 # 3 runs (descent in second-run tail -> fallback)
    )
        @test unique_cells_host(grid, sample) == unique_cells_host(grid, sort(sample))
    end

    # pair_cell reuses PosCell.cell / PeriodicCellPoint.cell.cell without reading CellID
    pc = G.PosCell{3, Float32}(SVector(0.0f0, 0.0f0, 0.0f0), Int32(7))
    dummy_ids = Int32[99]
    @test K.pair_cell(pc, dummy_ids, Int32(1)) == Int32(7)
    pcp = K.PeriodicCellPoint(SVector(0.0, 0.0, 0.0), pc, grid, (Int32(1), Int32(2)))
    @test K.pair_cell(pcp, dummy_ids, Int32(1)) == Int32(7)
    @test K.pair_cell(SVector(0.0f0, 0.0f0, 0.0f0), dummy_ids, Int32(1)) == Int32(99)

    if CUDA.functional()
        for D in (2, 3), T in (Float32, Float64), (nf, nw) in ((0, 8), (8, 0), (13, 9))
            n = nf + nw
            V = SVector{D, T}
            pos = [V(ntuple(d -> T(0.02 * ((i * (d + 2)) % 11)), D)) for i in 1:n]
            types = vcat(fill(Fluid, nf), fill(Fixed, nw))
            # Shuffle input order so fluid and wall particles are interleaved
            order = collect(n:-1:1)
            pos = pos[order]
            types = types[order]
            geometry = SPHGeometry{D, T}[]
            nf > 0 && push!(geometry, SPHGeometry{D, T}(pos[types .== Fluid]; Density = T(1000), GroupMarker = 1, Type = Fluid))
            nw > 0 && push!(geometry, SPHGeometry{D, T}(pos[types .!= Fluid]; Density = T(1000), GroupMarker = 2, Type = Fixed))
            meta = SimulationMetaData{D, T}(SimulationName = "PartWS", SaveLocation = tempdir(),
                VisualizeInParaview = false, OpenLogFile = false)
            host = AllocateDataStructures(geometry, meta)
            gpu = upload_particles(host, meta)
            cl = CellListWorkspace{D, T}(length(gpu); reach = 1, x_reach = 4, partitioned = true)
            grid_out = DRIVER.rebuild_cell_list!(gpu, cl, T(25))
            CUDA.synchronize()

            nc = Int(grid_out.ncells)
            fs = Array(view(cl.CellStart, 1:(nc + 1)))
            ws = Array(view(cl.WallCellStart, 1:(nc + 1)))
            nf_dev = Int(only(Array(cl.n_fluid_dev)))
            out_types = Array(gpu.Type)
            out_cid = Array(gpu.CellID)

            @test nf_dev == nf
            @test fs[1] == 0
            @test fs[end] == nf
            @test ws[1] == nf
            @test ws[end] == n
            @test all(==(Fluid), out_types[1:nf])
            @test all(!=(Fluid), out_types[(nf + 1):n])
            @test issorted(out_cid[1:nf])
            @test issorted(out_cid[(nf + 1):n])
            for c in 1:nc
                for j in (fs[c] + 1):fs[c + 1]
                    @test out_cid[j] == c
                end
                for j in (ws[c] + 1):ws[c + 1]
                    @test out_cid[j] == c
                end
            end

            # Capacity growth keeps WallCellStart and WallCounts consistent
            old_gen = cl.generation
            G.ensure_capacity!(cl, length(cl.Counts) + 500)
            @test cl.generation == old_gen + 1
            @test length(cl.WallCellStart) == length(cl.CellStart)
            @test length(cl.WallCounts) == length(cl.Counts)
        end
    end
end

if CUDA.functional()
    function build_tank_case(::Type{T}, D, B, save; moving = false, floating = false,
                             boundary_forces = true, cache = false, radial = false,
                             double_position = (T === Float32), fuse = true,
                             single = false, partitioned = true, fixed_grid = false,
                             sim_time = T(0.008)) where {T}
        dx = T(0.02)
        V = SVector{D, T}
        fluid_pts = vec([V(ntuple(d -> dx * T(idx[d]), D)) for idx in CartesianIndices(ntuple(d -> d == D ? (1:4) : (1:5), D))])
        wall_pts = vec([V(ntuple(d -> d == D ? -dx * T(idx[d]) : dx * T(idx[d]), D)) for idx in CartesianIndices(ntuple(d -> d == D ? (0:1) : (1:5), D))])
        normal = V(ntuple(d -> d == D ? T(2) * dx : zero(T), D))
        ghost_pts = [p + normal for p in wall_pts]
        ghost_nrm = fill(normal, length(wall_pts))
        wall_type = moving ? Moving : Fixed
        motion = moving ? MotionDetails{D, T}(Velocity = T(0.15), StartTime = T(-1), Duration = T(2),
            Direction = V(ntuple(d -> d == 1 ? one(T) : zero(T), D))) : nothing
        fluid_vel = [V(ntuple(d -> d == 1 ? T(0.25) : T(-0.05), D)) for _ in fluid_pts]
        fluid_rho = [T(1000) + T(1.5) * T(sin(i)) for i in eachindex(fluid_pts)]
        geometry = [
            SPHGeometry{D, T}(Particles = particle_struct_array(wall_pts, T(1000);
                GhostPoints = ghost_pts, GhostNormals = ghost_nrm),
                GroupMarker = 1, Type = wall_type, Motion = motion),
            SPHGeometry{D, T}(Particles = particle_struct_array(fluid_pts, T(1000);
                Density = fluid_rho, Velocity = fluid_vel), GroupMarker = 2, Type = Fluid),
        ]
        if floating
            body_pts = vec([V(ntuple(d -> d == D ? dx * T(6 + idx[d]) : dx * T(1 + idx[d]), D))
                for idx in CartesianIndices(ntuple(_ -> 0:1, D))])
            body_nrm = fill(-normal, length(body_pts))
            push!(geometry, SPHGeometry{D, T}(Particles = particle_struct_array(body_pts, T(1000);
                GhostPoints = [p - normal for p in body_pts], GhostNormals = body_nrm),
                GroupMarker = 3, Type = Floating, Floating = FloatingDetails{T}(RelativeWeight = T(1.1))))
        end
        constants = SimulationConstants{T}(D; dx, c₀ = T(22), g = T(9.81), CFL = T(0.2))
        kernel = SPHKernelInstance{D, T}(WendlandC2(); dx)
        meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, B, NoLog}(
            SimulationName = "PartTest", SaveLocation = save,
            SimulationTime = sim_time, OutputTimes = sim_time / 2,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUUseGraph = true, GPUMaxStepsPerSync = 16,
            GPUDoublePosition = double_position,
            GPUBoundaryForces = boundary_forces,
            GPUCacheInteractionFields = cache,
            GPURadialInteractions = radial,
            GPUFusePredictor = fuse,
            GPUFixedGrid = fixed_grid,
            GPUPartitionedCellList = partitioned)
        return (; SimGeometry = geometry, SimMetaData = meta, SimConstants = constants,
            SimKernel = kernel, SimViscosity = ArtificialViscosity(),
            SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = single ? SingleNeighborTimeStepping() : SymplecticTimeStepping())
    end

    function run_pair(args...; kwargs...)
        function one_run(partitioned)
            mktempdir() do save
                kw = build_tank_case(args..., save; kwargs..., partitioned)
                host = AllocateDataStructures(kw.SimGeometry, kw.SimMetaData)
                logger = SimulationLogger(save)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(; kw..., SimParticles = host, SimLogger = logger)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                o = sortperm(host.ID)
                return (; res,
                    pos = copy(host.Position[o]),
                    vel = copy(host.Velocity[o]),
                    rho = copy(host.Density[o]),
                    ids = copy(host.ID[o]),
                    types = copy(host.Type[o]),
                    steps = res.performance.steps,
                    time = res.performance.simulated_time,
                    rebuilds = res.diagnostics.cell_list_rebuilds,
                    partitioned_effective = res.configuration.effective.partitioned_cell_list)
            end
        end
        return one_run(false), one_run(true)
    end

    @testset "partitioned simulations match unpartitioned across modes" begin
        # 2D NoMDBC with GPUBoundaryForces = true skips partitioning automatically
        # because neither mDBC ghosts nor wall-pair skipping can amortize the split pass.
        ref_2d_bf, part_2d_bf = run_pair(Float32, 2, NoMDBC; boundary_forces = true)
        @test !ref_2d_bf.partitioned_effective
        @test !part_2d_bf.partitioned_effective

        configs = [
            (Float32, 2, NoMDBC, (; boundary_forces = false)),
            (Float32, 2, SimpleMDBC, (; boundary_forces = true)),
            (Float32, 2, SimpleMDBC, (; boundary_forces = false)),
            (Float32, 2, UpdatedMDBC, (; boundary_forces = false)), # exercises SkipWallTargets
            (Float32, 2, UpdatedMDBC, (; boundary_forces = true)),
            (Float32, 3, NoMDBC, (; boundary_forces = true)),
            (Float32, 3, NoMDBC, (; boundary_forces = false, radial = true, cache = true)),
            (Float32, 3, SimpleMDBC, (; boundary_forces = false, single = true)),
            (Float32, 3, UpdatedMDBC, (; boundary_forces = false)),
            (Float64, 2, SimpleMDBC, (; boundary_forces = false, double_position = false)),
            (Float32, 2, NoMDBC, (; moving = true, boundary_forces = false)),
            (Float32, 2, SimpleMDBC, (; floating = true, boundary_forces = false)),
            (Float32, 2, UpdatedMDBC, (; floating = true, boundary_forces = false)),
        ]
        for (T, D, B, kw) in configs
            ref, part = run_pair(T, D, B; kw...)
            @test !ref.partitioned_effective
            @test part.partitioned_effective
            @test part.res.configuration.execution.graph_capture_failures == 0
            @test part.ids == ref.ids
            @test part.types == ref.types
            @test part.steps == ref.steps
            @test part.rebuilds == ref.rebuilds
            @test isapprox(part.time, ref.time; rtol = 16eps(T))
            tol = T === Float32 ? 2e-5 : 1e-11
            pos_err = maximum(norm.(part.pos .- ref.pos)) / 0.02
            vel_err = maximum(norm.(part.vel .- ref.vel)) / max(1, maximum(norm.(ref.vel)))
            rho_err = maximum(abs.(part.rho .- ref.rho)) / maximum(abs.(ref.rho))
            @test pos_err <= tol
            @test vel_err <= tol
            @test rho_err <= tol
        end
    end

    @testset "partitioned cell list handles fixed-grid fluid freezing" begin
        T = Float32
        dx = 0.02f0
        V = SVector{2, T}
        wall = [V(0, 0), V(dx, 0), V(2dx, 0)]
        # Fast fluid particle near right boundary escapes locked grid and freezes
        fluid = [V(dx, dx), V(2dx, dx), V(3dx, dx)]
        vel = [V(0, 0), V(0, 0), V(80, 0)]
        geom = [
            SPHGeometry{2, T}(wall; Density = 1000f0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, T}(Particles = particle_struct_array(fluid, 1000f0; Velocity = vel),
                GroupMarker = 2, Type = Fluid),
        ]
        constants = SimulationConstants{T}(2; dx, c₀ = 20f0, g = 0f0)
        kernel = SPHKernelInstance{2, T}(WendlandC2(); dx)
        function run_freeze(partitioned)
            mktempdir() do save
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "PartFreeze", SaveLocation = save,
                    SimulationTime = 0.005f0, OutputTimes = 0.005f0,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUFixedGrid = true, GPUUseGraph = true, GPUMaxStepsPerSync = 4,
                    GPUBoundaryForces = false, GPUPartitionedCellList = partitioned)
                host = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(save)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = constants,
                            SimKernel = kernel, SimParticles = host, SimLogger = logger,
                            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping())
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                o = sortperm(host.ID)
                return (; res, types = copy(host.Type[o]), pos = copy(host.Position[o]),
                    vel = copy(host.Velocity[o]), rho = copy(host.Density[o]))
            end
        end
        ref = run_freeze(false)
        part = run_freeze(true)
        @test part.res.diagnostics.frozen_particles == ref.res.diagnostics.frozen_particles
        @test part.res.diagnostics.frozen_particles > 0
        @test part.types == ref.types
        @test isapprox(maximum(norm.(part.pos .- ref.pos)), 0.0; atol = 1e-6)
        @test isapprox(maximum(abs.(part.rho .- ref.rho)), 0.0; atol = 1e-4)
    end

    @testset "partitioned FourtakasDensityDiffusion respects fast_math" begin
        T = Float32
        dx = 0.02f0
        V = SVector{3, T}
        # Fluid-only cube so pair order is identical between unpartitioned and partitioned.
        pts = vec([V(dx * i, dx * j, dx * k) for i in 0:3, j in 0:3, k in 0:3])
        rho = Float32[1000f0 + 3.5f0 * sin(Float32(i)) for i in eachindex(pts)]
        vel = [V(0.1f0, -0.05f0, 0.02f0) for _ in pts]
        geom = [SPHGeometry{3, T}(Particles = particle_struct_array(pts, 1000f0; Density = rho, Velocity = vel),
            GroupMarker = 1, Type = Fluid)]
        consts = SimulationConstants{T}(3; dx, c₀ = 20f0, g = 9.81f0)
        kernel = SPHKernelInstance{3, T}(WendlandC2(); dx)
        meta = SimulationMetaData{3, T}(SimulationName = "PartFourtakas", SaveLocation = tempdir(),
            VisualizeInParaview = false, OpenLogFile = false, GPUCompactBuffers = true)
        host = AllocateDataStructures(geom, meta)
        gpu = upload_particles(host, meta)
        cl = CellListWorkspace{3, T}(length(host); reach = 1, x_reach = 4, partitioned = true)
        DRIVER.rebuild_cell_list!(gpu, cl, kernel.H⁻¹; constants = consts, kernel)
        sup = GPUSupportArrays{3, T}(gpu, meta)
        step = SPHExampleGPU.GPUStepState.HostStep(0.001, 0.0)
        diff = FourtakasDensityDiffusion(full = true)
        visc = ArtificialViscosity()

        function eval_drho(use_part::Bool, fm::Bool)
            drho = CUDA.zeros(T, length(gpu))
            acc = CUDA.zeros(V, length(gpu))
            K.launch_interactions!(drho, acc, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
                gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID, cl.grid_dev, step,
                diff, visc, kernel, consts, Val(false), Val(false);
                fast_math = fm, fastmath = false,
                wall_cell_start = use_part ? cl.WallCellStart : nothing,
                n_fluid_dev = use_part ? cl.n_fluid_dev : nothing)
            CUDA.synchronize()
            return Array(drho)
        end

        for fm in (false, true)
            @test eval_drho(true, fm) == eval_drho(false, fm)
        end
    end

    @testset "stationary mDBC GhostQueryCache matches uncached across modes" begin
        for (D, T, B, R, part, dp) in (
            (2, Float32, SimpleMDBC,  1, true,  true),
            (2, Float32, UpdatedMDBC, 1, true,  true),
            (2, Float64, SimpleMDBC,  2, false, false),
            (3, Float32, SimpleMDBC,  1, true,  true),
            (3, Float32, SimpleMDBC,  2, true,  true),
            (3, Float32, UpdatedMDBC, 2, true,  true),
        )
            mktempdir() do save
                kw = build_tank_case(T, D, B, save; boundary_forces = false,
                    double_position = dp, partitioned = part, sim_time = T(0.004))
                meta = kw.SimMetaData
                meta.GPUCellSubdivision = R
                meta.GPUXCellSubdivision = 4
                meta.OutputIterationCounter = 1
                host = AllocateDataStructures(kw.SimGeometry, meta)
                # Add a distant dry fixed wall particle to verify row_mask == 0 handling.
                dx = kw.SimConstants.dx
                V = SVector{D, T}
                dry_w = V(ntuple(d -> T(20) * dx, D))
                dry_n = V(ntuple(d -> d == D ? T(2) * dx : zero(T), D))
                push!(kw.SimGeometry, SPHGeometry{D, T}(
                    Particles = particle_struct_array([dry_w], T(1000); GhostPoints = [dry_w + dry_n], GhostNormals = [dry_n]),
                    GroupMarker = 9, Type = Fixed))
                host = AllocateDataStructures(kw.SimGeometry, meta)

                function eval_cached(use_cache::Bool)
                    gpu = upload_particles(host, meta)
                    cl = CellListWorkspace{D, position_float_type(meta)}(length(host); reach = R, x_reach = 4, partitioned = part)
                    sup = GPUSupportArrays{D, T}(gpu, meta)
                    red = SPHExampleGPU.GPUReductions.ReductionWorkspace{SVector{3, T}}(length(host))
                    motion = DRIVER.MotionArrays(kw.SimGeometry, host)
                    m_local = deepcopy(meta)
                    m_local.OutputIterationCounter = 1
                    state = SPHExampleGPU.GPUStepState.StepState{T}(; time = 0.0, iteration = 0, dx = one(T) + kw.SimKernel.h)
                    cfg = effective_configuration(m_local, kw.SimKernel, kw.SimDensityDiffusion, kw.SimViscosity; particle_count = length(host))
                    ps = DRIVER.simulation_pair_signal(sup.PairSignal, length(host), cfg.effective, red.nblocks)
                    gc = use_cache ? K.GhostQueryCache{D, T}(length(gpu.GhostIndex); pos_cells = uses_pos_cells(sup)) : nothing
                    DRIVER.SimulationLoop(kw.SimDensityDiffusion, kw.SimViscosity, kw.SimKernel, m_local,
                        kw.SimConstants, gpu, cl, sup, red, motion, state;
                        pair_signal = ps, stationary_walls = true, ghost_cache = gc)
                    CUDA.synchronize()
                    ord = sortperm(Array(gpu.ID))
                    dry_count = gc === nothing ? 0 : count(m -> m.row_mask == UInt32(0), Array(gc.meta))
                    return (; steps = m_local.Iteration, rebuilds = cl.nrebuilds, dry_count,
                              pos = Array(gpu.Position)[ord], vel = Array(gpu.Velocity)[ord], rho = Array(gpu.Density)[ord])
                end

                ref = eval_cached(false)
                cached = eval_cached(true)
                @test cached.steps == ref.steps > 1
                @test cached.rebuilds == ref.rebuilds
                @test cached.dry_count >= 1
                @test cached.pos == ref.pos
                @test cached.vel == ref.vel
                @test cached.rho == ref.rho
            end
        end
    end
end

end
