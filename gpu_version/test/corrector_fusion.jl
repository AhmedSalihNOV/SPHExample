using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra

@testset "Fused corrector integration via max ||a||^2" begin
    @testset "Effective configuration and fallbacks" begin
        consts = SimulationConstants{Float32}(dx = 0.02, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); dx = consts.dx)
        diff = LinearDensityDiffusion()
        visc = ArtificialViscosity()

        meta_ok = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCOK", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUFuseCorrector = true,
            TimeSteppingMode = SymplecticTimeStepping(),
        )
        cfg = effective_configuration(meta_ok, kern, diff, visc; particle_count = 3027)
        @test cfg.requested.fuse_corrector == true
        @test cfg.effective.fuse_corrector == true
        @test cfg.effective.fuse_predictor == true

        # SingleNeighbor also supports GPUFuseCorrector
        meta_sn = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SimpleMDBC, NoLog}(
            SimulationName = "FCSN", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUFuseCorrector = true,
            TimeSteppingMode = SingleNeighborTimeStepping(),
        )
        cfg_sn = effective_configuration(meta_sn, kern, diff, visc; particle_count = 3027)
        @test cfg_sn.effective.fuse_corrector == true
        @test cfg_sn.effective.fuse_predictor == false

        # Fallback: legacy timestep
        meta_leg = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCLeg", SaveLocation = tempdir(),
            GPUFuseCorrector = true, GPULegacyTimestep = true,
        )
        cfg_leg = effective_configuration(meta_leg, kern, diff, visc; particle_count = 100)
        @test cfg_leg.effective.fuse_corrector == false
        @test any(f -> f.option === :GPUFuseCorrector && f.reason === :requires_pairwise_timestep, cfg_leg.fallbacks)

        # Fallback: fastmath disabled
        meta_strict = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCStrict", SaveLocation = tempdir(),
            GPUFuseCorrector = true, GPUInteractionFastMath = false,
        )
        cfg_strict = effective_configuration(meta_strict, kern, diff, visc; particle_count = 100)
        @test cfg_strict.effective.fuse_corrector == false
        @test any(f -> f.option === :GPUFuseCorrector && f.reason === :requires_interaction_fastmath, cfg_strict.fallbacks)

        # Fallback: symmetric interactions takes precedence
        meta_sym = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCSym", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUSymmetricInteractions = true, GPUFuseCorrector = true,
        )
        cfg_sym = effective_configuration(meta_sym, kern, diff, visc; particle_count = 100)
        @test cfg_sym.effective.symmetric_interactions == true
        @test cfg_sym.effective.fuse_corrector == false
        @test any(f -> f.option === :GPUFuseCorrector && f.reason === :symmetric_interactions_selected, cfg_sym.fallbacks)

        # Fallback: shifting / UpdatedMDBC / diagnostics
        meta_shift = SimulationMetaData{2, Float32, PlanarShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCShift", SaveLocation = tempdir(), GPUFuseCorrector = true,
        )
        @test effective_configuration(meta_shift, kern, diff, visc; particle_count = 100).effective.fuse_corrector == false
        meta_umdbc = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
            SimulationName = "FCU", SaveLocation = tempdir(), GPUFuseCorrector = true,
        )
        @test effective_configuration(meta_umdbc, kern, diff, visc; particle_count = 100).effective.fuse_corrector == false
        meta_diag = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCDiag", SaveLocation = tempdir(), GPUFuseCorrector = true, GPUTimestepDiagnosticsEvery = 1,
        )
        @test effective_configuration(meta_diag, kern, diff, visc; particle_count = 100).effective.fuse_corrector == false
    end

    if CUDA.functional()
        @testset "Zero-acceleration safety under fastmath (Float32 and Float64)" begin
            # Regression check: earlier fused-corrector attempts hit fastmath ninf UB / DomainError
            # when acceleration was zero (`dt1 = sqrt(h / norm(a)) == Inf`). Reducing `max ||a||^2`
            # keeps all values finite inside the fastmath kernel and recovers `Inf` in strict `finish_kernel!`.
            for T in (Float32, Float64)
                consts = SimulationConstants{T}(dx = T(0.02), c₀ = T(40.0), g = T(0.0), δᵩ = T(0.1), CFL = T(0.5))
                kern = SPHKernelInstance{2, T}(WendlandC2(); dx = consts.dx)
                pts = [SVector{2, Float64}(0.02 * i, 0.02 * j) for i in 1:6 for j in 1:6]
                geom = [SPHGeometry{2, T}(pts; Density = consts.ρ₀, GroupMarker = 1, Type = Fluid)]
                dir = mktempdir()
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "ZeroAcc", SaveLocation = dir,
                    SimulationTime = 0.005, OutputTimes = 0.005,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPURadialInteractions = true, GPUFuseCorrector = true,
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(),
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                @test res.configuration.effective.fuse_corrector == true
                @test res.performance.steps > 0
                @test isfinite(res.final_state.timestep) && res.final_state.timestep > zero(T)
                @test all(isfinite, res.final_state.particles.Density)
                @test all(p -> all(isfinite, p), res.final_state.particles.Position)
            end
        end

        @testset "2D end-to-end parity (Symplectic, SingleNeighbor, DoublePos, CacheFields, Compact/Full, Workspace)" begin
            T = Float32
            consts = SimulationConstants{T}(dx = 0.02, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
            kern = SPHKernelInstance{2, T}(WendlandC2(); dx = consts.dx)
            wall_pos = vcat(
                [SVector{2, Float64}(x, 0.0) for x in -0.02:0.02:0.42],
                [SVector{2, Float64}(x, -0.02) for x in -0.02:0.02:0.42],
                [SVector{2, Float64}(0.0, y) for y in 0.02:0.02:0.30],
                [SVector{2, Float64}(-0.02, y) for y in 0.02:0.02:0.30],
                [SVector{2, Float64}(0.40, y) for y in 0.02:0.02:0.30],
                [SVector{2, Float64}(0.42, y) for y in 0.02:0.02:0.30],
            )
            fluid_pos = [SVector{2, Float64}(x, y) for x in 0.02:0.02:0.38 for y in 0.02:0.02:0.20]
            fluid_rho = hydrostatic_density(fluid_pos, consts)
            geom = [
                SPHGeometry{2, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]

            function run_2d(fc::Bool; scheme = SymplecticTimeStepping(), double_pos = false,
                            cache_fields = false, compact = true, bf = true, workspace = nothing, sim_time = 0.12)
                dir = mktempdir()
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "FCE2E", SaveLocation = dir,
                    SimulationTime = sim_time, OutputTimes = sim_time / 2,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPUDoublePosition = double_pos, GPUOriginShift = !double_pos,
                    GPURadialInteractions = true, GPUFuseCorrector = fc,
                    GPUCacheInteractionFields = cache_fields, GPUCompactBuffers = compact,
                    GPUBoundaryForces = bf,
                    OutputVariables = ["Velocity", "Density", "Pressure", "Acceleration", "ID", "Type", "GroupMarker"],
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimWorkspace = workspace,
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = scheme,
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                return res
            end

            for (scheme, double_pos, cache_fields, compact, bf) in (
                (SymplecticTimeStepping(), false, false, true, true),
                (SingleNeighborTimeStepping(), false, false, true, true),
                (SymplecticTimeStepping(), true, true, true, true),
                (SymplecticTimeStepping(), false, true, false, false),
            )
                rb = run_2d(false; scheme, double_pos, cache_fields, compact, bf)
                rf = run_2d(true;  scheme, double_pos, cache_fields, compact, bf)
                @test rf.configuration.effective.fuse_corrector == true
                @test rf.configuration.execution.graph_batches > 0
                @test rf.configuration.execution.graph_capture_failures == 0
                @test abs(rf.performance.steps - rb.performance.steps) <= 1

                pb = rb.final_state.particles; pf = rf.final_state.particles
                ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
                @test pb.ID[ib] == pf.ID[if_]
                @test all(isfinite, pf.Density) && all(>(0.0f0), pf.Density)
                @test all(a -> all(isfinite, a), pf.Acceleration)
                @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 5e-4
                @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 0.05f0
                @test maximum(k -> norm(pb.Velocity[ib[k]] - pf.Velocity[if_[k]]), eachindex(ib)) < 5e-3
            end

            # GPUWorkspace reuse with GPUFuseCorrector = true
            ws = GPUWorkspace()
            r1 = run_2d(true; workspace = ws, sim_time = 0.05)
            r2 = run_2d(true; workspace = ws, sim_time = 0.05)
            @test r1.diagnostics.workspace_reused == false
            @test r2.diagnostics.workspace_reused == true
            @test ws.runs == 2 && ws.reuses == 1
            empty!(ws)
        end

        @testset "3D partitioned end-to-end parity (canonical VelRho4 + AccRate)" begin
            T = Float32
            consts = SimulationConstants{T}(3; dx = 0.02, c₀ = 33.14, α = 0.1, CFL = 0.2)
            kern = SPHKernelInstance{3, T}(WendlandC2(); dx = consts.dx)
            wall_pos = [SVector{3, Float64}(x, y, 0.0) for x in 0.0:0.02:0.14 for y in 0.0:0.02:0.14]
            fluid_pos = [SVector{3, Float64}(x, y, z) for x in 0.02:0.02:0.12 for y in 0.02:0.02:0.12 for z in 0.02:0.02:0.10]
            fluid_rho = hydrostatic_density(fluid_pos, consts)
            geom = [
                SPHGeometry{3, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]
            function run_3d(fc::Bool)
                dir = mktempdir()
                meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "FC3D", SaveLocation = dir,
                    SimulationTime = 0.015, OutputTimes = 0.015,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPUDoublePosition = false, GPUOriginShift = true,
                    GPURadialInteractions = true, GPUFuseCorrector = fc,
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(),
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                return res
            end
            rb = run_3d(false)
            rf = run_3d(true)
            @test rf.configuration.effective.fuse_corrector == true
            @test rf.configuration.effective.partitioned_cell_list == true
            @test rf.performance.steps == rb.performance.steps
            pb = rb.final_state.particles; pf = rf.final_state.particles
            ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
            @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 1e-4
            @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 0.02f0
        end
    end
end
