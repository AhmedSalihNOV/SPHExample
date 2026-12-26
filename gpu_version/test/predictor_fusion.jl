module PredictorFusionTests

using Test, SPHExampleGPU, CUDA, StaticArrays, StructArrays, LinearAlgebra
using SPHExampleGPU.SimulationLoggerConfiguration: device_buffer_bytes

const DRIVER = SPHExampleGPU.SPHCellList
const KERNELS = SPHExampleGPU.GPUKernels
const STEP = SPHExampleGPU.GPUStepState

function fixture(D, T; compact, cache, double_position, fused, lanes)
    dx = T(0.02)
    points = vec([SVector{D,T}(ntuple(d -> dx * Tuple(index)[d], D))
        for index in CartesianIndices(ntuple(_ -> 1:4, D))])
    geometry = [
        SPHGeometry{D,T}(reverse(points); Density = [T(1001 + i % 13) for i in eachindex(points)], Type = Fluid, GroupMarker = 1),
        SPHGeometry{D,T}([zero(first(points)), 6 * first(points)]; Density = T[990, 1010], Type = Fixed, GroupMarker = 2),
        SPHGeometry{D,T}([8 * first(points)]; Density = T[980], Type = Frozen, GroupMarker = 3),
    ]
    meta = SimulationMetaData{D,T,PlanarShifting,StoreKernelOutput}(
        SimulationName = "PredictorFusion", SaveLocation = tempdir(),
        GPUCacheInteractionFields = cache, GPUDoublePosition = double_position, GPUCompactBuffers = compact)
    host = AllocateDataStructures(geometry, meta)
    constants = SimulationConstants{T}(; dx, c₀ = T(20), m₀ = T(1000) * dx^D)
    kernel = SPHKernelInstance{D,T}(WendlandC2(); dx)
    gpu = upload_particles(host, meta)
    sup = GPUSupportArrays{D,T}(gpu, meta; fuse_predictor = fused)
    cl = CellListWorkspace{D,position_float_type(meta)}(length(gpu))
    red = ReductionWorkspace{SVector{3,T}}(length(gpu))
    state = StepState{T}()
    motion = MotionArrays(geometry, host)
    ctx = (; gpu, sup, cl, red, state, motion, SimKernel = kernel, SimConstants = constants,
        SimDensityDiffusion = LinearDensityDiffusion(), SimViscosity = ArtificialViscosity(),
        FlagKernel = Val(true), FlagShift = Val(PlanarShifting), UseMDBC = false, SingleNeighbor = false,
        threads = 128, lanes = Val(lanes), bforces = Val(true), HourGlass = meta.HourGlass,
        boundary_mode = NoMDBC(), cache_final_state = cache, fuse_predictor = fused,
        interaction_fastmath = false)
    return (; ctx, meta)
end

function rebuild!(ctx)
    DRIVER.rebuild_cell_list!(ctx.gpu, ctx.cl, ctx.SimKernel.H⁻¹; support = ctx.sup,
        kernel = ctx.SimKernel, constants = ctx.SimConstants)
    DRIVER.prepare_state_caches!(ctx, HostStep(zero(eltype(ctx.gpu.Density)), zero(eltype(ctx.gpu.Density))))
    STEP.resume_after_rebuild!(ctx.state)
    STEP.set_output_time!(ctx.state, 1.0)
    KERNELS.launch_step_reduction!(ctx.red, ctx.gpu.Position, ctx.gpu.Velocity,
        ctx.gpu.Acceleration, ctx.gpu.Position, ctx.SimKernel)
end

function snapshot(ctx)
    order = sortperm(Array(ctx.gpu.ID))
    return map(name -> Array(getproperty(ctx.gpu, name))[order],
        (:Position, :Velocity, :Density, :Acceleration, :ID, :Type, :Kernel, :KernelGradient))
end

@testset "gather/predictor fusion" begin
    @testset "separate inputs, graph replay and reordering" begin
        for D in (2, 3), T in (Float32, Float64), compact in (false, true), cache in (false, true), double_position in (false, true)
            T === Float64 && double_position && continue
            lanes = cache ? (compact ? 16 : 4) : (compact ? 32 : 1)
            baseline = fixture(D, T; compact, cache, double_position, fused = false, lanes).ctx
            fused = fixture(D, T; compact, cache, double_position, fused = true, lanes).ctx
            sup = fused.sup
            @test sup.PosCells === nothing || !Base.mightalias(sup.PosCells, sup.PosCellsₙ⁺)
            vr_acc = DRIVER.accepted_vel_rho(fused.gpu)
            vr_half = DRIVER.predictor_vel_rho(sup, fused.gpu)
            @test vr_acc === nothing || !Base.mightalias(vr_acc, vr_half)
            @test !cache || (!Base.mightalias(sup.InvDensity, sup.InvDensityₙ⁺) && !Base.mightalias(sup.Pressure, sup.Pressureₙ⁺))
            expected_extra = length(fused.gpu) * (cache ? 2sizeof(T) : 0)
            if compact && double_position
                expected_extra += length(fused.gpu) * sizeof(SPHExampleGPU.GPUCellGrid.PosCell{D,T})
            end
            @test device_buffer_bytes(sup) - device_buffer_bytes(baseline.sup) == expected_extra
            for pass in 1:2
                for ctx in (baseline, fused)
                    rebuild!(ctx)
                    STEP.invalidate_graphs!(ctx.state)
                    before = snapshot(ctx)
                    # Stopped preparation must preserve the previous corrector's signal.
                    fill!(ctx.sup.PairSignal, T(1e6))
                    DRIVER.prepare_step_graph!(ctx)
                    @test snapshot(ctx) == before
                    @test only(Array(ctx.sup.PairSignal)) == T(1e6)
                end
                for _ in 1:3
                    DRIVER.launch_step_graph!(baseline)
                    DRIVER.launch_step_graph!(fused)
                end
                signal = only(Array(fused.sup.PairSignal))
                @test signal < T(1e6)
                @test signal ≈ only(Array(baseline.sup.PairSignal)) rtol = 100eps(T)
                a, b = snapshot(fused), snapshot(baseline)
                for i in eachindex(a)
                    if i in (5, 6)
                        @test a[i] == b[i]
                    else
                        @test a[i] ≈ b[i] rtol = 100eps(T) atol = 100eps(T)
                    end
                end
                @test Array(fused.state.i) == Array(baseline.state.i)
                @test Array(fused.state.f) ≈ Array(baseline.state.f) rtol = 100eps(T) atol = 100eps(T)
                position, velocity = DRIVER.predictor_arrays(sup, fused.gpu)
                types = Array(fused.gpu.Type)
                fixed = findall(==(Fixed), types)
                frozen = findall(==(Frozen), types)
                @test Array(position)[fixed] == Array(fused.gpu.Position)[fixed]
                @test all(iszero, Array(velocity)[frozen])
                @test Array(fused.gpu.Density)[frozen] == T[980]
                if cache
                    half = Array(DRIVER.predictor_density(sup, fused.gpu))
                    @test Array(sup.InvDensityₙ⁺) ≈ inv.(half) rtol = 2eps(T)
                    @test Array(sup.Pressureₙ⁺) ≈ EquationOfStateGamma7.(half, fused.SimConstants.c₀, fused.SimConstants.ρ₀) rtol = 20eps(T) atol = 20eps(T)
                    @test Array(sup.InvDensity) ≈ inv.(Array(fused.gpu.Density)) rtol = 2eps(T)
                end
            end
            bad_output = merge(DRIVER.predictor_outputs(fused), (; position = fused.gpu.Position))
            @test_throws ArgumentError DRIVER.launch_solver_interactions!(fused,
                fused.gpu.Position, fused.gpu.Density, fused.gpu.Velocity, sup.PosCells, HostStep(T(1e-4), 0.0);
                predictor_output = bad_output)
        end
    end

    @testset "derivative precision boundary" begin
        V = SVector{2,Float32}
        constants = SimulationConstants{Float32}(dx = 0.02, c₀ = 20)
        position, velocity, density = [V(1, 2)], [V(0.3, 0.7)], Float32[1001]
        out = (; position = copy(position), velocity = copy(velocity), density = copy(density),
            source_position = position, source_velocity = velocity, source_density = density,
            types = [Fluid], pos_cells = nothing, cell_ids = nothing, grid = nothing, H = 0.04f0,
            inverse_density = nothing, pressure = nothing, reuse_predictors = Val(false))
        acc = SVector(1 / 3, 2 / 7)
        rate = 1 / 9
        step = HostStep(0.01f0, 0.0)
        @test KERNELS.predict_after_gather!(out, 1, acc, rate, step, constants) isa V
        expected = merge(out, (; position = copy(position), velocity = copy(velocity), density = copy(density)))
        KERNELS.predict_after_gather!(expected, 1, V(acc), Float32(rate), step, constants)
        @test out.position == expected.position
        @test out.velocity == expected.velocity
        @test out.density == expected.density
    end

    @testset "driver eligibility" begin
        meta = SimulationMetaData{2,Float32}(SimulationName = "FusionEligibility", SaveLocation = tempdir(),
            TimeSteppingMode = SymplecticTimeStepping())
        stationary = (; motion = (; active = false), floating = nothing, external_forces = (),
            rotation = nothing, open_boundary = nothing)
        enabled(; kwargs...) = DRIVER.predictor_fusion_enabled(meta; merge(stationary, (; kwargs...))...)
        @test enabled()
        @test !enabled(motion = (; active = true))
        @test !enabled(floating = (; active = true))
        @test !enabled(external_forces = (1,))
        @test enabled(rotation = 1)
        @test !enabled(open_boundary = 1)
        meta.GPUInteractionFastMath = false
        @test !enabled()
        meta.GPUInteractionFastMath = true
        meta.GPUFusePredictor = false
        @test !enabled()
        meta.GPUFusePredictor = true
        meta.TimeSteppingMode = SingleNeighborTimeStepping()
        @test !enabled()

        # SimpleMDBC and ClonedPressureBoundary (UpdatedMDBC, DBCPlus, ...) are eligible when stationary
        meta_smdbc = SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,SimpleMDBC,NoLog}(
            SimulationName = "FusionEligibilitySimpleMDBC", SaveLocation = tempdir(),
            TimeSteppingMode = SymplecticTimeStepping())
        @test DRIVER.predictor_fusion_enabled(meta_smdbc; stationary...)
        @test !DRIVER.predictor_fusion_enabled(meta_smdbc; merge(stationary, (; motion = (; active = true)))...)
        meta_umdbc = SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,UpdatedMDBC,NoLog}(
            SimulationName = "FusionEligibilityUpdatedMDBC", SaveLocation = tempdir(),
            TimeSteppingMode = SymplecticTimeStepping())
        @test DRIVER.predictor_fusion_enabled(meta_umdbc; stationary...)
        @test !DRIVER.predictor_fusion_enabled(meta_umdbc; merge(stationary, (; floating = (; active = true)))...)
    end

    @testset "Single-pass mDBC 3x3 and 4x4 adjugate parity" begin
        for T in (Float32, Float64)
            A3 = SMatrix{3, 3, T}(4.2, -0.5, 0.3, -0.4, 2.7, 0.2, 0.6, -0.1, 3.1)
            d3, adj3 = KERNELS._mdbc_det_and_adjugate(A3)
            @test isapprox(d3, det(A3); rtol = T === Float32 ? 1f-5 : 1e-12)
            @test isapprox(adj3 * inv(d3), inv(A3); rtol = T === Float32 ? 1f-5 : 1e-12)

            A4 = SMatrix{4, 4, T}(
                5.1, -0.3, 0.2, 0.4,
                -0.2, 3.4, -0.5, 0.1,
                0.3, 0.2, 2.9, -0.4,
                -0.1, 0.4, 0.2, 4.3,
            )
            d4, m4 = KERNELS._mdbc_det_and_minors(A4)
            adj4 = KERNELS._mdbc_adjugate_from_minors(A4, m4)
            @test isapprox(d4, det(A4); rtol = T === Float32 ? 1f-5 : 1e-12)
            @test isapprox(adj4 * inv(d4), inv(A4); rtol = T === Float32 ? 1f-5 : 1e-12)
        end
    end

    @testset "UpdatedMDBC fused predictor end-to-end parity (2D and 3D)" begin
        for D in (2, 3), bf in (false, true), dbl in (false, true)
            T = Float32
            dx = T(0.04)
            V = SVector{D, T}
            wall_pos = V[]
            ghost_pts = V[]
            ghost_nrm = V[]
            fluid_pos = V[]
            nrm = V(ntuple(d -> d == D ? T(2) * dx : zero(T), D))
            for idx in CartesianIndices(ntuple(d -> d == D ? (-1:0) : (0:4), D))
                p = V(ntuple(d -> T(idx[d]) * dx, D))
                push!(wall_pos, p)
                push!(ghost_nrm, nrm)
                push!(ghost_pts, p + nrm)
            end
            for idx in CartesianIndices(ntuple(d -> d == D ? (1:3) : (1:3), D))
                push!(fluid_pos, V(ntuple(d -> T(idx[d]) * dx, D)))
            end
            consts = SimulationConstants{T}(D; dx, c₀ = T(25), CFL = T(0.2))
            kern = SPHKernelInstance{D, T}(WendlandC2(); dx)
            geom = [
                SPHGeometry{D, T}(; Particles = StructArray(;
                    Position = wall_pos, Density = fill(consts.ρ₀, length(wall_pos)),
                    GhostPoints = ghost_pts, GhostNormals = ghost_nrm),
                    GroupMarker = 1, Type = Fixed),
                SPHGeometry{D, T}(fluid_pos; Density = hydrostatic_density(fluid_pos, consts),
                    GroupMarker = 2, Type = Fluid),
            ]
            function run_umdbc(fp::Bool)
                dir = mktempdir()
                logger = SimulationLogger(dir)
                try
                    meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                        SimulationName = "PFUpdatedMDBC", SaveLocation = dir,
                        SimulationTime = 0.008, OutputTimes = 1.0,
                        VisualizeInParaview = false, OpenLogFile = false,
                        GPUDoublePosition = dbl, GPUOriginShift = !dbl,
                        GPUFusePredictor = fp, GPUBoundaryForces = bf,
                    )
                    parts = AllocateDataStructures(geom, meta)
                    res = redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                            SimKernel = kern, SimLogger = logger, SimParticles = parts,
                            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping())
                    end
                    return parts, res
                finally
                    close(logger.LoggerIo)
                    rm(dir; recursive = true, force = true)
                end
            end
            pb, rb = run_umdbc(false)
            pf, rf = run_umdbc(true)
            @test !rb.configuration.effective.fuse_predictor
            @test rf.configuration.effective.fuse_predictor
            @test rf.performance.steps == rb.performance.steps
            ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
            @test pb.ID[ib] == pf.ID[if_]
            @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 5f-5
            @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 2f-2
        end
    end

    @testset "SimpleMDBC fused predictor end-to-end parity (2D and 3D)" begin
        for D in (2, 3), cache in (false, true), bf in (false, true)
            T = Float32
            dx = T(0.04)
            V = SVector{D, T}
            wall_pos = V[]
            ghost_pts = V[]
            ghost_nrm = V[]
            fluid_pos = V[]
            nrm = V(ntuple(d -> d == D ? T(2) * dx : zero(T), D))
            for idx in CartesianIndices(ntuple(d -> d == D ? (-1:0) : (0:4), D))
                p = V(ntuple(d -> T(idx[d]) * dx, D))
                push!(wall_pos, p)
                push!(ghost_nrm, nrm)
                push!(ghost_pts, p + nrm)
            end
            for idx in CartesianIndices(ntuple(d -> d == D ? (1:3) : (1:3), D))
                push!(fluid_pos, V(ntuple(d -> T(idx[d]) * dx, D)))
            end
            consts = SimulationConstants{T}(D; dx, c₀ = T(25), CFL = T(0.2))
            kern = SPHKernelInstance{D, T}(WendlandC2(); dx)
            geom = [
                SPHGeometry{D, T}(; Particles = StructArray(;
                    Position = wall_pos, Density = fill(consts.ρ₀, length(wall_pos)),
                    GhostPoints = ghost_pts, GhostNormals = ghost_nrm),
                    GroupMarker = 1, Type = Fixed),
                SPHGeometry{D, T}(fluid_pos; Density = hydrostatic_density(fluid_pos, consts),
                    GroupMarker = 2, Type = Fluid),
            ]
            function run_smdbc(fp::Bool)
                dir = mktempdir()
                logger = SimulationLogger(dir)
                try
                    meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, SimpleMDBC, NoLog}(
                        SimulationName = "PFSimpleMDBC", SaveLocation = dir,
                        SimulationTime = 0.008, OutputTimes = 1.0,
                        VisualizeInParaview = false, OpenLogFile = false,
                        GPUDoublePosition = false, GPUOriginShift = true,
                        GPURadialInteractions = true, GPUFusePredictor = fp,
                        GPUCacheInteractionFields = cache, GPUBoundaryForces = bf,
                    )
                    parts = AllocateDataStructures(geom, meta)
                    res = redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                            SimKernel = kern, SimLogger = logger, SimParticles = parts,
                            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping())
                    end
                    return parts, res
                finally
                    close(logger.LoggerIo)
                    rm(dir; recursive = true, force = true)
                end
            end
            pb, rb = run_smdbc(false)
            pf, rf = run_smdbc(true)
            @test !rb.configuration.effective.fuse_predictor
            @test rf.configuration.effective.fuse_predictor
            @test rf.performance.steps == rb.performance.steps
            ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
            @test pb.ID[ib] == pf.ID[if_]
            @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 5f-5
            @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 2f-2
        end
    end

    @testset "SalihBC + PrescribedMotion predictor fusion parity" begin
        dx = 0.05f0
        consts = SimulationConstants{Float32}(2; dx = dx, c₀ = 20.0f0, ρ₀ = 1000.0f0, g = 0.0f0, δᵩ = 0.1f0, CFL = 0.2f0)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx)
        walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]; body = SVector{2, Float64}[]
        for j in -2:10, i in -2:10
            p = SVector((i + 0.5) * Float64(dx), (j + 0.5) * Float64(dx))
            if !(0 <= i < 9 && 0 <= j < 9)
                push!(walls, p)
            elseif 3 <= i <= 5 && 3 <= j <= 5
                push!(body, p)
            else
                push!(fluid, p)
            end
        end
        geom = [
            SPHGeometry{2, Float32}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
            SPHGeometry{2, Float32}(body;  Density = consts.ρ₀, GroupMarker = 3, Type = Moving),
        ]
        motion = PrescribedMotion(3;
            translation = SampledTrajectory([0.0, 0.02], [SVector(0.0, 0.0), SVector(0.01, 0.0)];
                velocities = [SVector(0.5, 0.0), SVector(0.5, 0.0)]))
        function run_salih_pm(fp::Bool)
            dir = mktempdir()
            logger = SimulationLogger(dir)
            try
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                    SimulationName = "PFSalihMotion", SaveLocation = dir,
                    SimulationTime = 0.006, OutputTimes = 1.0,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUDoublePosition = false, GPUOriginShift = true,
                    GPUFusePredictor = fp, GPUFuseCorrector = true,
                    GPUCacheInteractionFields = true, GPUBoundaryForces = false,
                )
                parts = AllocateDataStructures(geom, meta)
                res = redirect_stdout(devnull) do
                    RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                        SimKernel = kern, SimLogger = logger, SimParticles = parts,
                        SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = AntuonoDensityDiffusion(; frozen = true),
                        SimTimeStepping = SymplecticTimeStepping(), SimMotion = motion)
                end
                return parts, res
            finally
                close(logger.LoggerIo)
                rm(dir; recursive = true, force = true)
            end
        end
        pb, rb = run_salih_pm(false)
        pf, rf = run_salih_pm(true)
        @test !rb.configuration.effective.fuse_predictor
        @test rf.configuration.effective.fuse_predictor
        @test rf.configuration.effective.pack_vel_rho_p
        @test rf.performance.steps == rb.performance.steps
        ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
        @test pb.ID[ib] == pf.ID[if_]
        @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 1f-5
        @test maximum(k -> norm(pb.Velocity[ib[k]] - pf.Velocity[if_[k]]), eachindex(ib)) < 1f-4
        @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 1f-2
    end
end

end
