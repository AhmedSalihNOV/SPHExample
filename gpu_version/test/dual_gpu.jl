using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra
using HDF5

if !@isdefined(still_wedge_dbc)
    include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))
end

function _dual_sorted_particles(p)
    ord = sortperm(p.ID)
    return p[ord]
end

function _dual_run_case(build_fn, ::Type{T}; simtime, output_each = simtime,
                        sim_dual = nothing, time_stepping = nothing,
                        sim_damping = nothing, sim_external_forces = nothing,
                        sim_measurements = nothing, meta_kwargs...) where {T}
    save = mktempdir()
    kw = build_fn(T, save)
    if time_stepping !== nothing
        kw = merge(kw, (; SimTimeStepping = time_stepping))
    end
    kw.SimMetaData.SimulationTime = Float64(simtime)
    kw.SimMetaData.OutputTimes = Float64(output_each)
    kw.SimMetaData.VisualizeInParaview = false
    kw.SimMetaData.OpenLogFile = false
    for (k, v) in meta_kwargs
        setproperty!(kw.SimMetaData, k, v)
    end
    particles = AllocateDataStructures(kw.SimGeometry, kw.SimMetaData)
    logger = SimulationLogger(save)
    res = try
        RunSimulation(; kw...,
            SimParticles = particles,
            SimLogger = logger,
            SimDualGPU = sim_dual,
            SimDamping = sim_damping,
            SimExternalForces = sim_external_forces,
            SimMeasurements = sim_measurements)
    finally
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
    end
    return res, _dual_sorted_particles(res.final_state.particles), save
end

function _make_2d_dambreak_generated(::Type{T}, save; dx = 0.04, boundary_mode = NoMDBC,
                                     shifting_mode = NoShifting, kernel_output = NoKernelOutput,
                                     diffusion = LinearDensityDiffusion()) where {T}
    D = 2
    consts = SimulationConstants{T}(dx = dx, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
    kernel = SPHKernelInstance{D, T}(WendlandC2(); dx = consts.dx)
    # 2D rectangular tank [0, 1.6] x [0, 0.8] with left water column [0, 0.6] x [0, 0.4]
    w_pos = SVector{2, Float64}[]
    f_pos = SVector{2, Float64}[]
    # 3-layer tank walls
    nx_t = round(Int, 1.6 / dx)
    ny_t = round(Int, 0.8 / dx)
    for ix in -2:(nx_t + 2), iy in -2:ny_t
        if iy < 0 || ix < 0 || ix > nx_t
            push!(w_pos, SVector(ix * dx, iy * dx))
        end
    end
    nx_f = round(Int, 0.6 / dx)
    ny_f = round(Int, 0.4 / dx)
    for ix in 0:nx_f, iy in 0:ny_f
        push!(f_pos, SVector(ix * dx + 0.5 * dx, iy * dx + 0.5 * dx))
    end
    geom = [
        SPHGeometry{D, T}(w_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{D, T}(f_pos; Density = hydrostatic_density(f_pos, consts), GroupMarker = 2, Type = Fluid),
    ]
    meta = SimulationMetaData{D, T, shifting_mode, kernel_output, boundary_mode, NoLog}(
        SimulationName = "DualDamBreak2D",
        SaveLocation = save,
        SimulationTime = 0.08,
        OutputTimes = 0.04,
        VisualizeInParaview = false,
        OpenLogFile = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        GPURadialInteractions = true,
    )
    return (SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
            SimKernel = kernel, SimViscosity = ArtificialViscosity(α = 0.05),
            SimDensityDiffusion = diffusion, SimTimeStepping = SymplecticTimeStepping(),
            ParticleNormalsPath = nothing)
end

function _still_wedge_with_mode(::Type{BMode}) where {BMode <: MDBCMode}
    return function (::Type{T}, save) where {T}
        base = still_wedge_mdbc(T, save; dx = 0.02)
        m0 = base.SimMetaData
        meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, BMode, NoLog}(
            SimulationName = "StillWedge_$(BMode)",
            SaveLocation = save,
            SimulationTime = m0.SimulationTime,
            OutputTimes = m0.OutputTimes,
            VisualizeInParaview = false,
            OpenLogFile = false,
            ExportSingleVTKHDF = true,
            ExportGridCells = false,
            GPURadialInteractions = true,
        )
        return merge(base, (; SimMetaData = meta))
    end
end

@testset "Dual-GPU domain decomposition" begin
    @testset "Config validation & device discovery" begin
        c_default = DualGPUConfig()
        @test c_default.devices === nothing
        @test c_default.split_axis === :auto
        @test c_default.transfer_mode === :auto
        @test c_default.overlap_communication == true
        @test c_default.rebalance_every == 8

        c_explicit = DualGPUConfig(devices = (0, 0), split_axis = 1, cut = 1.1,
            transfer_mode = :host_staged, overlap_communication = false)
        @test c_explicit.devices == (0, 0)
        @test c_explicit.split_axis === :x
        @test c_explicit.cut == 1.1
        @test c_explicit.rebalance_every == 0

        @test_throws ArgumentError DualGPUConfig(devices = (0,))
        @test_throws ArgumentError DualGPUConfig(devices = (-1, 0))
        @test_throws ArgumentError DualGPUConfig(split_axis = :w)
        @test_throws ArgumentError DualGPUConfig(transfer_mode = :nvlink)
        @test_throws ArgumentError DualGPUConfig(rebalance_every = -1)
        @test_throws ArgumentError DualGPUConfig(rebalance_threshold = 0.0)
        @test_throws ArgumentError DualGPUConfig(halo_skin_factor = 0.2)
        @test_throws ArgumentError DualGPUConfig(capacity_headroom = 1.0)

        info = dual_gpu_devices()
        @test info.count >= 1
        @test length(info.devices) == info.count
        @test size(info.peer_access_matrix) == (info.count, info.count)
        @test info.peer_access_matrix[1, 1] == true

        link = benchmark_dual_gpu_link(; devices = (0, 0), bytes = 1024^2, rounds = 2)
        @test link.same_device == true
        @test link.devices == (0, 0)
        @test isfinite(link.bidirectional_p2p_gb_s) && link.bidirectional_p2p_gb_s > 0
        @test isfinite(link.bidirectional_host_staged_gb_s) && link.bidirectional_host_staged_gb_s > 0

        # Unsupported mode rejections
        @test_throws ArgumentError _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.01, time_stepping = RK4TimeStepping(),
            sim_dual = DualGPUConfig(devices = (0, 0)))
        @test_throws ArgumentError _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.01, GPUFixedGrid = true,
            sim_dual = DualGPUConfig(devices = (0, 0)))
        @test_throws ArgumentError _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.01, sim_dual = DualGPUConfig(devices = (0, 999)))
        if info.count == 1
            @test_throws ArgumentError _dual_run_case(still_wedge_dbc, Float32;
                simtime = 0.01, sim_dual = DualGPUConfig())
        end
    end

    @testset "2D StillWedge (NoMDBC) parity, overlap, host_staged & grid export" begin
        res1, p1, save1 = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.01,
            GPURadialInteractions = true, GPUFusePredictor = false, GPUFuseCorrector = false,
            GPUUseGraph = false, ExportGridCells = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4)

        res2, p2, save2 = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.01,
            GPURadialInteractions = true, ExportGridCells = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1,
                transfer_mode = :auto, overlap_communication = true))

        res3, p3, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.01,
            GPURadialInteractions = true, ExportGridCells = false, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1,
                transfer_mode = :host_staged, overlap_communication = false))

        @test res2.termination_reason === :completed
        @test res2.final_state.complete
        @test res2.diagnostics.dual_gpu.transfer_mode === :same_device
        @test res3.diagnostics.dual_gpu.transfer_mode === :host_staged
        @test sum(res2.diagnostics.dual_gpu.final_owned_counts) == length(p1)
        @test res2.diagnostics.dual_gpu.final_owned_counts[1] > 0
        @test res2.diagnostics.dual_gpu.final_owned_counts[2] > 0
        @test res2.diagnostics.dual_gpu.halo_exchanges > 0
        @test res2.diagnostics.dual_gpu.total_halo_bytes > 0
        @test res3.diagnostics.dual_gpu.host_staging_bytes > 0

        # Exact ID conservation and zero duplicates
        @test p1.ID == p2.ID
        @test p1.ID == p3.ID
        @test length(unique(p2.ID)) == length(p2)

        # Numerical parity against single-GPU
        @test abs(res2.performance.steps - res1.performance.steps) <= 1
        @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
        @test maximum(norm.(p1.Velocity .- p2.Velocity)) < 5f-3
        @test maximum(abs.(p1.Density .- p2.Density)) < 5f-2
        # Fixed walls remain stationary
        fixed_mask = p2.Type .== Fixed
        @test all(iszero, p2.Velocity[fixed_mask])
        @test maximum(norm.(p1.Position[fixed_mask] .- p2.Position[fixed_mask])) < 1f-6

        # Same-device overlap vs host-staged non-overlap are bitwise identical under deterministic sort!
        @test p2.Position == p3.Position
        @test p2.Velocity == p3.Velocity
        @test p2.Density == p3.Density

        # VTKHDF particle & occupied-cell grid export parity
        h5_p1 = joinpath(save1, "StillWedgeDBC.vtkhdf")
        h5_p2 = joinpath(save2, "StillWedgeDBC.vtkhdf")
        h5_g1 = joinpath(save1, "StillWedgeDBC_GridCells.vtkhdf")
        h5_g2 = joinpath(save2, "StillWedgeDBC_GridCells.vtkhdf")
        @test isfile(h5_p1) && isfile(h5_p2) && isfile(h5_g1) && isfile(h5_g2)
        h5open(h5_p1, "r") do f1
            h5open(h5_p2, "r") do f2
                @test read_attribute(f1["VTKHDF/Steps"], "NSteps") == read_attribute(f2["VTKHDF/Steps"], "NSteps")
                @test read(f1["VTKHDF/NumberOfPoints"]) == read(f2["VTKHDF/NumberOfPoints"])
            end
        end
        h5open(h5_g1, "r") do g1
            h5open(h5_g2, "r") do g2
                @test read_attribute(g1["VTKHDF/Steps"], "NSteps") == read_attribute(g2["VTKHDF/Steps"], "NSteps")
                c1 = read(g1["VTKHDF/NumberOfCells"])
                c2 = read(g2["VTKHDF/NumberOfCells"])
                @test length(c1) == length(c2)
                @test c1[1] == c2[1]
                @test maximum(abs.(c1 .- c2)) <= 2
            end
        end
    end

    @testset "2D StillWedge SimpleMDBC & UpdatedMDBC across cut" begin
        for BMode in (SimpleMDBC, UpdatedMDBC)
            builder = _still_wedge_with_mode(BMode)
            res1, p1, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03)
            res2, p2, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03,
                sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
            @test p1.ID == p2.ID
            @test abs(res2.performance.steps - res1.performance.steps) <= 1
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            @test maximum(norm.(p1.Velocity .- p2.Velocity)) < 5f-3
            @test maximum(abs.(p1.Density .- p2.Density)) < 5f-2
        end
    end

    @testset "2D DamBreak active migration & dynamic load balancing" begin
        res_ref, p_ref, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.16, output_each = 0.08)

        # Static cut right near the collapsing water front -> guaranteed migration!
        res_mig, p_mig, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.16, output_each = 0.08,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.56,
                rebalance_every = 0))
        @test p_ref.ID == p_mig.ID
        @test length(unique(p_mig.ID)) == length(p_mig)
        @test res_mig.diagnostics.dual_gpu.total_migrated_particles > 0
        @test res_mig.diagnostics.dual_gpu.rebalances == 0
        @test maximum(norm.(p_ref.Position .- p_mig.Position)) < 5f-4
        @test maximum(abs.(p_ref.Density .- p_mig.Density)) < 5f-1

        # Skewed initial cut + dynamic load balancing -> cut shifts automatically!
        res_bal, p_bal, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.16, output_each = 0.08,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.24,
                rebalance_every = 1, rebalance_threshold = 0.05))
        @test p_ref.ID == p_bal.ID
        @test res_bal.diagnostics.dual_gpu.rebalances > 0
        @test res_bal.diagnostics.dual_gpu.final_cut > res_bal.diagnostics.dual_gpu.initial_cut
        @test res_bal.diagnostics.dual_gpu.total_migrated_particles > 0
        @test maximum(norm.(p_ref.Position .- p_bal.Position)) < 5f-4
    end

    @testset "3D DamBreak (R=2, Rx=4, SphClip, VelRho, P2P & host_staged)" begin
        res1, p1, _ = _dual_run_case(dambreak_3d, Float32;
            simtime = 0.015, output_each = 0.015,
            GPURadialInteractions = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
            GPUSphericalRowClip = true, GPUPackVelRho = true)

        for (tmode, ax) in ((:auto, :auto), (:host_staged, :y))
            res2, p2, _ = _dual_run_case(dambreak_3d, Float32;
                simtime = 0.015, output_each = 0.015,
                GPURadialInteractions = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                GPUSphericalRowClip = true, GPUPackVelRho = true,
                sim_dual = DualGPUConfig(devices = (0, 0), split_axis = ax, transfer_mode = tmode))
            @test p1.ID == p2.ID
            @test abs(res2.performance.steps - res1.performance.steps) <= 1
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            @test maximum(norm.(p1.Velocity .- p2.Velocity)) < 5f-3
            @test maximum(abs.(p1.Density .- p2.Density)) < 1f-1
        end
    end

    @testset "SingleNeighbor, DoublePosition, MotionDetails, Damping, ExternalForces, Antuono, Shifting & Measurements" begin
        # SingleNeighbor + SimpleMDBC
        res1_sn, p1_sn, _ = _dual_run_case(still_wedge_mdbc, Float32;
            simtime = 0.02, output_each = 0.02, time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true)
        res2_sn, p2_sn, _ = _dual_run_case(still_wedge_mdbc, Float32;
            simtime = 0.02, output_each = 0.02, time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
        @test p1_sn.ID == p2_sn.ID
        @test maximum(norm.(p1_sn.Position .- p2_sn.Position)) < 5f-5
        @test maximum(abs.(p1_sn.Density .- p2_sn.Density)) < 5f-2

        # GPUDoublePosition (cell-relative PosCell across the cut)
        res1_dp, p1_dp, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.015, output_each = 0.015, GPUDoublePosition = true, GPURadialInteractions = true)
        res2_dp, p2_dp, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.015, output_each = 0.015, GPUDoublePosition = true, GPURadialInteractions = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
        @test p1_dp.ID == p2_dp.ID
        @test maximum(norm.(p1_dp.Position .- p2_dp.Position)) < 5e-5
        @test maximum(abs.(p1_dp.Density .- p2_dp.Density)) < 5f-2

        # MovingSquare2D: MotionDetails + PlanarShifting + LaminarSPS + ZeroGravityLinearDensityDiffusion
        res1_ms, p1_ms, _ = _dual_run_case(moving_square_2d, Float32;
            simtime = 0.015, output_each = 0.015)
        res2_ms, p2_ms, _ = _dual_run_case(moving_square_2d, Float32;
            simtime = 0.015, output_each = 0.015,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x))
        @test p1_ms.ID == p2_ms.ID
        @test maximum(norm.(p1_ms.Position .- p2_ms.Position)) < 1f-4
        @test maximum(norm.(p1_ms.Velocity .- p2_ms.Velocity)) < 2f-2

        # AntuonoDensityDiffusion + ConsistentShifting + Damping + ExternalForce + Clipped output + Measurements
        damp = DampingZone(SVector(1.1, 0.0), SVector(1.6, 0.0); rate = 2.0)
        extf = ExternalForce{2, Float32}(2; times = [0.0, 1.0],
            linear_acceleration = [SVector(0.5f0, 0.0f0), SVector(0.5f0, 0.0f0)])
        probe = MeasurementProbe("MidTank", (0.4, 0.2))
        meas = MeasurementConfig(; pressure_probes = [probe], velocity_probes = [probe])
        builder_adv = (T, s) -> _make_2d_dambreak_generated(T, s;
            shifting_mode = ConsistentShifting,
            kernel_output = StoreKernelOutput,
            diffusion = AntuonoDensityDiffusion())
        res1_a, p1_a, save1_a = _dual_run_case(builder_adv, Float32;
            simtime = 0.04, output_each = 0.02,
            GPUClipTimeStepToOutput = true, GPUTensileInstabilityControl = true,
            sim_damping = damp, sim_external_forces = extf, sim_measurements = meas)
        res2_a, p2_a, save2_a = _dual_run_case(builder_adv, Float32;
            simtime = 0.04, output_each = 0.02,
            GPUClipTimeStepToOutput = true, GPUTensileInstabilityControl = true,
            sim_damping = damp, sim_external_forces = extf, sim_measurements = meas,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.35))
        @test p1_a.ID == p2_a.ID
        @test isapprox(res1_a.final_state.time, 0.04; atol = 1e-6)
        @test isapprox(res2_a.final_state.time, 0.04; atol = 1e-6)
        @test maximum(norm.(p1_a.Position .- p2_a.Position)) < 2f-4
        @test maximum(abs.(p1_a.Density .- p2_a.Density)) < 2f-1
        @test maximum(abs.(p1_a.Kernel .- p2_a.Kernel)) < 2f-3
        m1 = joinpath(save1_a, "DualDamBreak2D.vtkhdf")
        m2 = joinpath(save2_a, "DualDamBreak2D.vtkhdf")
        @test isfile(m1) && isfile(m2)
        h5open(m1, "r") do f1
            h5open(m2, "r") do f2
                @test isapprox(read(f1["VTKHDF/PressureProbes/PointData/Pressure"]),
                               read(f2["VTKHDF/PressureProbes/PointData/Pressure"]); rtol = 1e-2, atol = 50.0)
                @test isapprox(read(f1["VTKHDF/VelocityProbes/PointData/Velocity"]),
                               read(f2["VTKHDF/VelocityProbes/PointData/Velocity"]); rtol = 1e-2, atol = 5e-3)
            end
        end
    end

    @testset "Fusion (GPUFusePredictor + GPUFuseCorrector) & CUDA Graphs (zero-sync K-step batches)" begin
        # 2D StillWedge DBC: full fusion + CUDA graph replay (both same_device and host_staged)
        res_s, p_s, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true)
        res_g1, p_g1, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1, transfer_mode = :auto))
        res_g2, p_g2, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1, transfer_mode = :host_staged))

        @test res_g1.configuration.effective.fuse_predictor == true
        @test res_g1.configuration.effective.fuse_corrector == true
        @test res_g1.configuration.effective.use_graph == true
        @test res_g1.configuration.execution.graph_batches > 0
        @test res_g1.configuration.execution.graph_capture_failures == 0
        @test res_g1.diagnostics.captured_graphs > 0
        @test res_g1.diagnostics.step_state_readbacks < res_g1.performance.steps ÷ 5
        @test res_g2.configuration.execution.graph_batches > 0
        @test res_g2.configuration.execution.graph_capture_failures == 0
        @test p_s.ID == p_g1.ID
        @test res_s.performance.steps == res_g1.performance.steps
        @test maximum(norm.(p_s.Position .- p_g1.Position)) < 5f-5
        @test maximum(abs.(p_s.Density .- p_g1.Density)) < 5f-2
        @test p_g1.Position == p_g2.Position
        @test p_g1.Velocity == p_g2.Velocity
        @test p_g1.Density == p_g2.Density

        # UpdatedMDBC + SimpleMDBC with full fusion + CUDA Graphs
        for BMode in (SimpleMDBC, UpdatedMDBC)
            builder = _still_wedge_with_mode(BMode)
            r1, pm1, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03,
                GPUFusePredictor = true, GPUFuseCorrector = true, GPUUseGraph = true)
            r2, pm2, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03,
                GPUFusePredictor = true, GPUFuseCorrector = true, GPUUseGraph = true,
                sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
            @test r2.configuration.effective.fuse_predictor == true
            @test r2.configuration.effective.fuse_corrector == true
            @test r2.configuration.effective.use_graph == true
            @test r2.configuration.execution.graph_batches > 0
            @test r2.configuration.execution.graph_capture_failures == 0
            @test pm1.ID == pm2.ID
            @test maximum(norm.(pm1.Position .- pm2.Position)) < 5f-5
            @test maximum(abs.(pm1.Density .- pm2.Density)) < 5f-2
        end

        # 3D DamBreak + SingleNeighbor with fused corrector + CUDA Graphs
        r3_s, p3_s, _ = _dual_run_case(dambreak_3d, Float32; simtime = 0.02, output_each = 0.02,
            time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true, GPUFuseCorrector = true, GPUUseGraph = true,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true)
        r3_d, p3_d, _ = _dual_run_case(dambreak_3d, Float32; simtime = 0.02, output_each = 0.02,
            time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true, GPUFuseCorrector = true, GPUUseGraph = true,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true,
            sim_dual = DualGPUConfig(devices = (0, 0), transfer_mode = :host_staged))
        @test r3_d.configuration.effective.fuse_corrector == true
        @test r3_d.configuration.effective.use_graph == true
        @test r3_d.configuration.execution.graph_batches > 0
        @test r3_d.configuration.execution.graph_capture_failures == 0
        @test r3_d.diagnostics.step_state_readbacks < r3_d.performance.steps ÷ 5
        @test p3_s.ID == p3_d.ID
        @test maximum(norm.(p3_s.Position .- p3_d.Position)) < 5f-5
        @test maximum(abs.(p3_s.Density .- p3_d.Density)) < 1f-1
    end

    if length(CUDA.devices()) >= 2
        @testset "Real Dual-GPU hardware (devices = (0, 1))" begin
            link_hw = benchmark_dual_gpu_link(; devices = (0, 1), bytes = 4 * 1024^2, rounds = 3)
            @test !link_hw.same_device
            @test link_hw.devices == (0, 1)
            @test isfinite(link_hw.bidirectional_host_staged_gb_s)

            res1, p1, _ = _dual_run_case(dambreak_3d, Float32;
                simtime = 0.02, output_each = 0.02,
                GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
                GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                GPUSphericalRowClip = true, GPUPackVelRho = true)
            for tmode in (:auto, :host_staged)
                res2, p2, _ = _dual_run_case(dambreak_3d, Float32;
                    simtime = 0.02, output_each = 0.02,
                    GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
                    GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                    GPUSphericalRowClip = true, GPUPackVelRho = true,
                    sim_dual = DualGPUConfig(devices = nothing, transfer_mode = tmode))
                @test res2.diagnostics.dual_gpu.devices == (0, 1)
                @test !res2.diagnostics.dual_gpu.same_device
                @test res2.configuration.effective.fuse_predictor == true
                @test res2.configuration.effective.fuse_corrector == true
                @test res2.configuration.effective.use_graph == true
                @test res2.configuration.execution.graph_batches > 0
                @test res2.configuration.execution.graph_capture_failures == 0
                @test p1.ID == p2.ID
                @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
                @test maximum(abs.(p1.Density .- p2.Density)) < 1f-1
            end
        end
    end
end
