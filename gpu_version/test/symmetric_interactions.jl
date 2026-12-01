using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra

@testset "Newton's 3rd law symmetric half-stencil interactions" begin
    @testset "Effective configuration capabilities and fallbacks" begin
        consts = SimulationConstants{Float32}(dx = 0.02, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); dx = consts.dx)
        diff = LinearDensityDiffusion()
        visc = ArtificialViscosity()

        meta_ok = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "SymOK", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUSymmetricInteractions = true,
            TimeSteppingMode = SymplecticTimeStepping(),
        )
        cfg = effective_configuration(meta_ok, kern, diff, visc; particle_count = 3027)
        @test cfg.requested.symmetric_interactions == true
        @test cfg.capabilities.symmetric_interactions == true
        @test cfg.effective.symmetric_interactions == true
        @test cfg.effective.interaction_kernel === :symmetric_interaction_kernel!
        @test cfg.effective.partitioned_cell_list == false
        @test cfg.effective.fuse_predictor == false
        @test cfg.effective.short_row_bit_walk == false

        # Fallback: requires GPURadialInteractions = true
        meta_norad = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "SymNoRad", SaveLocation = tempdir(),
            GPURadialInteractions = false, GPUSymmetricInteractions = true,
        )
        cfg_norad = effective_configuration(meta_norad, kern, diff, visc; particle_count = 100)
        @test cfg_norad.effective.symmetric_interactions == false
        @test any(f -> f.option === :GPUSymmetricInteractions && f.reason === :requires_radial_interactions, cfg_norad.fallbacks)

        # Fallback: requires Float32 positions (not GPUDoublePosition)
        meta_dbl = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "SymDbl", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUSymmetricInteractions = true, GPUDoublePosition = true,
        )
        cfg_dbl = effective_configuration(meta_dbl, kern, diff, visc; particle_count = 100)
        @test cfg_dbl.effective.symmetric_interactions == false
        @test any(f -> f.option === :GPUSymmetricInteractions && f.reason === :requires_float32_positions, cfg_dbl.fallbacks)

        # Fallback: requires GPUCellSubdivision == 1
        meta_r2 = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "SymR2", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUSymmetricInteractions = true, GPUCellSubdivision = 2,
        )
        cfg_r2 = effective_configuration(meta_r2, kern, diff, visc; particle_count = 100)
        @test cfg_r2.effective.symmetric_interactions == false
        @test any(f -> f.option === :GPUSymmetricInteractions && f.reason === :requires_uniform_reach_one_grid, cfg_r2.fallbacks)

        # Fallback: LaminarSPS not supported
        cfg_sps = effective_configuration(meta_ok, kern, diff, LaminarSPS(); particle_count = 100)
        @test cfg_sps.capabilities.symmetric_interactions == false
        @test cfg_sps.effective.symmetric_interactions == false
        @test any(f -> f.option === :GPUSymmetricInteractions && f.reason === :unsupported_kernel_or_models, cfg_sps.fallbacks)
    end

    if CUDA.functional()
        @testset "2D single-step force/dρdt parity across models and Rx" begin
            T = Float32
            consts = SimulationConstants{T}(dx = 0.02, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
            kern = SPHKernelInstance{2, T}(WendlandC2(); dx = consts.dx)

            # Build a non-trivial 2D fluid + fixed wall patch with varied velocities, densities, and a Frozen particle
            wall_pos = SVector{2, Float64}[SVector(x, 0.0) for x in 0.0:0.02:0.30]
            append!(wall_pos, [SVector(x, -0.02) for x in 0.0:0.02:0.30])
            fluid_pos = SVector{2, Float64}[SVector(x, y) for x in 0.02:0.02:0.28 for y in 0.02:0.02:0.22]
            fluid_rho = T[1000.0f0 + 1.5f0 * Float32(0.24 - p[2]) + 0.3f0 * sin(10.0f0 * Float32(p[1])) for p in fluid_pos]
            fluid_vel = SVector{2, T}[SVector(0.4f0 * sin(8.0f0 * Float32(p[2])), -0.3f0 * cos(7.0f0 * Float32(p[1]))) for p in fluid_pos]
            geom = [
                SPHGeometry{2, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]

            for rx in (1, 2, 4), bf in (true, false),
                (diff_m, visc_m) in (
                    (LinearDensityDiffusion(), ArtificialViscosity()),
                    (LinearDensityDiffusion(), ArtificialViscosity(; boundary_factor = 0.25)),
                    (ZeroGravityLinearDensityDiffusion(), Laminar()),
                    (ZeroDensityDiffusion(), ZeroViscosity()),
                )
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "Sym2DUnit", SaveLocation = tempdir(),
                    GPUDoublePosition = false, GPUOriginShift = true,
                    GPURadialInteractions = true, GPUSymmetricInteractions = true,
                    GPUBoundaryForces = bf, GPUCellSubdivision = 1, GPUXCellSubdivision = rx,
                )
                parts = AllocateDataStructures(geom, meta)
                nw = length(wall_pos)
                parts.Velocity[(nw + 1):end] .= fluid_vel
                # Mark one particle Frozen to test FrozenParticles = Val(true) handling
                parts.Type[1] = Frozen
                gpu = SPHExampleGPU.SPHCellList.upload_particles(parts, meta)
                cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{2, T}(length(gpu); reach = 1, x_reach = rx)
                sup = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, T}(gpu, meta; kernel = kern, symmetric_interactions = true)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹; support = sup, kernel = kern)
                step_h = SPHExampleGPU.GPUStepState.HostStep{T}(0.0004f0, 0.0)

                # Reference gather
                SPHExampleGPU.GPUKernels.launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
                    gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID,
                    SPHExampleGPU.GPUCellGrid.kernel_grid(cl), step_h,
                    diff_m, visc_m, kern, consts, Val(false), Val(false);
                    threads = 128, lanes = Val(4), boundary_forces = Val(bf),
                    radial = Val(true), fastmath = true, always_inline = true,
                    frozen_particles = Val(true),
                )
                CUDA.synchronize()
                ref_acc = Array(gpu.Acceleration)
                ref_dr = Array(sup.dρdtI)

                # Symmetric N3L
                fill!(sup.N3LAcc, zero(SVector{2, T}))
                fill!(sup.dρdtI, zero(T))
                SPHExampleGPU.GPUKernels.launch_symmetric_interactions!(
                    sup.N3LAcc, sup.dρdtI, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl), step_h,
                    diff_m, visc_m, kern, consts;
                    boundary_forces = Val(bf), frozen_particles = Val(true),
                    fastmath = true, always_inline = true,
                )
                CUDA.synchronize()
                sym_acc = Array(sup.N3LAcc)
                sym_dr = Array(sup.dρdtI)

                max_acc = maximum(i -> norm(sym_acc[i] - ref_acc[i]), eachindex(ref_acc))
                max_dr = maximum(i -> abs(sym_dr[i] - ref_dr[i]), eachindex(ref_dr))
                acc_scale = max(1.0f0, maximum(norm, ref_acc))
                dr_scale = max(1.0f0, maximum(abs, ref_dr))
                @test max_acc <= 2.0f-5 * acc_scale
                @test max_dr <= 2.0f-5 * dr_scale
                # Frozen particle must stay zero
                fz_idx = findfirst(==(Frozen), Array(gpu.Type))
                @test iszero(sym_acc[fz_idx]) && iszero(sym_dr[fz_idx])
            end
        end

        @testset "3D single-step force/dρdt parity (canonical VelRho4 + AccRate)" begin
            T = Float32
            consts = SimulationConstants{T}(3; dx = 0.02, c₀ = 33.14, α = 0.1, CFL = 0.2)
            kern = SPHKernelInstance{3, T}(WendlandC2(); dx = consts.dx)
            wall_pos = SVector{3, Float64}[SVector(x, y, 0.0) for x in 0.0:0.02:0.12 for y in 0.0:0.02:0.12]
            fluid_pos = SVector{3, Float64}[SVector(x, y, z) for x in 0.02:0.02:0.10 for y in 0.02:0.02:0.10 for z in 0.02:0.02:0.10]
            fluid_rho = T[1000.0f0 + 2.0f0 * Float32(0.12 - p[3]) + 0.4f0 * sin(12.0f0 * Float32(p[1])) for p in fluid_pos]
            fluid_vel = SVector{3, T}[SVector(0.3f0 * sin(9.0f0 * Float32(p[2])), -0.2f0 * cos(8.0f0 * Float32(p[3])), 0.15f0 * sin(7.0f0 * Float32(p[1]))) for p in fluid_pos]
            geom = [
                SPHGeometry{3, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]
            for bf in (true, false)
                meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "Sym3DUnit", SaveLocation = tempdir(),
                    GPUDoublePosition = false, GPUOriginShift = true,
                    GPURadialInteractions = true, GPUSymmetricInteractions = true,
                    GPUBoundaryForces = bf, GPUCellSubdivision = 1, GPUXCellSubdivision = 4,
                )
                parts = AllocateDataStructures(geom, meta)
                parts.Velocity[(length(wall_pos) + 1):end] .= fluid_vel
                gpu = SPHExampleGPU.SPHCellList.upload_particles(parts, meta)
                cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{3, T}(length(gpu); reach = 1, x_reach = 4)
                sup = SPHExampleGPU.SPHCellList.GPUSupportArrays{3, T}(gpu, meta; kernel = kern, symmetric_interactions = true)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹; support = sup, kernel = kern)
                step_h = SPHExampleGPU.GPUStepState.HostStep{T}(0.0002f0, 0.0)
                vr = SPHExampleGPU.SPHCellList.accepted_vel_rho(gpu)

                SPHExampleGPU.GPUKernels.launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
                    gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID,
                    SPHExampleGPU.GPUCellGrid.kernel_grid(cl), step_h,
                    LinearDensityDiffusion(), ArtificialViscosity(), kern, consts, Val(false), Val(false);
                    threads = 128, lanes = Val(4), boundary_forces = Val(bf),
                    radial = Val(true), fastmath = true, always_inline = true,
                    frozen_particles = Val(false), vel_rho = vr,
                )
                CUDA.synchronize()
                ref_acc = Array(gpu.Acceleration)
                ref_dr = Array(sup.dρdtI)

                fill!(sup.N3LAcc, zero(SVector{3, T}))
                fill!(sup.dρdtI, zero(T))
                SPHExampleGPU.GPUKernels.launch_symmetric_interactions!(
                    sup.N3LAcc, sup.dρdtI, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl), step_h,
                    LinearDensityDiffusion(), ArtificialViscosity(), kern, consts;
                    boundary_forces = Val(bf), frozen_particles = Val(false),
                    fastmath = true, always_inline = true, vel_rho = vr,
                )
                CUDA.synchronize()
                sym_acc = Array(sup.N3LAcc)
                sym_dr = Array(sup.dρdtI)

                max_acc = maximum(i -> norm(sym_acc[i] - ref_acc[i]), eachindex(ref_acc))
                max_dr = maximum(i -> abs(sym_dr[i] - ref_dr[i]), eachindex(ref_dr))
                acc_scale = max(1.0f0, maximum(norm, ref_acc))
                dr_scale = max(1.0f0, maximum(abs, ref_dr))
                @test max_acc <= 2.0f-5 * acc_scale
                @test max_dr <= 2.0f-5 * dr_scale
            end
        end

        @testset "End-to-end 2D Symplectic, SingleNeighbor, Acceleration output, and GPUWorkspace reuse" begin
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

            function run_case(sym::Bool, scheme; workspace = nothing, sim_time = 0.15)
                dir = mktempdir()
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "SymE2E", SaveLocation = dir,
                    SimulationTime = sim_time, OutputTimes = sim_time / 3,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPUDoublePosition = false, GPUOriginShift = true,
                    GPURadialInteractions = true, GPUSymmetricInteractions = sym,
                    GPUShortRowBitWalk = false,
                    OutputVariables = ["Velocity", "Density", "Pressure", "Acceleration", "ID", "Type", "GroupMarker"],
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimWorkspace = workspace,
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = kern, SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = scheme,
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                return res
            end

            for scheme in (SymplecticTimeStepping(), SingleNeighborTimeStepping())
                rb = run_case(false, scheme)
                rs = run_case(true, scheme)
                @test rs.configuration.effective.symmetric_interactions == true
                @test rs.configuration.effective.interaction_kernel === :symmetric_interaction_kernel!
                @test rs.configuration.execution.graph_batches > 0
                @test rs.configuration.execution.graph_capture_failures == 0
                @test abs(rs.performance.steps - rb.performance.steps) <= 1

                pb = rb.final_state.particles; ps = rs.final_state.particles
                ib = sortperm(pb.ID); is = sortperm(ps.ID)
                @test pb.ID[ib] == ps.ID[is]
                @test all(isfinite, ps.Density) && all(>(0.0f0), ps.Density)
                @test all(v -> all(isfinite, v), ps.Velocity)
                @test all(a -> all(isfinite, a), ps.Acceleration)
                # Acceleration must be properly preserved on final state (not zeroed by N3L consume!)
                @test maximum(norm, ps.Acceleration) > 0.1f0
                @test maximum(k -> norm(pb.Position[ib[k]] - ps.Position[is[k]]), eachindex(ib)) < 5e-4
                @test maximum(k -> abs(pb.Density[ib[k]] - ps.Density[is[k]]), eachindex(ib)) < 0.05f0
            end

            # GPUWorkspace reuse with GPUSymmetricInteractions = true
            ws = GPUWorkspace()
            r1 = run_case(true, SymplecticTimeStepping(); workspace = ws, sim_time = 0.05)
            r2 = run_case(true, SymplecticTimeStepping(); workspace = ws, sim_time = 0.05)
            @test r1.diagnostics.workspace_reused == false
            @test r2.diagnostics.workspace_reused == true
            @test ws.runs == 2 && ws.reuses == 1
            empty!(ws)
        end
    end
end
