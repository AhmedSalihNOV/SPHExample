module ConsistentShiftingTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra
using Statistics

@testset "ConsistentShifting type parameters and validation" begin
    @test ConsistentShifting <: ShiftingMode
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_fraction(ConsistentShifting) == 0.5
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_strength(ConsistentShifting) == 2.0
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_repulsion(ConsistentShifting) == 0.2
    cs_custom = ConsistentShifting(0.25; strength = 1.5, repulsion = 0.0)
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_fraction(typeof(cs_custom)) == 0.25
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_strength(typeof(cs_custom)) == 1.5
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_repulsion(typeof(cs_custom)) == 0.0
    @test_throws ArgumentError ConsistentShifting(-0.1)
    @test_throws ArgumentError ConsistentShifting(0.5; strength = -1.0)
    @test_throws ArgumentError ConsistentShifting(0.5; repulsion = -0.1)

    meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "ConsistentMeta",
        SaveLocation = tempdir(),
        GPUTensileInstabilityControl = true,
        GPURadialInteractions = true,
        GPUSymmetricInteractions = true,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
    )
    c = SimulationConstants{Float32}(2; dx = 0.02, c₀ = 20.0, g = 0.0)
    k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
    cfg = effective_configuration(meta, k, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
    @test !cfg.effective.symmetric_interactions
    @test !cfg.effective.fuse_predictor
    @test !cfg.effective.fuse_corrector
    @test cfg.effective.tensile_instability_control
end

if CUDA.functional()
    @testset "ConsistentShifting exact ALE pair-flux parity (2D/3D, Float32/Float64, partitioned/unpartitioned)" begin
        for D in (2, 3), T in (Float32, Float64), partitioned in (false, true)
            c = SimulationConstants{T}(D; dx = T(0.05), ρ₀ = T(1000.0), c₀ = T(20.0), g = zero(T), α = zero(T))
            k = SPHKernelInstance{D, T}(WendlandC2(); h = T(1.5 * 0.05))
            p1 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.50 : 0.50, D))
            p2 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.54 : 0.50, D))
            p3 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.46 : 0.50, D))
            v1 = SVector{D, T}(ntuple(d -> d == 1 ? T(0.8) : T(-0.2), D))
            v2 = SVector{D, T}(ntuple(d -> d == 1 ? T(-0.3) : T(0.5), D))
            v3 = zero(SVector{D, T})
            geom = [
                SPHGeometry{D, T}(Particles = particle_struct_array([p1, p2], c.ρ₀; Velocity = [v1, v2], Density = T[992, 1009]), GroupMarker = 1, Type = Fluid),
                SPHGeometry{D, T}(Particles = particle_struct_array([p3], c.ρ₀; Velocity = [v3], Density = T[1004]), GroupMarker = 2, Type = Fixed),
            ]
            meta = SimulationMetaData{D, T, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "ALEPair",
                SaveLocation = tempdir(),
                GPUPartitionedCellList = partitioned,
                GPUBoundaryForces = false,
                GPUInteractionFastMath = false,
                GPUDoublePosition = true,
            )
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host, meta)
            cl = CellListWorkspace{D, Float64}(length(gpu); reach = 1, x_reach = 1, partitioned = partitioned)
            sup = GPUSupportArrays{D, T}(gpu, meta; kernel = k, partitioned_images = false)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)

            typ = Array(gpu.Type)
            sv_host = [typ[i] == Fluid ? SVector{D, T}(ntuple(d -> T(0.15 * i - 0.05 * d), D)) : zero(SVector{D, T}) for i in eachindex(typ)]
            copyto!(sup.ShiftVelocity, sv_host)

            function eval_pair(sv_arg)
                fill!(gpu.Acceleration, zero(SVector{D, T}))
                fill!(sup.dρdtI, zero(T))
                fill!(sup.∇Cᵢ, zero(SVector{D, T}))
                launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient,
                    sup.∇Cᵢ, sup.∇◌rᵢ, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl),
                    HostStep(T(0.001), zero(T)),
                    ZeroDensityDiffusion(), ZeroViscosity(), k, c, Val(false), Val(ConsistentShifting);
                    lanes = Val(1), boundary_forces = Val(false), fastmath = false,
                    pos_cells = sup.PosCells,
                    wall_cell_start = partitioned ? SPHExampleGPU.GPUCellGrid.wall_cell_start(cl) : nothing,
                    wall_row_mask = partitioned ? SPHExampleGPU.GPUCellGrid.wall_row_mask(cl) : nothing,
                    n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
                    n_fluid = partitioned ? cl.n_fluid : nothing,
                    tensile_instability_control = Val(true),
                    shift_velocity = sv_arg,
                )
                return Array(sup.dρdtI), Array(gpu.Acceleration), Array(sup.∇Cᵢ)
            end

            dr_base, acc_base, gc_base = eval_pair(nothing)
            dr_ale, acc_ale, gc_ale = eval_pair(sup.ShiftVelocity)

            pos = Array(gpu.Position)
            vel = Array(gpu.Velocity)
            rho = Array(gpu.Density)
            inv_W_dx = inv(Wᵢⱼ(k, c.dx * k.h⁻¹))
            tol = T === Float32 ? 1e-4 : 1e-11
            for i in eachindex(pos)
                @test gc_ale[i] ≈ gc_base[i] rtol = tol atol = tol
                if typ[i] == Fluid
                    d_dr = zero(T)
                    d_acc = zero(SVector{D, T})
                    gc_ref = zero(SVector{D, T})
                    for j in eachindex(pos)
                        i == j && continue
                        xij = SVector{D, T}(pos[i] - pos[j])
                        d2 = dot(xij, xij)
                        0 < d2 <= k.H² || continue
                        q = sqrt(d2) * k.h⁻¹
                        gW = ∇Wᵢⱼ(k, q, xij)
                        Vj = c.m₀ / rho[j]
                        wr = Wᵢⱼ(k, q) * inv_W_dx
                        gc_ref += ((one(T) + T(0.2) * wr^4) * Vj) * gW
                        d_dr += (rho[i] * dot(sv_host[i] - sv_host[j], gW) + dot(rho[j] * sv_host[j] + rho[i] * sv_host[i], gW)) * Vj
                        d_acc += (c.m₀ / rho[i]) * (vel[j] - vel[i]) * dot(sv_host[j], gW)
                    end
                    @test gc_ale[i] ≈ gc_ref rtol = tol atol = tol
                    @test (dr_ale[i] - dr_base[i]) ≈ d_dr rtol = tol atol = tol
                    @test (acc_ale[i] - acc_base[i]) ≈ d_acc rtol = tol atol = tol
                else
                    # Wall targets keep standard Lagrangian continuity and forces.
                    @test dr_ale[i] == dr_base[i]
                    @test acc_ale[i] == acc_base[i]
                end
            end
        end
    end

    @testset "ConsistentShifting eliminates density pumping on periodic Taylor-Green vortex (Symplectic & SingleNeighbor)" begin
        N = 40; dx = 1.0 / N; ρ0 = 1000.0; c0 = 10.0; ν = 0.01; T_end = 0.5
        pos = SVector{2, Float64}[]; vel = SVector{2, Float32}[]; rho = Float32[]
        for j in 0:N-1, i in 0:N-1
            x = (i + 0.5) * dx; y = (j + 0.5) * dx
            u = sin(2π * x) * cos(2π * y); v = -cos(2π * x) * sin(2π * y)
            p = 0.25 * ρ0 * (cos(4π * x) + cos(4π * y))
            push!(pos, SVector(x, y)); push!(vel, SVector{2, Float32}(u, v))
            push!(rho, Float32(ρ0 * (1.0 + 7.0 * p / (ρ0 * c0^2))^(1 / 7)))
        end
        c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = ρ0, g = 0.0, c₀ = c0, ν₀ = ν, α = 0.0, δᵩ = 0.1, CFL = 0.2)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(2.0 * dx))
        geom = [SPHGeometry{2, Float32}(Particles = particle_struct_array(pos, c.ρ₀; Velocity = vel, Density = rho), GroupMarker = 1, Type = Fluid)]

        function run_case(::Type{S}, scheme; use_graph::Bool = true, use_images::Bool = true) where {S <: ShiftingMode}
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, S, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "CSRun", SaveLocation = save, SimulationTime = T_end, OutputTimes = T_end,
                    Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)), GPUDoublePosition = true,
                    GPUTensileInstabilityControl = (S <: ConsistentShifting),
                    GPUPeriodicImages = use_images, GPUUseGraph = use_graph,
                    VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
                )
                host = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(save)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(),
                            SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(), SimTimeStepping = scheme)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                pts = res.final_state.particles
                p_vals = [Float64(EquationOfStateGamma7(r, c.c₀, c.ρ₀)) for r in pts.Density]
                p_ex = [0.25 * ρ0 * (cos(4π * p[1]) + cos(4π * p[2])) * exp(-16π^2 * ν * T_end) for p in pts.Position]
                return (; res, mean_rho = mean(Float64, pts.Density), p_rmse = sqrt(mean((p_vals .- p_ex) .^ 2)))
            end
        end

        planar = run_case(PlanarShifting, SymplecticTimeStepping())
        ale_sym = run_case(ConsistentShifting, SymplecticTimeStepping(); use_graph = true, use_images = true)
        ale_nograph = run_case(ConsistentShifting, SymplecticTimeStepping(); use_graph = false, use_images = true)
        ale_sn = run_case(ConsistentShifting, SingleNeighborTimeStepping(); use_graph = true, use_images = true)

        @test ale_sym.res.final_state.complete && ale_sym.res.diagnostics.frozen_particles == 0
        @test ale_nograph.res.final_state.complete && ale_sn.res.final_state.complete
        # Consistent ALE shifting collapses density pumping and pressure RMSE by >3x vs PlanarShifting.
        @test abs(ale_sym.mean_rho - ρ0) < 0.25 * abs(planar.mean_rho - ρ0)
        @test ale_sym.p_rmse < 0.35 * planar.p_rmse
        @test ale_nograph.mean_rho == ale_sym.mean_rho
        @test abs(ale_sn.mean_rho - ρ0) < 0.35 * abs(planar.mean_rho - ρ0)

        # DualSPHysicsSymplectic must reject ConsistentShifting explicitly.
        mktempdir() do save
            meta_dual = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CSDualReject", SaveLocation = save, SimulationTime = 0.01, OutputTimes = 0.01,
                VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
            )
            host_dual = AllocateDataStructures(geom, meta_dual)
            logger_dual = SimulationLogger(save)
            try
                @test_throws ArgumentError RunSimulation(SimGeometry = geom, SimMetaData = meta_dual, SimConstants = c, SimKernel = k,
                    SimLogger = logger_dual, SimParticles = host_dual, SimViscosity = Laminar(),
                    SimDensityDiffusion = ZeroDensityDiffusion(), SimTimeStepping = DualSPHysicsSymplectic())
            finally
                isopen(logger_dual.LoggerIo) && close(logger_dual.LoggerIo)
            end
        end
    end
end

end
