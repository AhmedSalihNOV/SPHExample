module TensileInstabilityControlTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra

@testset "TIC metadata defaults and effective configuration" begin
    meta_default = SimulationMetaData{2, Float32}(SimulationName = "TICDefault", SaveLocation = tempdir())
    @test !meta_default.GPUTensileInstabilityControl

    meta_tic = SimulationMetaData{2, Float32}(
        SimulationName = "TICEnabled",
        SaveLocation = tempdir(),
        GPUTensileInstabilityControl = true,
        GPURadialInteractions = true,
        GPUSymmetricInteractions = true,
    )
    @test meta_tic.GPUTensileInstabilityControl
    c = SimulationConstants{Float32}(2; dx = 0.02, c₀ = 20.0, g = 0.0)
    k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
    cfg = effective_configuration(meta_tic, k, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
    @test cfg.requested.tensile_instability_control
    @test cfg.effective.tensile_instability_control
    @test !cfg.effective.symmetric_interactions
    @test any(fb -> fb.option === :GPUSymmetricInteractions && fb.reason === :unsupported_tic, cfg.fallbacks)
end

if CUDA.functional()
    @testset "TIC exact pair-force parity across all interaction kernels" begin
        for D in (2, 3), T in (Float32, Float64), partitioned in (false, true), unified in (false, true)
            (unified && !partitioned) && continue
            c = SimulationConstants{T}(D; dx = T(0.05), ρ₀ = T(1000.0), c₀ = T(20.0), g = zero(T), α = zero(T))
            k = SPHKernelInstance{D, T}(WendlandC2(); h = T(1.5 * 0.05))
            # Particle 1: Fluid with P₁ < 0 (ρ₁ = 990)
            # Particle 2: Fluid with P₂ > 0 (ρ₂ = 1010)
            # Particle 3: Fixed wall with P₃ > 0 (ρ₃ = 1005)
            p1 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.50 : 0.50, D))
            p2 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.54 : 0.50, D))
            p3 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.46 : 0.50, D))
            geom = [
                SPHGeometry{D, T}([p1, p2]; Density = T[990, 1010], GroupMarker = 1, Type = Fluid),
                SPHGeometry{D, T}([p3]; Density = T[1005], GroupMarker = 2, Type = Fixed),
            ]
            meta = SimulationMetaData{D, T}(
                SimulationName = "TICPair",
                SaveLocation = tempdir(),
                GPUPartitionedCellList = partitioned,
                GPUBoundaryForces = !unified,
                GPUInteractionFastMath = false,
                GPUDoublePosition = true,
            )
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host, meta)
            cl = CellListWorkspace{D, Float64}(length(gpu); reach = 1, x_reach = 1, partitioned = partitioned)
            sup = GPUSupportArrays{D, T}(gpu, meta; kernel = k, partitioned_images = false)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)

            function eval_acc(tic_val::Val)
                fill!(gpu.Acceleration, zero(SVector{D, T}))
                fill!(sup.dρdtI, zero(T))
                launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient,
                    sup.∇Cᵢ, sup.∇◌rᵢ, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl),
                    HostStep(T(0.001), zero(T)),
                    ZeroDensityDiffusion(), ZeroViscosity(), k, c, Val(false), Val(false);
                    lanes = Val(1), boundary_forces = Val(!unified), fastmath = false,
                    pos_cells = sup.PosCells,
                    wall_cell_start = partitioned ? SPHExampleGPU.GPUCellGrid.wall_cell_start(cl) : nothing,
                    wall_row_mask = partitioned ? SPHExampleGPU.GPUCellGrid.wall_row_mask(cl) : nothing,
                    n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
                    n_fluid = partitioned ? cl.n_fluid : nothing,
                    stationary_walls = Val(unified),
                    tensile_instability_control = tic_val,
                )
                return Array(gpu.Acceleration)
            end

            acc_std = eval_acc(Val(false))
            acc_tic = eval_acc(Val(true))
            pos = Array(gpu.Position)
            rho = Array(gpu.Density)
            typ = Array(gpu.Type)
            ids = Array(gpu.ID)

            tol = T === Float32 ? 1e-4 : 1e-11
            for i in eachindex(pos)
                Pi = EquationOfStateGamma7(rho[i], c.c₀, c.ρ₀)
                expected_tic = zero(SVector{D, T})
                expected_std = zero(SVector{D, T})
                for j in eachindex(pos)
                    i == j && continue
                    xij = SVector{D, T}(pos[i] - pos[j])
                    d2 = dot(xij, xij)
                    0 < d2 <= k.H² || continue
                    gW = ∇Wᵢⱼ(k, sqrt(d2) * k.h⁻¹, xij)
                    Pj = EquationOfStateGamma7(rho[j], c.c₀, c.ρ₀)
                    expected_std += -c.m₀ * (Pi + Pj) / (rho[i] * rho[j]) * gW
                    Pi_eff = (typ[i] == Fluid && Pi < zero(T)) ? -Pi : Pi
                    expected_tic += -c.m₀ * (Pi_eff + Pj) / (rho[i] * rho[j]) * gW
                end
                if typ[i] == Fluid
                    @test acc_std[i] ≈ expected_std rtol = tol atol = tol
                    @test acc_tic[i] ≈ expected_tic rtol = tol atol = tol
                    if Pi >= zero(T)
                        @test acc_tic[i] == acc_std[i]
                    else
                        @test !(acc_tic[i] ≈ acc_std[i])
                    end
                elseif !unified
                    # Wall targets keep physical Pᵢ + Pⱼ under TIC.
                    @test acc_tic[i] == acc_std[i]
                end
            end
        end
    end

    @testset "TIC end-to-end GPU run and unsupported scheme guard" begin
        N = 24; dx = 1.0 / N; ρ0 = 1000.0; c0 = 10.0; ν = 0.01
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

        mktempdir() do save
            meta = SimulationMetaData{2, Float32, PlanarShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "TICRun", SaveLocation = save, SimulationTime = 0.05, OutputTimes = 0.05,
                Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)), GPUDoublePosition = true,
                GPUTensileInstabilityControl = true, GPUUseGraph = true,
                VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
            )
            host = AllocateDataStructures(geom, meta)
            logger = SimulationLogger(save)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                        SimLogger = logger, SimParticles = host, SimViscosity = Laminar(),
                        SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping())
                end
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.final_state.complete
            @test res.configuration.effective.tensile_instability_control
            @test res.diagnostics.frozen_particles == 0
            @test all(isfinite, res.final_state.particles.Density)

            # DualSPHysicsSymplectic must reject TIC explicitly.
            meta_dual = SimulationMetaData{2, Float32}(
                SimulationName = "TICDualReject", SaveLocation = save, SimulationTime = 0.01, OutputTimes = 0.01,
                GPUTensileInstabilityControl = true, VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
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
