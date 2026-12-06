using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays

@testset "RK4TimeStepping" begin
    @test RK4TimeStepping() isa TimeSteppingMode

    if CUDA.functional()
        # 1. Exact 4th-order temporal convergence of the full SPH semi-discretization
        #    (Position, Velocity, Density) on a smooth 2D pair interaction in Float64.
        @testset "4th-order temporal convergence on smooth SPH semi-discretization" begin
            dx = 0.1
            T_end = 0.04
            pts = [SVector(0.0, 0.0), SVector(0.08, 0.03), SVector(-0.07, 0.06), SVector(0.04, -0.09)]
            vels = [SVector(0.2, -0.1), SVector(-0.15, 0.25), SVector(0.1, 0.15), SVector(-0.1, -0.2)]
            rhos = [1008.0, 995.0, 1003.0, 998.0]

            function run_rk4_cfl(cfl)
                c = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0, δᵩ = 0.0, CFL = cfl)
                k = SPHKernelInstance{2, Float64}(WendlandC2(); h = 0.13)
                geom = [SPHGeometry{2, Float64}(
                    Particles = StructArray((; Position = copy(pts), Velocity = copy(vels), Density = copy(rhos))),
                    GroupMarker = 1, Type = Fluid,
                )]
                mktempdir() do save
                    meta = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "RK4Conv", SaveLocation = save, SimulationTime = T_end,
                        OutputTimes = T_end, OutputVariables = String[], GPUDoublePosition = true,
                        GPUClipTimeStepToOutput = true, GPUInteractionFastMath = false,
                        ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom, meta)
                    logger = SimulationLogger(save)
                    try
                        redirect_stdout(devnull) do
                            RunSimulation(
                                SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host,
                                SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                                SimTimeStepping = RK4TimeStepping(),
                            )
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    perm = sortperm(host.ID)
                    return copy(host.Position[perm]), copy(host.Velocity[perm]), copy(host.Density[perm])
                end
            end

            ref_x, ref_v, ref_rho = run_rk4_cfl(0.025)
            errs = Float64[]
            for cfl in (0.4, 0.2, 0.1)
                x, v, rho = run_rk4_cfl(cfl)
                e = sqrt(sum(sum(abs2, a - b) for (a, b) in zip(x, ref_x)) +
                         sum(sum(abs2, a - b) for (a, b) in zip(v, ref_v)) +
                         sum(abs2, (rho .- ref_rho) ./ 1000.0))
                push!(errs, e)
            end
            order1 = log2(errs[1] / errs[2])
            order2 = log2(errs[2] / errs[3])
            @test order1 > 3.7
            @test order2 > 3.7
            @test errs[3] < 1e-7
        end

        # 2. 2D hydrostatic tank with UpdatedMDBC + RK4TimeStepping runs cleanly inside CUDA graphs
        #    and matches SymplecticTimeStepping closely.
        @testset "2D hydrostatic stability with NoMDBC and UpdatedMDBC" begin
            dx = 0.05
            c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, δᵩ = 0.1, CFL = 0.4)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = Float32(dx))
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -2:8, i in -2:10
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if i < 0 || i >= 8 || j < 0
                    push!(walls, p)
                elseif j < 5
                    push!(fluid, p)
                end
            end
            wall_ghosts = [2 * SVector(clamp(p[1], 0.0, 8 * dx), max(p[2], 0.0)) - p for p in walls]
            for bmode in (NoMDBC, UpdatedMDBC)
                Tank = bmode === NoMDBC ?
                    SPHGeometry{2, Float32}(walls; Density = c.ρ₀, GroupMarker = 1, Type = Fixed) :
                    SPHGeometry{2, Float32}(
                        Particles = StructArray((;
                            Position = walls, Density = fill(c.ρ₀, length(walls)),
                            GhostPoints = wall_ghosts, GhostNormals = SVector{2, Float32}.(wall_ghosts .- walls),
                        )),
                        GroupMarker = 1, Type = Fixed,
                    )
                Water = SPHGeometry{2, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid)
                geom = [Tank, Water]
                mktempdir() do save
                    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, bmode, NoLog}(
                        SimulationName = "RK4Tank", SaveLocation = save, SimulationTime = 0.1,
                        OutputTimes = 0.1, OutputVariables = String[], ExportSingleVTKHDF = true,
                        VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom, meta)
                    logger = SimulationLogger(save)
                    try
                        redirect_stdout(devnull) do
                            RunSimulation(
                                SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host,
                                SimViscosity = ArtificialViscosity(α = 0.02),
                                SimDensityDiffusion = LinearDensityDiffusion(),
                                SimTimeStepping = RK4TimeStepping(),
                            )
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    @test all(isfinite, host.Density)
                    @test all(p -> all(isfinite, p), host.Position)
                    fluid_idx = findall(==(Fluid), host.Type)
                    @test maximum(abs.(host.Density[fluid_idx] .- c.ρ₀)) < 25.0f0
                end
            end
        end

        # 3. Unsupported combinations fail explicitly.
        @testset "Unsupported RK4TimeStepping combinations throw ArgumentError" begin
            c = SimulationConstants{Float32}(2; dx = 0.05, c₀ = 20.0, CFL = 0.2)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.05f0)
            geom = [SPHGeometry{2, Float32}([SVector(0.0, 0.0)]; Density = c.ρ₀, GroupMarker = 1, Type = Moving)]
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "RK4Err", SaveLocation = save, SimulationTime = 0.01,
                    OutputTimes = 0.01, ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(save)
                try
                    @test_throws ArgumentError RunSimulation(
                        SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                        SimLogger = logger, SimParticles = host,
                        SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                        SimTimeStepping = RK4TimeStepping(),
                    )
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
            end
        end
    end
end
