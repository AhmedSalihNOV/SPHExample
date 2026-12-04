# SPHERIC Test 06: 2D moving square in a closed tank (Re = 50, 100, or 150).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/MovingSquare.jl"
using SPHExampleGPU
using StaticArrays: SVector

let
    Dimensions = 2
    FloatType = Float32

    reynolds = 100            # Benchmark Reynolds number: 50, 100, or 150
    dx = 0.0125               # Particle spacing [m] (must divide 10 m, 5 m, and 1 m)
    boundary_mode = NoMDBC    # NoMDBC, SimpleMDBC, or UpdatedMDBC

    tank_size = SVector(10.0, 5.0)
    body_center = SVector(1.5, 2.5)
    body_size = SVector(1.0, 1.0)

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 0.0,
        c₀ = 160.0,
        ν₀ = 1.0 / reynolds,
        α = 0.0,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(2.0 * sqrt(2) * dx),
    )

    nx, ny = round.(Int, tank_size ./ dx)
    body_cells = round.(Int, body_size ./ dx)
    body_start = round.(Int, (body_center - body_size / 2) ./ dx)
    layers = ceil(Int, Float64(SimKernel.H) / dx) + 1

    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    body = SVector{2, Float64}[]
    for j in -layers:ny+layers-1, i in -layers:nx+layers-1
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if !(0 <= i < nx && 0 <= j < ny)
            push!(walls, p)
        elseif body_start[1] <= i < body_start[1] + body_cells[1] &&
                body_start[2] <= j < body_start[2] + body_cells[2]
            push!(body, p)
        else
            push!(fluid, p)
        end
    end

    function make_wall(points, marker, type)
        boundary_mode === NoMDBC && return SPHGeometry{Dimensions, FloatType}(points;
            Density = SimConstants.ρ₀, GroupMarker = marker, Type = type)
        offsets = map(points) do p
            if type == Fixed
                return SVector(
                    p[1] < 0.0 ? -2 * p[1] : p[1] > tank_size[1] ? 2 * (tank_size[1] - p[1]) : 0.0,
                    p[2] < 0.0 ? -2 * p[2] : p[2] > tank_size[2] ? 2 * (tank_size[2] - p[2]) : 0.0,
                )
            end
            rel = p - body_center
            gap = body_size / 2 - abs.(rel)
            return SVector(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-12) ?
                2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
        end
        particles = particle_struct_array(points, SimConstants.ρ₀;
            GhostPoints = points .+ offsets,
            GhostNormals = SVector{Dimensions, FloatType}.(offsets),
        )
        return SPHGeometry{Dimensions, FloatType}(Particles = particles, GroupMarker = marker, Type = type)
    end

    Tank = make_wall(walls, 1, Fixed)
    Water = SPHGeometry{Dimensions, FloatType}(fluid; Density = SimConstants.ρ₀, GroupMarker = 2, Type = Fluid)
    Square = make_wall(body, 3, Moving)
    SimulationGeometry = [Tank, Water, Square]

    # Load the official SPHERIC Test 06 motion history and integrate velocity smoothly.
    motion_times = Float64[]
    motion_speeds = Float64[]
    for line in eachline(joinpath(@__DIR__, "reference", "Motion_Body.dat"))
        stripped = strip(line)
        (isempty(stripped) || !occursin(r"^[+-]?[0-9.]", stripped)) && continue
        cols = parse.(Float64, split(stripped))
        push!(motion_times, cols[1])
        push!(motion_speeds, cols[3])
    end
    motion_offsets = [SVector(0.0, 0.0)]
    for i in 2:length(motion_times)
        dx_step = 0.5 * (motion_speeds[i - 1] + motion_speeds[i]) * (motion_times[i] - motion_times[i - 1])
        push!(motion_offsets, motion_offsets[end] + SVector(dx_step, 0.0))
    end
    SquareMotion = PrescribedMotion(Square.GroupMarker;
        translation = SampledTrajectory(motion_times, motion_offsets;
            velocities = [SVector(u, 0.0) for u in motion_speeds]),
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        PlanarShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "MovingSquare",
        SaveLocation = joinpath(@__DIR__, "runs", "Re$(reynolds)_dx$(dx)"),
        SimulationTime = 8.0,
        OutputTimes = 0.02,
        OutputVariables = ["Density", "Pressure", "Velocity", "Type", "GroupMarker"],
        GPUDoublePosition = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = true,
        OpenLogFile = true,
    )

    SimViscosity = Laminar()
    SimDensityDiffusion = ZeroGravityLinearDensityDiffusion()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SymplecticTimeStepping(),
            SimMotion = SquareMotion,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end
