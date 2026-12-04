# SPHERIC Test 14: 2D planar vertical section of free heave of rounded floats.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_14/FreeHeave2D.jl"
using SPHExampleGPU
using StaticArrays: SVector
using StructArrays: StructArray
using LinearAlgebra: norm

let
    Dimensions = 2
    FloatType = Float32

    # Choose "float1_down", "float1_up", or "float2_down".
    release_name = "float1_down"
    dx = 0.0125
    boundary_mode = UpdatedMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, or UpdatedMDBCNoPenetration

    releases = Dict(
        "float1_down" => (radius = 0.15, corner = 0.15, height = 0.29, draft = 0.187, cog = 0.090, offset = -0.074),
        "float1_up"   => (radius = 0.15, corner = 0.15, height = 0.29, draft = 0.187, cog = 0.090, offset =  0.076),
        "float2_down" => (radius = 0.20, corner = 0.15, height = 0.33, draft = 0.230, cog = 0.100, offset = -0.088),
    )
    release = releases[release_name]

    depth = 0.8
    half_width = 8.0
    wall_top_z = 0.25
    sponge_width = 1.0
    sponge_rate = 12.0
    pause_time = 0.5

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 25.0,
        ν₀ = 1e-6,
        α = 0.01,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * dx),
    )

    base = release.offset - release.draft
    equilibrium_center_z = release.cog - release.draft
    core = release.radius - release.corner

    function in_section(p)
        z = p[2] - base
        return z <= release.height && hypot(max(abs(p[1]) - core, 0.0), max(release.corner - z, 0.0)) <= release.corner
    end

    function project_section(p)
        side = p[1] >= 0.0 ? 1.0 : -1.0
        cz, top = base + release.corner, base + release.height
        candidates = [SVector(p[1], top), SVector(side * release.radius, clamp(p[2], cz, top))]
        if abs(p[1]) <= core
            push!(candidates, SVector(p[1], base))
        else
            off = SVector(abs(p[1]) - core, min(p[2] - cz, 0.0))
            dir = iszero(off) ? SVector(1.0, 0.0) : off / norm(off)
            push!(candidates, SVector(side * (core + release.corner * dir[1]), cz + release.corner * dir[2]))
        end
        return candidates[argmin(norm.(candidates .- Ref(p)))]
    end

    nx = round(Int, 2 * half_width / dx)
    nz = round(Int, depth / dx)
    layers = ceil(Int, SimKernel.H / dx)
    top_idx = ceil(Int, (depth + max(wall_top_z, base + release.height)) / dx)
    wall_top_idx = ceil(Int, (depth + wall_top_z) / dx)

    wall = SVector{2, Float64}[]
    water = SVector{2, Float64}[]
    body = SVector{2, Float64}[]
    for iz in -layers:top_idx, ix in -layers:nx+layers-1
        p = SVector((ix + 0.5 - nx / 2) * dx, (iz + 0.5) * dx - depth)
        if iz < 0 || !(0 <= ix < nx)
            iz <= wall_top_idx && push!(wall, p)
        elseif in_section(p)
            push!(body, p)
        elseif iz < nz
            push!(water, p)
        end
    end

    submerged_area = 2 * core * release.corner + π * release.corner^2 / 2 + 2 * release.radius * (release.draft - release.corner)
    line_mass = SimConstants.ρ₀ * submerged_area
    floating = FloatingDetails{FloatType}(
        RelativeWeight = line_mass / (SimConstants.m₀ * length(body)),
        PauseTime = FloatType(pause_time, RoundDown),
        Center = (0.0, equilibrium_center_z + release.offset),
        Constraints = FloatingConstraints{Dimensions, FloatType}(
            TranslationLocks = (true, false),
            RotationLocks = (true,),
        ),
    )
    hydro(points) = hydrostatic_density(points, SimConstants; water_level = 0.0)

    if boundary_mode !== NoMDBC
        wall_ghosts = [2 * SVector(clamp(p[1], -half_width, half_width), max(p[2], -depth)) - p for p in wall]
        body_ghosts = [2 * project_section(p) - p for p in body]
        Tank = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = wall, Density = FloatType.(hydro(wall)), GhostPoints = wall_ghosts, GhostNormals = wall_ghosts .- wall)),
            GroupMarker = 1, Type = Fixed,
        )
        FloatBody = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = body, Density = FloatType.(hydro(body)), GhostPoints = body_ghosts, GhostNormals = body_ghosts .- body)),
            GroupMarker = 3, Type = Floating, Floating = floating,
        )
    else
        Tank = SPHGeometry{Dimensions, FloatType}(wall; Density = hydro(wall), GroupMarker = 1, Type = Fixed)
        FloatBody = SPHGeometry{Dimensions, FloatType}(body; Density = hydro(body), GroupMarker = 3, Type = Floating, Floating = floating)
    end
    Water = SPHGeometry{Dimensions, FloatType}(water; Density = hydro(water), GroupMarker = 2, Type = Fluid)
    SimulationGeometry = [Tank, Water, FloatBody]

    SimDamping = (
        DampingZone(( half_width - sponge_width, 0.0), ( half_width, 0.0); rate = sponge_rate),
        DampingZone((-half_width + sponge_width, 0.0), (-half_width, 0.0); rate = sponge_rate),
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "FreeHeave2D",
        SaveLocation = joinpath(@__DIR__, "runs", "2d_$(release_name)"),
        SimulationTime = pause_time + 4.5,
        OutputTimes = 0.005,
        OutputVariables = ["Type", "Velocity", "Pressure"],
        GPUDoublePosition = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = true,
        OpenLogFile = true,
    )

    SimViscosity = Laminar()
    SimDensityDiffusion = LinearDensityDiffusion()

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
            SimDamping = SimDamping,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end
