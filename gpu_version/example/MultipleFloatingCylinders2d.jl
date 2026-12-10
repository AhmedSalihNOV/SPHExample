# Four independent 2D floating cylinders with different relative densities in one tank on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/MultipleFloatingCylinders2d.jl [output_dir] [time] [dx]
using SPHExampleGPU
using Dates

"""
    run_multiple_floating_cylinders(output_dir; simtime = 2.0, dx = 0.05,
        open_paraview = true, open_live_viewer = ...)

Run four radius-0.6 m cylinders in a 10 m wide, 6 m deep tank. Relative densities
are 0.7, 1.0, 1.2 and 1.5 from left to right. Release them after a 0.25 s settling
pause and save particle, grid and rigid-body output, then open the ParaView state.
The output directory must be new or empty to preserve earlier simulations.
"""
function run_multiple_floating_cylinders(
    output_dir;
    simtime = 2.0,
    dx = 0.05,
    open_paraview::Bool = true,
    open_live_viewer::Bool = get(ENV, "SPH_LIVE_VIEWER", "false") == "true",
)
    isdir(output_dir) && !isempty(readdir(output_dir)) &&
        error("Output directory must be new or empty: $output_dir")

    Dimensions = 2
    FloatType = Float32

    depth = 6.0
    radius = 0.6
    relative_weights = [0.7, 1.0, 1.2, 1.5]
    horizontal_positions = [-3.0, -1.0, 1.0, 3.0]

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        g = 9.81,
        c₀ = 30 * sqrt(9.81 * 0.8),
        CFL = 0.2,
        δᵩ = 0.1,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.2 * sqrt(2) * dx),
    )

    regions = [
        ParticleRegion(
            "Cylinder_$b",
            circle((horizontal_positions[b], depth), radius; segments = 128),
            Floating;
            sampling = :conforming,
        )
        for b in eachindex(relative_weights)
    ]
    push!(
        regions,
        ParticleRegion(
            "Bound",
            polyline([(-5.0, 8.0), (-5.0, 0.0), (5.0, 0.0), (5.0, 8.0)]; thickness = 3dx, side = :right),
            Fixed,
        ),
    )
    push!(regions, ParticleRegion("Fluid", rectangle((-5.0, 0.0), 10.0, depth + dx / 2), Fluid))
    sampled = sample_particles(regions, SimConstants.dx)
    water_level = maximum(last, sampled[end].positions)

    SimulationGeometry = [
        SPHGeometry{Dimensions, FloatType}(
            region.positions;
            Density = hydrostatic_density(region.positions, SimConstants; water_level),
            GroupMarker = b,
            Type = regions[b].type,
            Floating = b <= length(relative_weights) ?
                FloatingDetails{FloatType}(RelativeWeight = relative_weights[b], PauseTime = 0.25) :
                nothing,
        )
        for (b, region) in enumerate(sampled)
    ]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "MultipleFloatingCylinders2D",
        SaveLocation = abspath(output_dir),
        SimulationTime = simtime,
        OutputTimes = 0.04,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        GPUDoublePosition = false,
        VisualizeInParaview = open_paraview,
        OpenLogFile = false,
    )

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
    SimDensityDiffusion = LinearDensityDiffusion()

    mkpath(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing
    @info "Four floating cylinders" particles = length(SimParticles) relative_weights

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SymplecticTimeStepping(),
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    return SimMetaData
end

if abspath(PROGRAM_FILE) == @__FILE__
    output = isempty(ARGS) ?
        joinpath(@__DIR__, "..", "particles", "MultipleFloatingCylinders2D_" * Dates.format(now(), "yyyymmdd_HHMMSS")) :
        ARGS[1]
    simtime = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 2.0
    spacing = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.05
    run_multiple_floating_cylinders(output; simtime, dx = spacing)
end
