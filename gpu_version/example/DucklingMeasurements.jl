# 3D duckling tank with SPH pressure, velocity, water-column, and free-surface measurements on the GPU.
# Requires an NVIDIA GPU with CUDA and the input files under input/case_duckling_mdbc.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/DucklingMeasurements.jl
#
# Pressure, velocity, water-column and free-surface data are written as
# blocks next to the particles in the combined VTKHDF output (a
# MultiBlockDataSet; see the `Measurements` node of the block hierarchy in
# ParaView).
using SPHExampleGPU

let
    Dimensions = 3
    FloatType = Float32

    dx = 0.01
    duration = 1.0
    open_paraview = true
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 23.43842998154953,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
        k = FloatType(1.5),
    )

    input_dir = joinpath(@__DIR__, "..", "..", "input", "case_duckling_mdbc")
    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Bound_MDBC.csv"),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Fluid_MDBC.csv"),
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMeasurements = MeasurementConfig(
        pressure_probes = [
            MeasurementProbe("front_pressure", (0.15, 0.25, 0.10)),
            MeasurementProbe("wake_pressure", (0.35, 0.25, 0.10)),
        ],
        velocity_probes = [
            MeasurementProbe("front_velocity", (0.15, 0.25, 0.10)),
            MeasurementProbe("wake_velocity", (0.35, 0.25, 0.10)),
        ],
        water_column_probes = [
            WaterColumnProbe("left_column", (0.10, 0.25, 0.0); radius = 0.05),
            WaterColumnProbe("center_column", (0.25, 0.25, 0.0)),
            WaterColumnProbe("right_column", (0.40, 0.25, 0.0); radius = 0.05),
        ],
        free_surface = FreeSurfaceDomain(
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0),
            0.05,
        ),
        vertical_axis = 3,
        sample_every = 5,
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SimpleMDBC,
        StoreLog,
    }(
        SimulationName = "DucklingMeasurements",
        SaveLocation = joinpath(@__DIR__, "..", "output", "DucklingMeasurements"),
        SimulationTime = duration,
        OutputTimes = 0.02,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = LinearDensityDiffusion()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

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
            ParticleNormalsPath = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_GhostNodes.csv"),
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    return SimParticles
end
