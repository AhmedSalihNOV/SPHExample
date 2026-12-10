# 3D dam break simulation on the CPU.
#
# Run from the repository root with:
#     julia --project=. -t 4,0 example/Dambreak3d.jl
using SPHExample

let
    Dimensions = 3
    FloatType = Float64

    dx = 0.0085
    duration = 1.6
    open_paraview = true

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 33.14,
        m₀ = 1000 * dx^3,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = 1 * sqrt(3 * dx^2),
    )

    input_dir = joinpath(@__DIR__, "..", "input", "dam_break_3d")
    FixedBoundary = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Bound.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Fluid.csv"),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{Dimensions, FloatType}(
        SimulationName = "DamBreak3D_Test",
        SaveLocation = joinpath(@__DIR__, "..", "output", "DamBreak3D_CPU"),
        SimulationTime = duration,
        OutputTimes = 0.01,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = true,
        FlagOutputKernelValues = false,
        FlagLog = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.1)
    SimDensityDiffusion = LinearDensityDiffusion()

    @warn """
    3D mode enabled but lightly tested.
    With only one boundary layer, fluid may leak when the column relaxes.
    """

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation; to_console = true)
    SimParticles = AllocateDataStructures(SimulationGeometry)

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
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end
