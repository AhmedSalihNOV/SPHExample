# 2D dam break with modified dynamic boundary conditions (mDBC) on the CPU.
#
# Run from the repository root with:
#     julia --project=. -t 4,0 example/Dambreak2dMDBC.jl
using SPHExample

let
    Dimensions = 2
    FloatType = Float64

    dx = 0.01
    duration = 2.0
    open_paraview = true

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 88.14487860902641,
        δᵩ = 0.1,
        CFL = 0.5,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    input_dir = joinpath(@__DIR__, "..", "input", "dam_break_2d")
    FixedBoundary = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_Bound_ThreeLayers.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_Fluid_ThreeLayers.csv"),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{Dimensions, FloatType}(
        SimulationName = "DamBreak2D",
        SaveLocation = joinpath(@__DIR__, "..", "output", "DamBreak2D_MDBC"),
        SimulationTime = duration,
        OutputTimes = collect(0.01:0.01:duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = true,
        FlagOutputKernelValues = false,
        FlagMDBCSimple = true,
        FlagLog = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.01)
    SimDensityDiffusion = LinearDensityDiffusion()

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
            ParticleNormalsPath = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_GhostNodes_ThreeLayers.csv"),
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end
