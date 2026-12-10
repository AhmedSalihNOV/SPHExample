# 2D moving square in a closed fluid domain on the CPU.
#
# Run from the repository root with:
#     julia --project=. -t 4,0 example/MovingSquare2d.jl
import StaticArrays: SVector
using SPHExample

let
    Dimensions = 2
    FloatType = Float64

    dx = 0.02
    duration = 2.5
    open_paraview = true

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 28,
        δᵩ = 0.1,
        g = 0,
        Cb = 112000,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
        k = sqrt(2),
    )

    input_dir = joinpath(@__DIR__, "..", "input", "moving_square_2d")
    FixedBoundary = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "MovingSquare_Dp$(SimConstants.dx)_Fixed.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "MovingSquare_Dp$(SimConstants.dx)_Fluid.csv"),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )
    MovingSquare = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "MovingSquare_Dp$(SimConstants.dx)_Square.csv"),
        GroupMarker = 3,
        Type = Moving,
        Motion = MotionDetails{Dimensions, FloatType}(
            Velocity = 2.8,
            StartTime = 0.0,
            Duration = 3.0,
            Direction = SVector{Dimensions, FloatType}(1.0, 0.0),
        ),
    )
    SimulationGeometry = [FixedBoundary, Water, MovingSquare]

    SimMetaData = SimulationMetaData{Dimensions, FloatType}(
        SimulationName = "MovingSquare2D",
        SaveLocation = joinpath(@__DIR__, "..", "output", "MovingSquare2D"),
        SimulationTime = duration,
        OutputTimes = 0.01,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        OpenLogFile = true,
        FlagOutputKernelValues = false,
        FlagLog = true,
        FlagShifting = true,
    )

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
    SimDensityDiffusion = ZeroGravityLinearDensityDiffusion()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation; to_console = true)
    SimParticles = AllocateDataStructures(SimulationGeometry)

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
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end
