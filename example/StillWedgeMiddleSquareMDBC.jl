# 2D hydrostatic still-water tank with a bottom wedge and middle square obstacle (mDBC) on the CPU.
#
# Run from the repository root with:
#     julia --project=. -t 4,0 example/StillWedgeMiddleSquareMDBC.jl
using SPHExample

let
    Dimensions = 2
    FloatType = Float64

    dx = 0.02
    duration = 4.0
    open_paraview = true

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 42.48576250492629,
        δᵩ = 0.1,
        CFL = 0.5,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    input_dir = joinpath(@__DIR__, "..", "input", "still_wedge_middle_square_mdbc")
    FixedBoundary = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "StillWedge_MiddleSquare_Dp$(SimConstants.dx)_Bound.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "StillWedge_MiddleSquare_Dp$(SimConstants.dx)_Fluid.csv"),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{Dimensions, FloatType}(
        SimulationName = "StillWedge",
        SaveLocation = joinpath(@__DIR__, "..", "output", "StillWedgeMiddleSquare2D_MDBC"),
        SimulationTime = duration,
        OutputTimes = 0.01,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = true,
        FlagOutputKernelValues = false,
        FlagLog = true,
        FlagMDBCSimple = true,
    )

    SimViscosity = ArtificialViscosity()
    SimDensityDiffusion = LinearDensityDiffusion()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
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
            ParticleNormalsPath = joinpath(input_dir, "StillWedge_MiddleSquare_Dp$(SimConstants.dx)_GhostNodes.csv"),
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end




