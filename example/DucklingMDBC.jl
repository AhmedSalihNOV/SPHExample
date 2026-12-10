# 3D duckling tank with modified dynamic boundary conditions (mDBC) on the CPU.
#
# Run from the repository root with:
#     julia --project=. -t 4,0 example/DucklingMDBC.jl
using SPHExample

let
    Dimensions = 3
    FloatType = Float64

    dx = 0.01
    duration = 1.0
    open_paraview = true

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 23.43842998154953,
        δᵩ = 0.1,
        CFL = 0.2,
        m₀ = 0.001,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
        k = 1.5,
    )

    input_dir = joinpath(@__DIR__, "..", "input", "case_duckling_mdbc")
    FixedBoundary = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Bound_MDBC.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = Geometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Fluid_MDBC.csv"),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{Dimensions, FloatType}(
        SimulationName = "CaseDuckling",
        SaveLocation = joinpath(@__DIR__, "..", "output", "DucklingMDBC_CPU"),
        SimulationTime = duration,
        OutputTimes = 0.02,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = true,
        FlagOutputKernelValues = false,
        FlagLog = true,
        FlagShifting = false,
        FlagMDBCSimple = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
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
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            ParticleNormalsPath = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_GhostNodes.csv"),
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    return SimParticles
end



