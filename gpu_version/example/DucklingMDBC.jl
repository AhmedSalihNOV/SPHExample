# 3D duckling tank with modified dynamic boundary conditions (mDBC) on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/DucklingMDBC.jl
#
# FloatType = Float32 is usually 2-4x faster than Float64 on consumer and
# laptop GPUs (their double precision throughput is low); Float64 reproduces
# the CPU results to round-off.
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

    input_dir = joinpath(@__DIR__, "..", "input", "case_duckling_mdbc")
    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Bound_MDBC.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Fluid_MDBC.csv"),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SimpleMDBC,
        StoreLog,
    }(
        SimulationName = "CaseDuckling",
        SaveLocation = joinpath(@__DIR__, "..", "output", "Duckling_GPU"),
        SimulationTime = duration,
        OutputTimes = 0.02,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = true,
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

