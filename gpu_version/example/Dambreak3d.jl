# 3D dam break simulation on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/Dambreak3d.jl
#
# FloatType = Float32 is usually 2-4x faster than Float64 on consumer and
# laptop GPUs (their double precision throughput is low); Float64 reproduces
# the CPU results to round-off. GPUOriginShift (enabled by default for Float32
# with GPUDoublePosition = false) preserves position precision without Float64
# device positions or PosCell conversions.
using SPHExampleGPU

let
    Dimensions = 3
    FloatType = Float32

    dx = 0.0085
    duration = 1.6
    open_paraview = true
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 33.14,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1 * sqrt(3 * dx^2)),
    )

    input_dir = joinpath(@__DIR__, "..", "input", "dam_break_3d")
    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Bound.csv"),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Fluid.csv"),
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
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "DamBreak3D_Test",
        SaveLocation = joinpath(@__DIR__, "..", "output", "DamBreak3D_GPU"),
        SimulationTime = duration,
        OutputTimes = 0.01,
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = true,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPULanesPerParticle = 1,
        GPUDoublePosition = false,
    )

    SimViscosity = ArtificialViscosity(α = 0.1)
    SimDensityDiffusion = LinearDensityDiffusion()

    @warn """
    3D mode enabled but lightly tested.
    With only one boundary layer, fluid may leak when the column relaxes.
    """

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

    return SimParticles
end
