# DualSPHysics chrono/11_CurrentWheelPulley: open-channel current wheel and pulley on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/CurrentWheelPulley2d.jl
using SPHExampleGPU
include(joinpath(@__DIR__, "data", "chrono_reference.jl"))
include(joinpath(@__DIR__, "data", "current_wheel", "output.jl"))

let
    Dimensions = 2
    FloatType = Float32

    variant = :wheel # :wheel or :pulley
    variant in (:wheel, :pulley) || throw(ArgumentError("choose :wheel or :pulley"))
    name = variant == :wheel ? "CurrentWheel2D" : "CurrentWheelPulley2D"

    dx = 0.0075
    simulation_time = 4.0
    output_interval = 0.01
    save_location = joinpath(@__DIR__, "..", "output", lowercase(name))
    visualize = false
    open_log_file = false
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"
    use_graph = true
    cache_interaction_fields = false
    iterations = 32
    time_stepping = SymplecticTimeStepping()

    dx == 0.0075 || throw(ArgumentError("the current-wheel fixture requires dx = 0.0075"))

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * 560571.42857 / 1000),
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(2) * dx),
        η² = FloatType((0.1 * sqrt(2) * dx)^2),
    )

    fixture = joinpath(@__DIR__, "data", "current_wheel", string(variant))
    weights = variant == :wheel ? Dict(60 => 1.5) : Dict(60 => 0.5, 61 => 0.5)
    reference_geometry_data = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (-0.1, 0.0, -0.5),
        weights = weights,
    )

    # GenCase snaps the inlet seed line to x = -0.0025 m, while the outlet is x = 2 m.
    SimOpenBoundaries = OpenChannel{FloatType}(
        Inlet = -0.0025,
        Outlet = 2.0,
        WaterLevel = 0.3,
        Velocity = 1.0,
        Spacing = dx,
        Duration = simulation_time,
        InletLayers = 5,
        OutletLayers = 8,
    )
    SimulationGeometry = open_channel_geometry(reference_geometry_data, SimOpenBoundaries)

    joints = variant == :wheel ?
        (HingeJoint(60; Anchor = (1, 0, 0.6), Axis = (0, 1, 0)),) :
        (
            HingeJoint(60; Anchor = (1, 0, 0.6), Axis = (0, 1, 0)),
            HingeJoint(61; Anchor = (1.0025, 0, 1.2025), Axis = (0, 1, 0)),
            PulleyJoint(60, 61; Ratio = 0.3 / 0.05),
        )
    SimRigidBodyDynamics = RigidBodyDynamics(Joints = joints, Iterations = iterations)
    SimMotion = nothing
    SimMeasurements = nothing

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = name,
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = output_interval,
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = true,
        GPUBoundaryForces = false,
        GPUCacheInteractionFields = cache_interaction_fields,
        GPUUseGraph = use_graph,
        GPUMaxStepsPerSync = 64,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.05; boundary_factor = 0)
    SimDensityDiffusion = FourtakasDensityDiffusion()

    save_surfaces(directory, geometry; write_geometry = true) = save_current_wheel_surfaces(
        directory,
        fixture,
        geometry,
        name,
        variant;
        write_geometry = write_geometry,
        dx = dx,
    )

    mkpath(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = time_stepping,
            SimRigidBodyDynamics = SimRigidBodyDynamics,
            SimMotion = SimMotion,
            SimMeasurements = SimMeasurements,
            SimOpenBoundaries = SimOpenBoundaries,
            SimLiveViewer = SimLiveViewer,
        )
        save_surfaces(SimMetaData.SaveLocation, SimulationGeometry)
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    return SimParticles
end
