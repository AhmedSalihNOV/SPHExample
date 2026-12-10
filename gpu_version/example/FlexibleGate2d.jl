# DualSPHysics 5.4 chrono/03_FlexibleGate: 2D elastic-hinge gate under hydrostatic loading on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/FlexibleGate2d.jl
using SPHExampleGPU
include(joinpath(@__DIR__, "data", "chrono_reference.jl"))

let
    Dimensions = 2
    FloatType = Float32

    dx = 0.01
    simulation_time = 2.0
    output_interval = 0.01
    save_location = joinpath(@__DIR__, "..", "output", "flexible_gate_2d")
    visualize = false
    open_log_file = false
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"
    use_graph = true
    iterations = 32
    time_stepping = SymplecticTimeStepping()

    dx == 0.01 || throw(ArgumentError("the bundled GenCase fixture requires dx = 0.01"))

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * 330737.14286 / 1000),
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(2) * dx),
        η² = FloatType((0.1 * sqrt(2) * dx)^2),
    )

    fixture = joinpath(@__DIR__, "data", "flexible_gate")
    SimulationGeometry = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (-0.1, 0.0, -0.1),
        weights = Dict(g => 0.8 for g in 11:15),
    )

    # Five links extend from the free lower tip to the fixed upper hinge.
    joints = Tuple(
        HingeJoint(
            10 + b,
            b == 5 ? 0 : 11 + b;
            Anchor = (0.5, 0, 0.2 * b),
            Axis = (0, 1, 0),
            Stiffness = 750,
            Damping = 50,
        )
        for b in 1:5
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
        SimulationName = "FlexibleGate2D",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = output_interval,
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = true,
        GPUBoundaryForces = false,
        GPUUseGraph = use_graph,
        GPUMaxStepsPerSync = 64,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.02; boundary_factor = 0)
    SimDensityDiffusion = FourtakasDensityDiffusion()

    save_surfaces(directory, geometry) = save_reference_surfaces(
        directory,
        fixture,
        geometry,
        "FlexibleGate2D";
        force_offset = 0.16,
        force_offset_vector = (0.18, 0, 0),
        fluid_alpha = 2 * dx,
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
