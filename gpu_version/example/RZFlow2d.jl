# DualSPHysics wavecoupling/04_RZ_Flow2D: 2D recirculating flow over an L-shaped barrier on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/RZFlow2d.jl
include(joinpath(@__DIR__, "RZFlow2d", "FlowSetup.jl"))

let
    open_paraview = true
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    case = rz_flow_case(; visualize = open_paraview)
    SimMetaData = case.metadata

    mkpath(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = SimMetaData,
            SimConstants = case.constants,
            SimKernel = case.kernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = case.viscosity,
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(),
            SimDamping = case.relaxation,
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
