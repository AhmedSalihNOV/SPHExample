# Live WebGPU visualization demo for SPHExampleGPU.
#
# Run from the repository root:
#     julia --project=gpu_version -t 1,1 gpu_version/example/LiveViewerDemo.jl
#
# Optional environment variables:
#   SPH_LIVE_CASE=3d|2d       Select 3D DamBreak (default, 171k pts) or 2D StillWedge
#   SPH_LIVE_PORT=8088        TCP port for the local WebGPU server
#   SPH_LIVE_OPEN=true|false  Auto-open browser window (default true)
#   SPH_LIVE_WAIT=0           Seconds to wait for a browser before starting
#   SPH_LIVE_HOLD=0           Seconds to keep server alive after completion (0 = prompt)
using SPHExampleGPU

function run_live_demo(;
    case::AbstractString = get(ENV, "SPH_LIVE_CASE", "3d"),
    port::Int = parse(Int, get(ENV, "SPH_LIVE_PORT", "8088")),
    open_browser::Bool = lowercase(get(ENV, "SPH_LIVE_OPEN", "true")) == "true",
    wait_for_client::Float64 = parse(Float64, get(ENV, "SPH_LIVE_WAIT", "0")),
    hold_seconds::Float64 = parse(Float64, get(ENV, "SPH_LIVE_HOLD", "0")),
    sim_time::Union{Nothing, Float64} = nothing,
)
    viewer = LiveViewer(;
        port = port,
        open_browser = open_browser,
        keep_alive = true,
        max_fps = 20.0,
        title = case == "2d" ? "DamBreak 2D mDBC Live" : "DamBreak 3D Live",
    )
    println("Live WebGPU Viewer: ", live_viewer_url(viewer))
    flush(stdout)

    if wait_for_client > 0
        t0 = time()
        while live_viewer_stats(viewer).connected_clients == 0 && (time() - t0) < wait_for_client
            sleep(0.1)
        end
    end

    save_dir = mktempdir()
    if lowercase(case) == "2d"
        Dimensions = 2
        FloatType = Float32
        dx = 0.02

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

        input_dir = joinpath(@__DIR__, "..", "input", "dam_break_2d")
        FixedBoundary = SPHGeometry{Dimensions, FloatType}(
            CSVFile = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_Bound_ThreeLayers.csv"),
            GroupMarker = 1,
            Type = Fixed,
        )
        Water = SPHGeometry{Dimensions, FloatType}(
            CSVFile = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_Fluid_ThreeLayers.csv"),
            GroupMarker = 2,
            Type = Fluid,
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
            SimulationName = "DamBreak2D_MDBC_Live",
            SaveLocation = save_dir,
            SimulationTime = sim_time === nothing ? 1.6 : sim_time,
            OutputTimes = 0.01,
            VisualizeInParaview = false,
            ExportSingleVTKHDF = true,
            ExportGridCells = true,
            OpenLogFile = false,
            GPUCellSubdivision = 1,
            GPUXCellSubdivision = 4,
            GPURadialInteractions = true,
            GPUFuseCorrector = true,
        )

        SimViscosity = ArtificialViscosity(α = 0.02)
        SimDensityDiffusion = LinearDensityDiffusion()

        SimLogger = SimulationLogger(save_dir)
        SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

        res = try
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
                ParticleNormalsPath = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_GhostNodes_ThreeLayers.csv"),
                SimLiveViewer = viewer,
            )
        finally
            isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        end
    else
        Dimensions = 3
        FloatType = Float32
        dx = 0.0085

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
        )
        Water = SPHGeometry{Dimensions, FloatType}(
            CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Fluid.csv"),
            GroupMarker = 2,
            Type = Fluid,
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
            SimulationName = "DamBreak3D_Live",
            SaveLocation = save_dir,
            SimulationTime = sim_time === nothing ? 1.2 : sim_time,
            OutputTimes = 0.01,
            VisualizeInParaview = false,
            ExportSingleVTKHDF = true,
            ExportGridCells = true,
            OpenLogFile = false,
            GPUCellSubdivision = 2,
            GPUXCellSubdivision = 4,
            GPULanesPerParticle = 1,
            GPUDoublePosition = false,
        )

        SimViscosity = ArtificialViscosity(α = 0.1)
        SimDensityDiffusion = LinearDensityDiffusion()

        SimLogger = SimulationLogger(save_dir)
        SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

        res = try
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
                SimLiveViewer = viewer,
            )
        finally
            isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        end
    end

    println("Finished: steps=", res.performance.steps,
            ", wall=", round(res.performance.wall_time_seconds, digits = 3), "s",
            ", M p-step/s=", round(res.performance.mparticle_steps_per_second, digits = 2))
    println("Viewer stats: ", live_viewer_stats(viewer))
    flush(stdout)

    if hold_seconds > 0
        sleep(hold_seconds)
    elseif isinteractive() || stdin isa Base.TTY
        println("Live viewer still active at ", live_viewer_url(viewer), " — press Enter to close.")
        try
            readline()
        catch
        end
    end
    close(viewer)
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_live_demo()
end
