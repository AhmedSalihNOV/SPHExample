# Reusable WaveMaker setup. Include Wavemaker.jl to start the case.
# The final editable call runs the full case with experimental periodic copies.
# Include WavemakerSetup.jl to load definitions without starting a simulation.
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "Geometry.jl"))
using .WavemakerGeometry

"""
    wavemaker_motion()

Prescribe the reference piston schedule for moving group 2: five seconds at
0.5 Hz, then alternating ten-second segments at 0.75 Hz and 0.5 Hz, stopping
at 100 seconds. Amplitude is 0.25 m (half the peak-to-peak stroke). The initial phase is
3π/2, so the piston starts at rest and moves into the tank.
"""
function wavemaker_motion()
    amplitude = 0.25
    first_frequency = 0.5
    second_frequency = 0.75

    segments = [SinusoidalSegment(5.0;
        amplitude = (amplitude, 0.0, 0.0),
        frequency = (first_frequency, 0.0, 0.0),
        phase = (4.71238898, 0.0, 0.0),
    )]
    for segment in 1:10
        frequency = isodd(segment) ? second_frequency : first_frequency
        push!(segments, SinusoidalSegment(10.0;
            amplitude = (amplitude, 0.0, 0.0),
            frequency = (frequency, 0.0, 0.0),
        ))
    end
    translation = TrajectoryWindow(MotionSequence(segments); end_time = 100.0)
    return PrescribedMotion(2; translation, center = (0.0, 0.0, 0.0))
end

"""
    run_wavemaker(; dx = 0.02, simulation_time = 10.0, output_interval = 0.1, ...)

Generate the wave tank and run its CUDA simulation. Geometry, particle CSVs,
an animated polygon preview and solver output are saved below `save_location`.
Use a new output directory for each run. Returns a `SimulationResult`.
"""
function run_wavemaker(;
    FloatType = Float32,
    dx = 0.02,
    simulation_time = 10.0,
    output_interval = 0.1,
    cache_fields = false,
    lanes = 1,
    boundary_forces = false,
    cell_subdivision = 2,
    cache_periodic_queries = false,
    periodic_images = true,
    interaction_always_inline = true,
    interaction_fastmath = true,
    stationary = false,
    density_diffusion = FourtakasDensityDiffusion(),
    time_stepping = nothing,
    periodic_cell_coordinates = true,
    fast_math = true,
    visualize = true,
    open_log_file = true,
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true",
    use_graph = false,
    double_position = true,
    measurements = false,
    save_location = joinpath(@__DIR__, "..", "..", "output", "wavemaker"),
)
    isfinite(simulation_time) && 0 < simulation_time <= 100 ||
        throw(ArgumentError("simulation_time must be finite and in (0, 100]"))
    isfinite(output_interval) && output_interval > 0 ||
        throw(ArgumentError("output_interval must be finite and positive"))

    Dimensions = 3
    T = FloatType

    # Geometry is kept in a separate, editable file.
    case = wavemaker_geometry(; dx)
    piston_motion = stationary ? PrescribedMotion(2; center = (0.0, 0.0, 0.0)) : wavemaker_motion()

    # Physical constants follow CaseWavemaker_Def.xml. Automatic sound speed
    # uses the sampled fluid depth, as in GenCase, rather than the polygon height.
    sampled_depth = case.water_level - minimum(last, case.positions.water)
    SimConstants = SimulationConstants{T}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 20 * sqrt(9.81 * sampled_depth),
        CFL = 0.2,
        δᵩ = 0.1,
    )

    h = 1.5 * sqrt(3) * dx
    # The matched reference case uses a larger regularization than the package default.
    SimKernel = SPHKernelInstance{Dimensions, T}(
        WendlandC2();
        h = T(h),
        η² = T((0.1 * h)^2),
    )

    FixedBoundary = SPHGeometry{Dimensions, T}(;
        Particles = particle_struct_array(case.positions.fixed, SimConstants.ρ₀),
        GroupMarker = 1,
        Type = Fixed,
    )
    Piston = SPHGeometry{Dimensions, T}(;
        Particles = particle_struct_array(case.positions.piston, SimConstants.ρ₀),
        GroupMarker = 2,
        Type = Moving,
    )
    Water = SPHGeometry{Dimensions, T}(
        case.positions.water;
        Density = hydrostatic_density(case.positions.water, SimConstants; water_level = case.water_level),
        GroupMarker = 3,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Piston, Water]

    SimMeasurements = measurements ?
        MeasurementConfig(
            water_column_probes = [WaterColumnProbe("WG0", (1.0, 1.0, 0.0); radius = 2 * dx)],
        ) :
        nothing

    # The distributed reference uses DBC, without ghost-node correction.
    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "Wavemaker",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = output_interval,
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = open_log_file,
        Periodicity = case.periodicity,
        GPUUseGraph = use_graph,
        GPUDoublePosition = double_position,
        GPUPeriodicCellCoordinates = periodic_cell_coordinates,
        GPUPeriodicImages = periodic_images,
        GPUCellSubdivision = cell_subdivision,
        GPUCacheInteractionFields = cache_fields,
        GPULanesPerParticle = lanes,
        GPUInteractionAlwaysInline = interaction_always_inline,
        GPUInteractionFastMath = interaction_fastmath,
        # The tank and piston are prescribed; their interaction forces are not
        # needed for rigid-body dynamics. Fluid forces are always evaluated.
        GPUBoundaryForces = boundary_forces,
        GPUClipTimeStepToOutput = false,
    )

    if time_stepping === nothing
        border = 0.05 * h
        xmin, xmax = extrema(first, case.positions.fixed)
        zmin, zmax = extrema(last, case.positions.fixed)
        time_stepping = DualSPHysicsSymplectic(;
            smoothing_length = h,
            sound_speed = 20 * sqrt(9.81 * sampled_depth),
            domain_min = (xmin - border, 0.0, zmin - border),
            domain_max = (xmax + border, 2.0, zmax + border + 0.5 * (zmax - zmin + 2 * border)),
            density_min = 700.0,
            density_max = 1300.0,
            fast_math = fast_math,
            cache_periodic_queries = cache_periodic_queries,
            periodic_images = periodic_images,
        )
    end
    SimViscosity = ArtificialViscosity(α = 0.02)

    mkpath(save_location)
    save_wavemaker_geometry(save_location, case, SimulationGeometry)
    preview_times = collect(0.0:output_interval:simulation_time)
    last(preview_times) < simulation_time && push!(preview_times, Float64(simulation_time))
    SavePolygonMotionSequence(
        joinpath(save_location, "Wavemaker_Motion.vtkhdf"),
        case.surfaces;
        motions = (; piston = (point, time) -> motion_position(piston_motion, point, time)),
        times = preview_times,
    )

    SimLogger = SimulationLogger(save_location)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = density_diffusion,
            SimTimeStepping = time_stepping,
            SimMotion = piston_motion,
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

# if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    run_wavemaker(;
        periodic_images = true,
        save_location = joinpath(@__DIR__, "..", "..", "output", "wavemaker_periodic_copies")
    )
# end
