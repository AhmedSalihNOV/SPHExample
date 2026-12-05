# SPHERIC Test 10: 2D sloshing wave impact in a rolling rectangular tank
# (Souto-Iglesias & Botia-Vera, CEHINAV-UPM; Delorme et al., Ocean Eng. 36, 2009).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_10/SloshingImpact.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    # Choose "lateral_water", "lateral_oil", "roof_water", or "roof_oil".
    case_name = "lateral_water"
    dx = 0.002                 # Particle spacing [m] (2 mm default; 1.5 mm or 1 mm for fine resolution)
    open_paraview = true       # Open animated sloshing tank + experimental sensor pressure chart in ParaView

    configs = Dict(
        "lateral_water" => (depth = 0.093,  rho = 998.0, nu = 1.03e-6, sensor = "Sensor 1", probe = (-0.45 + 1.5 * dx, 0.093),  duration = 6.5),
        "lateral_oil"   => (depth = 0.093,  rho = 900.0, nu = 5.0e-5,  sensor = "Sensor 1", probe = (-0.45 + 1.5 * dx, 0.093),  duration = 6.5),
        "roof_water"    => (depth = 0.3556, rho = 998.0, nu = 1.03e-6, sensor = "Sensor 3", probe = (-0.425, 0.508 - 1.5 * dx), duration = 6.0),
        "roof_oil"      => (depth = 0.3556, rho = 900.0, nu = 5.0e-5,  sensor = "Sensor 3", probe = (-0.425, 0.508 - 1.5 * dx), duration = 6.5),
    )
    cfg = configs[case_name]

    # Tank interior: 900 mm wide (x in [-0.45, +0.45]) x 508 mm high (y in [0, 0.508]), hinged at (0, 0).
    tank_length = 0.900
    tank_height = 0.508
    half_len = 0.5 * tank_length

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = cfg.rho,
        g = 9.81,
        c₀ = 30.0 * sqrt(9.81 * cfg.depth),
        ν₀ = cfg.nu,
        α = 0.05,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * sqrt(2) * dx),
    )

    wall_layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    nx = round(Int, tank_length / dx)
    ny = round(Int, tank_height / dx)

    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    for j in -wall_layers:ny+wall_layers-1, i in -wall_layers:nx+wall_layers-1
        x = (i + 0.5) * dx - half_len
        y = (j + 0.5) * dx
        if i < 0 || i >= nx || j < 0 || j >= ny
            push!(walls, SVector(x, y))
        elseif y <= cfg.depth
            push!(fluid, SVector(x, y))
        end
    end

    Tank = SPHGeometry{Dimensions, FloatType}(walls; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Moving)
    Water = SPHGeometry{Dimensions, FloatType}(fluid;
        Density = hydrostatic_density(fluid, SimConstants; water_level = cfg.depth),
        GroupMarker = 2, Type = Fluid,
    )
    SimulationGeometry = [Tank, Water]

    # Load official CEHINAV-UPM roll angle and experimental pressure history.
    ref_table = CSV.File(joinpath(@__DIR__, "reference", "$(case_name).csv"))
    ref_times = collect(Float64.(ref_table.time_s))
    ref_pressure = collect(Float64.(ref_table.pressure_pa))
    # Positive roll angle tilts the left wall (Sensor 1 / Sensor 3) downward (counter-clockwise in x-y).
    ref_angles = deg2rad.(Float64.(ref_table.angle_deg))
    sim_duration = min(cfg.duration, last(ref_times))

    TankRotation = RotationMotion(Tank.GroupMarker;
        times = ref_times,
        angles = ref_angles,
        center = (0.0, 0.0),
    )

    sensor_trajectory = t -> rotation_position(TankRotation, cfg.probe, t)
    SimMeasurements = MeasurementConfig(
        pressure_probes = [MeasurementProbe(cfg.sensor, cfg.probe; trajectory = sensor_trajectory)],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "SloshingImpact",
        SaveLocation = joinpath(@__DIR__, "runs", "$(case_name)_dx$(dx)"),
        SimulationTime = sim_duration,
        OutputTimes = 0.005,
        OutputVariables = ["Pressure", "Velocity", "Density", "Type"],
        GPUDoublePosition = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = true,
    )

    SimViscosity = ArtificialViscosity()
    SimDensityDiffusion = ComplexDensityDiffusion()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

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
            SimRotation = TankRotation,
            SimMeasurements = SimMeasurements,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    # Extract simulated sensor pressure history and compare against CEHINAV-UPM experiment.
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Pressure",
        run_annotation = "SPHERIC Test 10 | $(case_name) | $(cfg.sensor) | dx = $(1000 * dx) mm")

    sim_times, sim_p = h5open(joinpath(SimMetaData.SaveLocation, "SloshingImpact.vtkhdf"), "r") do file
        grp = file["VTKHDF/PressureProbes"]
        ts = Float64.(read(grp["Steps/Values"]))
        ps = vec(Float64.(read(grp["PointData/Pressure"])))
        ts, [isnan(v) ? 0.0 : v for v in ps]
    end

    CSV.write(joinpath(SimMetaData.SaveLocation, "pressure_sim.csv"), (; time_s = sim_times, pressure_pa = sim_p))
    keep = ref_times .<= sim_duration + 1e-6
    CSV.write(joinpath(SimMetaData.SaveLocation, "pressure_exp.csv"), (; time_s = ref_times[keep], pressure_pa = ref_pressure[keep]))

    i_sim_peak = argmax(sim_p)
    i_exp_peak = argmax(ref_pressure[keep])
    println("\n=== SPHERIC Test 10 ($(case_name), $(cfg.sensor), dx = $(dx) m) ===")
    println("  Max simulated pressure:    $(round(sim_p[i_sim_peak]; digits = 1)) Pa at t = $(round(sim_times[i_sim_peak]; digits = 3)) s")
    println("  Max experimental pressure: $(round(ref_pressure[keep][i_exp_peak]; digits = 1)) Pa at t = $(round(ref_times[keep][i_exp_peak]; digits = 3)) s")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "SloshingComparison_$(case_name).py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "SloshingImpact_SingleVTKHDFStateFile.py")))),
    case_name=$(repr(case_name)),
    sensor=$(repr(cfg.sensor)),
    t_peak=$(sim_times[i_sim_peak]),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_sloshing.py"))))["make_sloshing_plot"](args)
""")

    if open_paraview
        paraview = Sys.which("paraview")
        if paraview === nothing
            @warn "paraview not found on PATH; load $state_file in ParaView."
        else
            run(`$paraview --state=$state_file`; wait = false)
        end
    end

    return SimParticles
end
