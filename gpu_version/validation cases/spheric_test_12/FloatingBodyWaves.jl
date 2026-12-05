# SPHERIC Test 12: 2D nonlinear wave packet interaction with a floating rectangular box
# (Hadzic et al., Appl. Math. Modelling 29, 2005; Bouscasse et al., JFS 42, 2013).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_12/FloatingBodyWaves.jl"
using SPHExampleGPU

let
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    dx = 0.004                 # Particle spacing [m] (4 mm default; 2 mm for fine resolution)
    duration = 10.0            # Simulation duration [s] (covers Elevation, Motions, and Rotation data)
    open_paraview = true       # Open animated floating box + Hadzic (2005) comparison charts in ParaView

    # Flume & floating box geometry (Hadzic et al., 2005; SPHERIC Test 12).
    water_depth = 0.40
    flap_height = 0.60
    bed_start = -0.50
    beach_toe = (4.0, 0.0)
    beach_end = (10.0, 0.60)
    box_corner = (2.06, 0.37)  # Box center at x = 2.11 m, width 0.10 m, height 0.05 m
    box_width = 0.10
    box_height = 0.05
    box_relative_density = 0.68

    shoreline = beach_toe[1] + water_depth * (beach_end[1] - beach_toe[1]) / beach_end[2]

    tank = polyline([(bed_start, 0.0), beach_toe, beach_end]; thickness = 3 * dx, side = :right)
    flap = rectangle((-3 * dx, dx), 3 * dx, flap_height - dx)
    box = rectangle(box_corner, box_width, box_height)
    water = polygon([(0.0, 0.0), beach_toe, (shoreline, water_depth), (0.0, water_depth)])

    regions = [
        ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
        ParticleRegion("Flap", flap, Moving),
        ParticleRegion("Box", box, Floating),
        ParticleRegion("Water", water, Fluid),
    ]
    TankPts, FlapPts, BoxPts, WaterPts = sample_particles(regions, dx)

    water_bottom, water_level = extrema(last, WaterPts.positions)
    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 15.0 * sqrt(9.81 * (water_level - water_bottom)),
        α = 0.02,
        δᵩ = 0.1,
        CFL = 0.2,
    )
    hydro(pts) = hydrostatic_density(pts.positions, SimConstants; water_level = water_level)

    Tank = SPHGeometry{Dimensions, FloatType}(TankPts.positions; Density = hydro(TankPts), GroupMarker = 1, Type = Fixed)
    Flap = SPHGeometry{Dimensions, FloatType}(FlapPts.positions; Density = hydro(FlapPts), GroupMarker = 2, Type = Moving)
    Box = SPHGeometry{Dimensions, FloatType}(BoxPts.positions;
        Density = hydro(BoxPts),
        GroupMarker = 3,
        Type = Floating,
        Floating = FloatingDetails{FloatType}(RelativeWeight = box_relative_density),
    )
    Water = SPHGeometry{Dimensions, FloatType}(WaterPts.positions; Density = hydro(WaterPts), GroupMarker = 4, Type = Fluid)
    SimulationGeometry = [Tank, Flap, Box, Water]

    # Load measured flap wavemaker rotation history (Flap.dat) relative to initial angle.
    flap_times, flap_deg = Float64[], Float64[]
    for line in eachline(joinpath(@__DIR__, "reference", "Flap.dat"))
        s = strip(line)
        (isempty(s) || !occursin(r"^[+-]?[0-9.]", s)) && continue
        cols = parse.(Float64, split(s))
        push!(flap_times, cols[1])
        push!(flap_deg, cols[2])
    end
    flap_rad = deg2rad.(flap_deg .- flap_deg[1])
    FlapMotion = PrescribedMotion(Flap.GroupMarker;
        rotation = SampledTrajectory(flap_times, flap_rad),
        center = (0.0, 0.0),
        axis = (0.0, 0.0, 1.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [
            WaterColumnProbe("Probe_N1", (1.16, 0.0); radius = dx),
            WaterColumnProbe("Probe_N2", (2.66, 0.0); radius = dx),
        ],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "FloatingBodyWaves",
        SaveLocation = joinpath(@__DIR__, "runs", "hadzic2005_dx$(dx)"),
        SimulationTime = duration,
        OutputTimes = 0.02,
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
        GPUDoublePosition = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = true,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); h = FloatType(1.2 * sqrt(2) * dx))
    SimViscosity = ArtificialViscosity()
    SimDensityDiffusion = LinearDensityDiffusion()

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
            SimMotion = FlapMotion,
            SimMeasurements = WaveGauges,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    # Extract wave elevations and rigid-body heave/sway/roll histories and compare with Hadzic et al. (2005).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, 0.6),
        run_annotation = "SPHERIC Test 12 | Floating Box in Wave Packet | dx = $(1000 * dx) mm")

    wg_times, wg_heights = h5open(joinpath(SimMetaData.SaveLocation, "FloatingBodyWaves.vtkhdf"), "r") do file
        grp = file["VTKHDF/WaterColumnProbes"]
        Float64.(read(grp["Steps/Values"])), reshape(Float64.(read(grp["PointData/WaterColumnHeight"])), 2, :)
    end
    eta1_sim = wg_heights[1, :] .- wg_heights[1, 1]
    eta2_sim = wg_heights[2, :] .- wg_heights[2, 1]
    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n1_sim.csv"), (; time_s = wg_times, value = eta1_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n2_sim.csv"), (; time_s = wg_times, value = eta2_sim))

    body_rec = CSV.File(joinpath(SimMetaData.SaveLocation, "FloatingBodyWaves_Floating.csv"))
    b_times = collect(Float64.(body_rec.Time))
    cx = collect(Float64.(getproperty(body_rec, Symbol("Center:0"))))
    cy = collect(Float64.(getproperty(body_rec, Symbol("Center:1"))))
    sway_sim = cx .- cx[1]
    heave_sim = cy .- cy[1]
    roll_sim = rad2deg.(collect(Float64.(body_rec.Angle)))
    CSV.write(joinpath(SimMetaData.SaveLocation, "heave_sim.csv"), (; time_s = b_times, value = heave_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "sway_sim.csv"), (; time_s = b_times, value = sway_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "roll_sim.csv"), (; time_s = b_times, value = roll_sim))

    function parse_pair_table(path)
        t1, v1, t2, v2 = Float64[], Float64[], Float64[], Float64[]
        for line in eachline(path)
            s = strip(line)
            (isempty(s) || !occursin(r"^[+-]?[0-9.]", s)) && continue
            cols = parse.(Float64, split(s))
            if length(cols) >= 2
                push!(t1, cols[1]); push!(v1, cols[2])
            end
            if length(cols) >= 4
                push!(t2, cols[3]); push!(v2, cols[4])
            end
        end
        return (t1, v1), (t2, v2)
    end

    ref_dir = joinpath(@__DIR__, "reference")
    (t_e1, v_e1), (t_e2, v_e2) = parse_pair_table(joinpath(ref_dir, "Elevation.dat"))
    (t_he, v_he), (t_sw, v_sw) = parse_pair_table(joinpath(ref_dir, "Motions.dat"))
    (t_ro, v_ro), _ = parse_pair_table(joinpath(ref_dir, "Rotation.dat"))

    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n1_exp.csv"), (; time_s = t_e1, value = v_e1))
    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n2_exp.csv"), (; time_s = t_e2, value = v_e2))
    CSV.write(joinpath(SimMetaData.SaveLocation, "heave_exp.csv"), (; time_s = t_he, value = v_he))
    CSV.write(joinpath(SimMetaData.SaveLocation, "sway_exp.csv"), (; time_s = t_sw, value = v_sw))
    CSV.write(joinpath(SimMetaData.SaveLocation, "roll_exp.csv"), (; time_s = t_ro, value = v_ro))

    function series_rmse(ts_sim, vs_sim, ts_exp, vs_exp)
        errs = Float64[]
        for (te, ve) in zip(ts_exp, vs_exp)
            first(ts_sim) <= te <= last(ts_sim) || continue
            i = clamp(searchsortedlast(ts_sim, te), 1, length(ts_sim) - 1)
            f = (te - ts_sim[i]) / max(1e-12, ts_sim[i + 1] - ts_sim[i])
            vs = (1 - f) * vs_sim[i] + f * vs_sim[i + 1]
            push!(errs, (vs - ve)^2)
        end
        return isempty(errs) ? NaN : sqrt(sum(errs) / length(errs))
    end

    println("\n=== SPHERIC Test 12 (Floating Box in Wave Packet, dx = $(dx) m) ===")
    println("  Probe N1 (x=1.16 m) RMSE vs Exp = $(round(1000 * series_rmse(wg_times, eta1_sim, t_e1, v_e1); digits = 2)) mm")
    println("  Probe N2 (x=2.66 m) RMSE vs Exp = $(round(1000 * series_rmse(wg_times, eta2_sim, t_e2, v_e2); digits = 2)) mm")
    println("  Heave RMSE vs Exp               = $(round(1000 * series_rmse(b_times, heave_sim, t_he, v_he); digits = 2)) mm")
    println("  Sway  RMSE vs Exp               = $(round(1000 * series_rmse(b_times, sway_sim, t_sw, v_sw); digits = 2)) mm")
    println("  Roll  RMSE vs Exp               = $(round(series_rmse(b_times, roll_sim, t_ro, v_ro); digits = 2)) deg")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "FloatingWavesComparison.py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FloatingBodyWaves_SingleVTKHDFStateFile.py")))),
    t_snap=$(min(7.1, duration)),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_floating_waves.py"))))["make_floating_waves_plot"](args)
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
