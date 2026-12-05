# SPHERIC Test 13: 2D regular wave interaction with a perforated wall-caisson breakwater.
# Benchmark data: Chen et al. (2007) experiments & Aristodemo et al. (2015) SPH reference.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_13/PerforatedBreakwater.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    breakwater = 1            # 1 (2 holes, B=0.20 m, H=0.08 m, T=1.2 s) or 2 (3 holes, B=0.15 m, H=0.10 m, T=1.0 s)
    dx = 0.005                # Particle spacing [m] (official paper uses 0.0035; 0.005 is faster and resolves all slots)
    open_paraview = true      # Open animated breakwater + 3-wall pressure comparison in ParaView

    cases = Dict(
        1 => (tag = "n1", holes = 2, B = 0.20, b_prime = 0.08, H_wave = 0.08, T_wave = 1.2, sim_time = 7.5),
        2 => (tag = "n2", holes = 3, B = 0.15, b_prime = 0.16, H_wave = 0.10, T_wave = 1.0, sim_time = 8.0),
    )
    cfg = cases[breakwater]

    # Official SPHERIC Test 13 geometry (all dimensions in metres).
    L = 4.00                  # Distance from resting piston face (x = 0) to breakwater front face
    d = 0.40                  # Still water depth (SWL)
    d_prime = 0.20            # Chamber floor elevation
    s = 0.038                 # Perforated front-wall thickness
    h_slot = 0.024            # Slot opening height
    b_bar = 0.096             # Solid bar height between slots
    z_cover = d + cfg.b_prime # Chamber ceiling elevation (0.48 m for n1, 0.56 m for n2)
    z_wall_top = z_cover + 0.15
    x_front_inner = L + s
    x_rear_inner = x_front_inner + cfg.B
    slots = [(d_prime + (k - 1) * (h_slot + b_bar), d_prime + (k - 1) * (h_slot + b_bar) + h_slot) for k in 1:cfg.holes]
    in_slot(z) = any(lo <= z <= hi for (lo, hi) in slots)

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 25.0,
        ν₀ = 1e-6,
        α = 0.02,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * sqrt(2) * dx),
    )

    wall_layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    wall_thick = wall_layers * dx
    x_bed_min = -0.25

    # Sample tank bed, piston wavemaker, perforated caisson, and fluid on one Cartesian lattice.
    ix_min = floor(Int, x_bed_min / dx)
    ix_max = ceil(Int, (x_rear_inner + wall_thick) / dx)
    iz_min = -wall_layers
    iz_max = ceil(Int, z_wall_top / dx)

    fixed_pts = SVector{2, Float64}[]
    piston_pts = SVector{2, Float64}[]
    fluid_pts = SVector{2, Float64}[]
    for iz in iz_min:iz_max, ix in ix_min:ix_max
        x = (ix + 0.5) * dx
        z = (iz + 0.5) * dx
        if z < 0.0
            push!(fixed_pts, SVector(x, z))
        elseif -wall_thick <= x <= 0.0 && z >= dx && z <= z_wall_top
            push!(piston_pts, SVector(x, z))
        elseif 0.0 < x < L && z <= d
            push!(fluid_pts, SVector(x, z))
        elseif L <= x <= x_front_inner && z <= z_wall_top
            if in_slot(z)
                z <= d && push!(fluid_pts, SVector(x, z))
            else
                push!(fixed_pts, SVector(x, z))
            end
        elseif x_front_inner < x < x_rear_inner
            if z <= d_prime || (z_cover <= z <= z_cover + wall_thick)
                push!(fixed_pts, SVector(x, z))
            elseif d_prime < z <= d
                push!(fluid_pts, SVector(x, z))
            end
        elseif x_rear_inner <= x <= x_rear_inner + wall_thick && z <= z_cover + wall_thick
            push!(fixed_pts, SVector(x, z))
        end
    end

    hydro(pts) = hydrostatic_density(pts, SimConstants; water_level = d)
    FixedWalls = SPHGeometry{Dimensions, FloatType}(fixed_pts; Density = hydro(fixed_pts), GroupMarker = 1, Type = Fixed)
    Piston = SPHGeometry{Dimensions, FloatType}(piston_pts; Density = hydro(piston_pts), GroupMarker = 2, Type = Moving)
    Water = SPHGeometry{Dimensions, FloatType}(fluid_pts; Density = hydro(fluid_pts), GroupMarker = 3, Type = Fluid)
    SimulationGeometry = [FixedWalls, Piston, Water]

    # Second-order Biesel regular piston wavemaker with smooth one-period startup ramp.
    ω = 2π / cfg.T_wave
    k = ω^2 / 9.81
    for _ in 1:50
        k -= (9.81 * k * tanh(k * d) - ω^2) / (9.81 * tanh(k * d) + 9.81 * k * d * sech(k * d)^2)
    end
    transfer = 2 * sinh(k * d)^2 / (sinh(k * d) * cosh(k * d) + k * d)
    a1 = cfg.H_wave / (2 * transfer)
    a2 = cfg.H_wave^2 / (32 * d) * (3 * cosh(k * d) / sinh(k * d)^3 - 2 / transfer)
    c_group = 0.5 * (ω / k) * (1.0 + 2 * k * d / sinh(2 * k * d))

    motion_times = collect(0.0:0.005:(cfg.sim_time + 0.01))
    motion_pos = SVector{2, Float64}[]
    motion_vel = SVector{2, Float64}[]
    for t in motion_times
        u = clamp(t / cfg.T_wave, 0.0, 1.0)
        ramp = u^2 * (6.0 - 8.0 * u + 3.0 * u^2)
        dramp = 0.0 < t < cfg.T_wave ? 12.0 * u * (1.0 - u)^2 / cfg.T_wave : 0.0
        stroke = a1 * sin(ω * t) + a2 * sin(2 * ω * t)
        dstroke = a1 * ω * cos(ω * t) + 2 * a2 * ω * cos(2 * ω * t)
        push!(motion_pos, SVector(ramp * stroke, 0.0))
        push!(motion_vel, SVector(dramp * stroke + ramp * dstroke, 0.0))
    end
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = SampledTrajectory(motion_times, motion_pos; velocities = motion_vel),
    )

    # Parse official experimental & SPH reference pressure distributions for the selected breakwater.
    function parse_pressure_sections(path; scale = 1.0)
        sections = Dict{String, Vector{Tuple{Float64, Float64}}}()
        current = ""
        for line in eachline(path)
            str = strip(line)
            isempty(str) && continue
            if str in ("FRONT FACE", "FRONT INNER WALL", "REAR INNER WALL")
                current = str
                sections[current] = Tuple{Float64, Float64}[]
            elseif !isempty(current) && occursin(r"^[+-]?[0-9.]", str)
                cols = parse.(Float64, split(str))
                push!(sections[current], (cols[1], scale * cols[2]))
            end
        end
        return sections
    end
    exp_ref = parse_pressure_sections(joinpath(@__DIR__, "reference", "Delta_P_EXPERIMENTAL_breakwater_$(cfg.tag).dat"); scale = 1.0)
    sph_ref = parse_pressure_sections(joinpath(@__DIR__, "reference", "Delta_P_SPH_breakwater_$(cfg.tag).txt"); scale = 10.0)

    # Place Shepard pressure probes along the three official breakwater walls.
    probe_meta = NamedTuple[]
    probes = MeasurementProbe[]
    function add_wall_probes(wall_key, prefix, x_wall, z_grid, exp_zs; skip_slots = false)
        zs = sort(unique(round.(vcat(collect(z_grid), exp_zs); digits = 4)))
        for z in zs
            skip_slots && in_slot(z) && continue
            name = "$(prefix)_$(round(Int, 1000 * z))"
            push!(probes, MeasurementProbe(name, (x_wall, z)))
            push!(probe_meta, (; wall = wall_key, z = z, name = name))
        end
    end
    add_wall_probes("FRONT FACE", "FF", L - 0.5 * dx, 0.01:0.01:z_cover, first.(exp_ref["FRONT FACE"]); skip_slots = true)
    add_wall_probes("FRONT INNER WALL", "FI", x_front_inner + 0.5 * dx, d_prime:0.01:z_cover, first.(exp_ref["FRONT INNER WALL"]); skip_slots = true)
    add_wall_probes("REAR INNER WALL", "RI", x_rear_inner - 0.5 * dx, d_prime:0.01:z_cover, first.(exp_ref["REAR INNER WALL"]); skip_slots = false)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "PerforatedBreakwater",
        SaveLocation = joinpath(@__DIR__, "runs", "breakwater_$(cfg.tag)_dx$(dx)"),
        SimulationTime = cfg.sim_time,
        OutputTimes = 0.02,
        OutputVariables = ["Pressure", "Velocity", "Density", "Type"],
        GPUDoublePosition = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = true,
    )

    SimViscosity = ArtificialViscosity()
    SimDensityDiffusion = LinearDensityDiffusion()
    SimMeasurements = MeasurementConfig(pressure_probes = probes)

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
            SimMotion = PistonMotion,
            SimMeasurements = SimMeasurements,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    # Extract spatial dynamic pressure profiles at each wall's SWL wave-crest peak (after initial transient).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Pressure", run_annotation = "SPHERIC Test 13 | Breakwater $(cfg.tag) | dx = $(1000 * dx) mm")

    n_probes = length(probes)
    probe_times, probe_pressures = h5open(joinpath(SimMetaData.SaveLocation, "PerforatedBreakwater.vtkhdf"), "r") do file
        grp = file["VTKHDF/PressureProbes"]
        read(grp["Steps/Values"]), reshape(Float64.(read(grp["PointData/Pressure"])), n_probes, :)
    end

    # Skip the initial ramp wave; search the first full regular wave train impacting the breakwater.
    t_window_start = min(max(0.0, cfg.T_wave + L / c_group - 0.5 * cfg.T_wave), 0.5 * last(probe_times))
    t_window_end = min(last(probe_times), t_window_start + 1.8 * cfg.T_wave)
    window_frames = findall(t -> t_window_start <= t <= t_window_end, probe_times)
    isempty(window_frames) && (window_frames = collect(eachindex(probe_times)))

    wall_specs = (
        ("FRONT FACE", "front_face"),
        ("FRONT INNER WALL", "front_inner"),
        ("REAR INNER WALL", "rear_inner"),
    )
    front_peak_time = last(probe_times)
    println("\n=== SPHERIC Test 13 (Breakwater $(cfg.tag), dx = $(dx) m): Dynamic Pressure Comparison ===")
    for (wall_key, slug) in wall_specs
        idx = findall(m -> m.wall == wall_key, probe_meta)
        zs = [probe_meta[i].z for i in idx]
        swl_local = argmin(abs.(zs .- d))
        swl_idx = idx[swl_local]
        p_hydro_swl = max(0.0, Float64(SimConstants.ρ₀) * Float64(SimConstants.g) * (d - zs[swl_local]))
        swl_dp = [(isnan(probe_pressures[swl_idx, f]) ? 0.0 : (probe_pressures[swl_idx, f] - p_hydro_swl) / 1000.0) for f in window_frames]
        best_frame = window_frames[argmax(swl_dp)]
        t_peak = probe_times[best_frame]
        wall_key == "FRONT FACE" && (front_peak_time = t_peak)

        sim_dp = Float64[]
        for (k_i, i) in enumerate(idx)
            p_h = max(0.0, Float64(SimConstants.ρ₀) * Float64(SimConstants.g) * (d - zs[k_i]))
            p_raw = probe_pressures[i, best_frame]
            push!(sim_dp, isnan(p_raw) ? 0.0 : (p_raw - p_h) / 1000.0)
        end

        CSV.write(joinpath(SimMetaData.SaveLocation, "$(slug)_sim.csv"), (; z_m = zs, delta_p_kpa = sim_dp))
        CSV.write(joinpath(SimMetaData.SaveLocation, "$(slug)_exp.csv"), (; z_m = first.(exp_ref[wall_key]), delta_p_kpa = last.(exp_ref[wall_key])))
        CSV.write(joinpath(SimMetaData.SaveLocation, "$(slug)_sph_ref.csv"), (; z_m = first.(sph_ref[wall_key]), delta_p_kpa = last.(sph_ref[wall_key])))

        sq_err = 0.0
        println("\n  $wall_key (peak at SWL: t = $(round(t_peak; digits = 3)) s):")
        println("    z [m]   | SPHExampleGPU [kPa] | Exp Chen07 [kPa] | Ref SPH [kPa]")
        for (ze, pe) in exp_ref[wall_key]
            j_sim = argmin(abs.(zs .- ze))
            ps = sim_dp[j_sim]
            ref_pts = sph_ref[wall_key]
            pr = ref_pts[argmin(abs.(first.(ref_pts) .- ze))][2]
            sq_err += (ps - pe)^2
            println("    $(rpad(round(ze; digits=3), 7)) | $(rpad(round(ps; digits=4), 19)) | $(rpad(round(pe; digits=4), 16)) | $(round(pr; digits=4))")
        end
        rmse = sqrt(sq_err / length(exp_ref[wall_key]))
        println("    RMSE vs Experiment = $(round(rmse; digits = 4)) kPa")
    end

    # Write ParaView comparison launcher (animated breakwater + 3 wall ΔP(z) charts).
    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "BreakwaterComparison_$(cfg.tag).py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "PerforatedBreakwater_SingleVTKHDFStateFile.py")))),
    tag=$(repr(cfg.tag)),
    x_center=$(L + 0.5 * (s + cfg.B)),
    z_center=$(0.5 * z_cover),
    z_max=$(z_cover + 0.05),
    t_peak=$front_peak_time,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_pressure_plot.py"))))["make_pressure_plot"](args)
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
