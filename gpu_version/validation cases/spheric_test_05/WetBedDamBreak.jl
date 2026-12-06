# SPHERIC Test 05: 2D dam break over a wet bed (Janosi et al., 2004; Crespo et al., 2008).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/WetBedDamBreak.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    wet_depth_mm = 18          # Wet bed depth [mm]: 18, 38, or 0 (dry bed)
    dx = 0.002                 # Particle spacing [m] (2 mm default; 1 mm for fine resolution)
    boundary_mode = NoMDBC     # NoMDBC, SimpleMDBC, or UpdatedMDBC
    open_paraview = true       # Open animated dam break + Janosi experimental overlay in ParaView

    tank_length = 2.0          # Flume length [m]
    tank_height = 0.30         # Flume wall height [m]
    dam_length = 0.38          # Reservoir length behind gate [m]
    dam_height = 0.15          # Initial reservoir depth d₀ [m]
    wet_depth = wet_depth_mm / 1000.0
    gate_speed = 1.5           # Upward gate removal speed [m/s]
    gate_thick = max(3 * dx, 0.006)
    duration = wet_depth_mm == 38 ? 0.62 : 0.56

    snapshot_times = wet_depth_mm == 38 ?
        [0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531, 0.593] :
        [0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531]

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 20.0 * sqrt(9.81 * dam_height),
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
    nx = round(Int, tank_length / dx)
    ny = round(Int, tank_height / dx)
    x_gate_hi = dam_length + gate_thick

    walls = SVector{2, Float64}[]
    gate = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    fluid_rho = FloatType[]
    for j in -wall_layers:ny, i in -wall_layers:nx+wall_layers-1
        x = (i + 0.5) * dx
        y = (j + 0.5) * dx
        if j < 0 || i < 0 || i >= nx
            push!(walls, SVector(x, y))
        elseif dam_length <= x < x_gate_hi && y <= dam_height + 0.05
            push!(gate, SVector(x, y))
        elseif x < dam_length && y <= dam_height
            push!(fluid, SVector(x, y))
            push!(fluid_rho, hydrostatic_density([SVector(x, y)], SimConstants; water_level = dam_height)[1])
        elseif x >= x_gate_hi && wet_depth > 0.0 && y <= wet_depth
            push!(fluid, SVector(x, y))
            push!(fluid_rho, hydrostatic_density([SVector(x, y)], SimConstants; water_level = wet_depth)[1])
        end
    end

    if boundary_mode !== NoMDBC
        wall_ghosts = [2 * SVector(clamp(p[1], 0.0, tank_length), max(p[2], 0.0)) - p for p in walls]
        gate_ghosts = [begin
            q = SVector(p[1] < dam_length + 0.5 * gate_thick ? dam_length : x_gate_hi, p[2])
            2 * q - p
        end for p in gate]
        Tank = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = walls,
                Density = fill(SimConstants.ρ₀, length(walls)),
                GhostPoints = wall_ghosts,
                GhostNormals = SVector{2, FloatType}.(wall_ghosts .- walls),
            )),
            GroupMarker = 1, Type = Fixed,
        )
        Gate = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = gate,
                Density = fill(SimConstants.ρ₀, length(gate)),
                GhostPoints = gate_ghosts,
                GhostNormals = SVector{2, FloatType}.(gate_ghosts .- gate),
            )),
            GroupMarker = 2, Type = Moving,
        )
    else
        Tank = SPHGeometry{Dimensions, FloatType}(walls; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Fixed)
        Gate = SPHGeometry{Dimensions, FloatType}(gate; Density = SimConstants.ρ₀, GroupMarker = 2, Type = Moving)
    end
    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(fluid, SimConstants.ρ₀; Density = fluid_rho),
        GroupMarker = 3, Type = Fluid,
    )
    SimulationGeometry = [Tank, Gate, Water]

    # Constant upward gate removal at 1.5 m/s (stops once well clear of the water surface).
    gate_lift_time = 0.25
    GateMotion = PrescribedMotion(Gate.GroupMarker;
        translation = MotionSequence([KinematicSegment(gate_lift_time; velocity = (0.0, gate_speed))]),
    )

    # Combine uniform animation frames with exact experimental snapshot times.
    out_times = sort(unique(round.(vcat(collect(0.01:0.01:duration), snapshot_times); digits = 4)))
    out_times = filter(t -> 0.0 < t <= duration, out_times)
    out_times[end] < duration && push!(out_times, duration)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        ConsistentShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "WetBedDamBreak",
        SaveLocation = joinpath(@__DIR__, "runs", "d$(wet_depth_mm)mm_$(nameof(boundary_mode))_dx$(dx)"),
        SimulationTime = duration,
        OutputTimes = out_times,
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
        GPUDoublePosition = true,
        GPUClipTimeStepToOutput = true,
        GPUTensileInstabilityControl = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = true,
    )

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
            SimMotion = GateMotion,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    # Extract simulated free-surface profiles at the experimental snapshot times and compare with Janosi et al. (2004).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, 2.0),
        run_annotation = "SPHERIC Test 05 | d = $(wet_depth_mm) mm | $(nameof(boundary_mode)) | dx = $(1000 * dx) mm")

    ref_dir = joinpath(@__DIR__, "reference")
    has_profiles = wet_depth_mm in (18, 38) && isfile(joinpath(ref_dir, "d$(wet_depth_mm)_1"))
    if has_profiles
        h5open(joinpath(SimMetaData.SaveLocation, "WetBedDamBreak.vtkhdf"), "r") do file
            root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
            ts = Float64.(read(root["Steps/Values"]))
            offs = read(root["Steps/PointOffsets"])
            cnts = read(root["NumberOfPoints"])
            dx_bin = max(0.006, 2.5 * dx)
            xs_grid = collect(0.38:dx_bin:1.04)

            println("\n=== SPHERIC Test 05 (d = $(wet_depth_mm) mm, $(nameof(boundary_mode)), dx = $(dx) m): Free-Surface Comparison ===")
            all_err = Float64[]
            for (snap_idx, t_snap) in enumerate(snapshot_times)
                ref_file = joinpath(ref_dir, "d$(wet_depth_mm)_$(snap_idx)")
                isfile(ref_file) || continue
                exp_x, exp_y = Float64[], Float64[]
                for line in eachline(ref_file)
                    s = strip(line)
                    isempty(s) && continue
                    cols = parse.(Float64, split(s))
                    push!(exp_x, cols[1] / 100.0) # cm -> m
                    push!(exp_y, cols[2] / 100.0)
                end
                CSV.write(joinpath(SimMetaData.SaveLocation, "snap$(snap_idx)_exp.csv"), (; x_m = exp_x, y_m = exp_y))

                fi = argmin(abs.(ts .- t_snap))
                cols = offs[fi] + 1 : offs[fi] + cnts[fi]
                pts = root["Points"][:, cols]
                types = root["PointData/Type"][cols]

                # Upper envelope y_sim(x) of fluid particles in [0.38, 1.04] m.
                y_sim = fill(0.0, length(xs_grid))
                for p_i in eachindex(types)
                    types[p_i] == Int(Fluid) || continue
                    px, py = Float64(pts[1, p_i]), Float64(pts[2, p_i])
                    (0.38 <= px <= 1.04 && py >= 0.0) || continue
                    b = clamp(round(Int, (px - 0.38) / dx_bin) + 1, 1, length(xs_grid))
                    py > y_sim[b] && (y_sim[b] = py)
                end
                CSV.write(joinpath(SimMetaData.SaveLocation, "snap$(snap_idx)_sim.csv"), (; x_m = xs_grid, y_m = y_sim))

                # Compare experimental profile points against simulated upper free-surface envelope.
                errs = Float64[]
                for (xe, ye) in zip(exp_x, exp_y)
                    0.38 <= xe <= 1.04 || continue
                    b = clamp(round(Int, (xe - 0.38) / dx_bin) + 1, 1, length(xs_grid))
                    push!(errs, abs(y_sim[b] - ye))
                end
                mae_mm = 1000.0 * sum(errs) / max(1, length(errs))
                push!(all_err, mae_mm)
                println("  Snapshot $snap_idx (t = $(t_snap) s): mean |Δy| = $(round(mae_mm; digits = 2)) mm")
            end
            !isempty(all_err) && println("  Overall mean free-surface error = $(round(sum(all_err) / length(all_err); digits = 2)) mm")
        end

        py_path(p) = repr(replace(abspath(p), '\\' => '/'))
        state_file = joinpath(SimMetaData.SaveLocation, "WetBedComparison_d$(wet_depth_mm).py")
        write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "WetBedDamBreak_SingleVTKHDFStateFile.py")))),
    wet_depth_mm=$wet_depth_mm,
    snapshot_times=$(repr(snapshot_times)),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_wet_bed.py"))))["make_wet_bed_plot"](args)
""")
    else
        state_file = joinpath(SimMetaData.SaveLocation, "WetBedDamBreak_SingleVTKHDFStateFile.py")
    end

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
