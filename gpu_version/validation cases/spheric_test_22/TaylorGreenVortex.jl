# SPHERIC Test 22: 2D Taylor-Green vortex for Weakly-Compressible SPH schemes
# (Antuono & Marrone, Studies in Applied Mathematics, 2024).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    Re = 100.0                     # Reynolds number (e.g. 100.0, 1000.0, or Inf for inviscid)
    Ma = 0.1                       # Mach number U₀ / c₀ (ε = Ma²)
    N = 100                        # Particles per side on [0, 1]² (dx = 1 / N)
    duration = 1.5                 # Physical simulation time [s] (t* = t U₀ / L)
    weakly_compressible_ic = true  # true: Antuono & Marrone O(ε) WC IC; false: classic incompressible TG IC
    lattice_jitter = 0.05          # Deterministic O(0.05 dx) perturbation breaks Cartesian stagnation-line symmetry lock-in
    open_paraview = true           # Open animated vortex + analytical KE & center-pressure charts in ParaView

    L = 1.0
    U0 = 1.0
    ρ0 = 1000.0
    c0 = U0 / Ma
    ε = Ma^2
    ν = isfinite(Re) ? U0 * L / Re : 0.0
    dx = L / N
    p_bg = 0.0 # Zero background pressure; TIC + ConsistentShifting (Sun et al. 2019 δ⁺-SPH) handles negative vortex cores cleanly

    # SPHERIC Test 22 weakly-compressible analytical solution on D = [0, 1]².
    function tg_state(x, y, t)
        F = isfinite(Re) ? exp(-8 * π^2 * (ν / (U0 * L)) * (U0 * t / L)) : 1.0
        s2x, c2x = sin(2π * x), cos(2π * x)
        s2y, c2y = sin(2π * y), cos(2π * y)
        s4x, c4x = sin(4π * x), cos(4π * x)
        s4y, c4y = sin(4π * y), cos(4π * y)
        c8x, c8y = cos(8π * x), cos(8π * y)

        u0 = F * s2x * c2y
        v0 = -F * c2x * s2y
        p0 = 0.25 * F^2 * (c4x + c4y)

        ν_nd = isfinite(Re) ? 1.0 / Re : 0.0
        u1 = ν_nd * π * F^2 * s4x - (F^3 / 16.0) * s2x * c2y * (c4x - 5.0 * c4y + 5.0)
        v1 = ν_nd * π * F^2 * s4y + (F^3 / 16.0) * c2x * s2y * (-5.0 * c4x + c4y + 5.0)
        p1 = (F^4 / 64.0) * (-5.0 * c4x - 5.0 * c4y + c8x + c8y + 12.0 * c4x * c4y - c8x * c4y - c4x * c8y)

        if weakly_compressible_ic
            u = U0 * (u0 + ε * u1)
            v = U0 * (v0 + ε * v1)
            p = ρ0 * U0^2 * (p0 + ε * p1)
        else
            u = U0 * u0
            v = U0 * v0
            p = ρ0 * U0^2 * p0
        end
        return SVector(u, v), p
    end

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = ρ0,
        g = 0.0,
        c₀ = c0,
        ν₀ = ν,
        α = 0.0,
        δᵩ = 0.1,
        CFL = 0.2,
        BackgroundPressure = p_bg,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(2.0 * sqrt(2.0) * dx),
    )

    # Slightly perturbed Cartesian lattice on the bi-periodic torus [0, L)².
    # A small deterministic jitter breaks exact hyperbolic stagnation-line
    # symmetry so rows rearrange smoothly from t = 0 instead of buckling abruptly.
    @inline function jitter_unit(i::Int, j::Int, salt::UInt64)
        z = hash((UInt64(i), UInt64(j), salt))
        return 2.0 * (Float64(z & 0x001f_ffff_ffff_ffff) / Float64(0x0020_0000_0000_0000)) - 1.0
    end
    positions = SVector{2, Float64}[]
    velocities = SVector{2, FloatType}[]
    densities = FloatType[]
    for j in 0:N-1, i in 0:N-1
        jx = lattice_jitter > 0.0 ? lattice_jitter * dx * jitter_unit(i, j, 0x1a2b3c4d5e6f7081) : 0.0
        jy = lattice_jitter > 0.0 ? lattice_jitter * dx * jitter_unit(i, j, 0x9182736455463728) : 0.0
        x = mod((i + 0.5) * dx + jx, L)
        y = mod((j + 0.5) * dx + jy, L)
        vel, p_init = tg_state(x / L, y / L, 0.0)
        # Invert gamma-7 Tait EOS so initial GPU pressure matches p_init exactly.
        rho_init = ρ0 * (1.0 + 7.0 * p_init / (ρ0 * c0^2))^(1.0 / 7.0)
        push!(positions, SVector(x, y))
        push!(velocities, SVector{2, FloatType}(vel[1], vel[2]))
        push!(densities, FloatType(rho_init))
    end

    fluid_particles = particle_struct_array(positions, SimConstants.ρ₀;
        Velocity = velocities,
        Density = densities,
    )
    Water = SPHGeometry{Dimensions, FloatType}(Particles = fluid_particles, GroupMarker = 1, Type = Fluid)
    SimulationGeometry = [Water]

    re_tag = isfinite(Re) ? "Re$(round(Int, Re))" : "inviscid"
    ic_tag = weakly_compressible_ic ? "WC" : "incomp"
    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        ConsistentShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "TaylorGreenVortex",
        SaveLocation = joinpath(@__DIR__, "runs", "$(re_tag)_Ma$(Ma)_N$(N)_$(ic_tag)"),
        SimulationTime = duration,
        OutputTimes = 0.02,
        OutputVariables = ["Velocity", "Pressure", "Density"],
        Periodicity = PeriodicBox{Dimensions}((0.0, 0.0), (L, L)),
        GPUDoublePosition = true,
        GPUTensileInstabilityControl = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = true,
    )

    SimViscosity = isfinite(Re) ? Laminar() : ZeroViscosity()
    SimDensityDiffusion = ZeroGravityLinearDensityDiffusion()
    SimMeasurements = MeasurementConfig(
        pressure_probes = [MeasurementProbe("center", (0.5 * L, 0.5 * L))],
    )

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
            SimMeasurements = SimMeasurements,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    # Compare mean kinetic energy and domain-center pressure against SPHERIC Test 22 analytical curves.
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, U0),
        run_annotation = "SPHERIC Test 22 | $(re_tag), Ma=$(Ma), N=$(N), $(ic_tag) IC")

    times, ke_sim, p_center_sim = h5open(joinpath(SimMetaData.SaveLocation, "TaylorGreenVortex.vtkhdf"), "r") do file
        pgrp = file["VTKHDF/Particles"]
        ts = Float64.(read(pgrp["Steps/Values"]))
        offs = read(pgrp["Steps/PointOffsets"])
        cnts = read(pgrp["NumberOfPoints"])
        kes = Float64[]
        for f in eachindex(ts)
            cols = offs[f] + 1 : offs[f] + cnts[f]
            vel = pgrp["PointData/Velocity"][:, cols]
            ek = 0.5 * sum(abs2, vel) / cnts[f]
            push!(kes, ek)
        end
        mgrp = file["VTKHDF/PressureProbes"]
        p_probe = vec(Float64.(read(mgrp["PointData/Pressure"])))
        ts, kes, p_probe
    end

    ke_exact = Float64[]
    p_center_exact = Float64[]
    p_rel_err = Float64[]
    for (f, t) in enumerate(times)
        F = isfinite(Re) ? exp(-8 * π^2 * (ν / (U0 * L)) * (U0 * t / L)) : 1.0
        push!(ke_exact, 0.25 * U0^2 * F^2 * (1.0 - (weakly_compressible_ic ? 5.0 * ε * F^2 / 8.0 : 0.0)))
        _, p_ex = tg_state(0.5, 0.5, t)
        p_nd_ex = p_ex / (ρ0 * U0^2)
        p_nd_sim = p_center_sim[f] / (ρ0 * U0^2)
        push!(p_center_exact, p_nd_ex)
        push!(p_rel_err, p_nd_sim - p_nd_ex)
    end

    CSV.write(joinpath(SimMetaData.SaveLocation, "taylor_green_comparison.csv"), (;
        time = times,
        acoustic_time = times .* (c0 / L),
        ke_sim = ke_sim,
        ke_exact = ke_exact,
        p_center_sim = p_center_sim ./ (ρ0 * U0^2),
        p_center_exact = p_center_exact,
        p_error = p_rel_err,
    ))
    CSV.write(joinpath(SimMetaData.SaveLocation, "ke_sim.csv"), (; time_s = times, ke_sim = ke_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "ke_exact.csv"), (; time_s = times, ke_exact = ke_exact))
    CSV.write(joinpath(SimMetaData.SaveLocation, "p_center_sim.csv"), (; acoustic_time = times .* (c0 / L), p_center_sim = p_center_sim ./ (ρ0 * U0^2)))
    CSV.write(joinpath(SimMetaData.SaveLocation, "p_center_exact.csv"), (; acoustic_time = times .* (c0 / L), p_center_exact = p_center_exact))

    ke_rmse = sqrt(sum(abs2, ke_sim .- ke_exact) / length(times))
    p_rmse = sqrt(sum(abs2, p_rel_err) / length(times))
    println("\n=== SPHERIC Test 22 ($(re_tag), Ma=$(Ma), N=$(N), $(ic_tag) IC) ===")
    println("  KE(0) = $(round(ke_sim[1]; digits=5)) (exact $(round(ke_exact[1]; digits=5))), KE(end) = $(round(ke_sim[end]; digits=5)) (exact $(round(ke_exact[end]; digits=5)))")
    println("  KE RMSE = $(round(ke_rmse; digits=6)) m²/s², Center pressure RMSE = $(round(p_rmse; digits=5)) (max |ε_p| = $(round(maximum(abs, p_rel_err); digits=5)))")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "TaylorGreenComparison.py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "TaylorGreenVortex_SingleVTKHDFStateFile.py")))),
    title=$(repr("SPHERIC Test 22 ($(re_tag), Ma=$(Ma), N=$(N), $(ic_tag) IC)")),
    dx=$dx,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_taylor_green.py"))))["make_tg_plot"](args)
""")

    pvpython = Sys.which("pvpython")
    if pvpython !== nothing
        run(`$pvpython --force-offscreen-rendering $state_file`)
        pvsm_file = joinpath(SimMetaData.SaveLocation, "TaylorGreenComparison.pvsm")
        isfile(pvsm_file) && (state_file = pvsm_file)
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
