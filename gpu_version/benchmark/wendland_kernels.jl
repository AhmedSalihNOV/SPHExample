# Accuracy vs Speed benchmark for all 6 Wendland kernels from Wissing et al. (2026):
#   WendlandC0, WendlandC2, WendlandC4, WendlandC6, WendlandCM05, WendlandCM04
#
# Run from repo root:
#   julia --project=gpu_version gpu_version/benchmark/wendland_kernels.jl

using CUDA
using LinearAlgebra
using Printf
using Random
using StaticArrays
using Statistics
using TimerOutputs
using SPHExampleGPU

include(joinpath(@__DIR__, "cases.jl"))

const KERNELS = (
    ("WendlandC0",   WendlandC0()),
    ("WendlandC2",   WendlandC2()),
    ("WendlandC4",   WendlandC4()),
    ("WendlandC6",   WendlandC6()),
    ("WendlandCM05", WendlandCM05()),
    ("WendlandCM04", WendlandCM04()),
)

# ---------------------------------------------------------------------------
# Part 1: Operator accuracy (Q0, E0, E1 from Wissing et al. 2026 Eqs. 1-4)
# on a 2D perturbed lattice (h = 2*dx, 10% uniform jitter)
# ---------------------------------------------------------------------------
function benchmark_operator_accuracy(; nx = 21, dx = 0.02, jitter = 0.10, seed = 42)
    rng = MersenneTwister(seed)
    pts = SVector{2, Float64}[]
    for j in 0:nx-1, i in 0:nx-1
        jx = (2 * rand(rng) - 1) * jitter * dx
        jy = (2 * rand(rng) - 1) * jitter * dx
        push!(pts, SVector{2, Float64}(i * dx + jx, j * dx + jy))
    end
    vol = dx * dx
    # Interior particles at least 4*dx away from domain boundary
    lo = 4.5 * dx
    hi = (nx - 5.5) * dx
    interior = [idx for (idx, p) in enumerate(pts) if lo <= p[1] <= hi && lo <= p[2] <= hi]

    println("=== Part 1: 2D Operator Accuracy (h = 2*dx, 10% jitter, N_int = $(length(interior))) ===")
    @printf("%-14s | %10s | %10s | %10s\n", "Kernel", "RMS |Q0-1|", "RMS ||E0||", "RMS ||E1-I||")
    println("-"^54)

    for (name, k) in KERNELS
        inst = SPHKernelInstance{2, Float64}(k; dx = dx)
        q0_sq = 0.0
        e0_sq = 0.0
        e1_sq = 0.0
        for i in interior
            xi = pts[i]
            q0 = 0.0
            e0 = SVector{2, Float64}(0.0, 0.0)
            e1 = zeros(2, 2)
            for j in eachindex(pts)
                xij = xi - pts[j]
                r = norm(xij)
                if r < inst.H
                    q = r * inst.h⁻¹
                    q0 += vol * Wᵢⱼ(inst, q)
                    if i != j
                        g = ∇Wᵢⱼ(inst, q, xij)
                        e0 += vol * g
                        # E1^{ab} = sum_j V_j (x_j - x_i)^a (∇_i W_ij)^b
                        xji = -xij
                        e1[1, 1] += vol * xji[1] * g[1]
                        e1[1, 2] += vol * xji[1] * g[2]
                        e1[2, 1] += vol * xji[2] * g[1]
                        e1[2, 2] += vol * xji[2] * g[2]
                    end
                end
            end
            q0_sq += (q0 - 1.0)^2
            e0_sq += dot(e0, e0)
            e1_sq += (e1[1,1] - 1.0)^2 + e1[1,2]^2 + e1[2,1]^2 + (e1[2,2] - 1.0)^2
        end
        n = length(interior)
        @printf("%-14s | %10.4e | %10.4e | %10.4e\n",
            name, sqrt(q0_sq / n), sqrt(e0_sq / n), sqrt(e1_sq / n))
    end
    println()
end

# ---------------------------------------------------------------------------
# Part 2: GPU Simulation Accuracy vs Speed on StillWedgeMDBC (2D, Float32)
# ---------------------------------------------------------------------------
function run_still_wedge_case(k, ::Type{T}, save; sim_time = T(1.0)) where {T}
    D = 2
    dx = T(0.02)
    consts = SimulationConstants{T}(dx = dx, c₀ = T(42.48576250492629), δᵩ = T(0.1), CFL = T(0.5))
    geom = [
        SPHGeometry{D, T}(CSVFile = inputpath("still_wedge_mdbc", "StillWedge_Dp0.02_Bound.csv"),
                          GroupMarker = 1, Type = Fixed),
        SPHGeometry{D, T}(CSVFile = inputpath("still_wedge_mdbc", "StillWedge_Dp0.02_Fluid.csv"),
                          GroupMarker = 2, Type = Fluid),
    ]
    meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, SimpleMDBC, NoLog}(
        SimulationName = "StillWedgeMDBC",
        SaveLocation = save,
        SimulationTime = sim_time,
        OutputTimes = sim_time,
        VisualizeInParaview = false,
        OpenLogFile = false,
        ExportSingleVTKHDF = false,
        ExportGridCells = false,
    )
    SimKernel = SPHKernelInstance{D, T}(k; dx = consts.dx)
    particles = AllocateDataStructures(geom, meta)
    logger = SimulationLogger(meta.SaveLocation)
    res = RunSimulation(
        SimGeometry = geom,
        SimMetaData = meta,
        SimConstants = consts,
        SimKernel = SimKernel,
        SimLogger = logger,
        SimParticles = particles,
        SimViscosity = ArtificialViscosity(),
        SimDensityDiffusion = LinearDensityDiffusion(),
        SimTimeStepping = SymplecticTimeStepping(),
        ParticleNormalsPath = inputpath("still_wedge_mdbc", "StillWedge_Dp0.02_GhostNodes_Correct.csv"),
    )
    CUDA.synchronize()

    # Fluid accuracy metrics (hydrostatic target: v == 0)
    fluid_idx = findall(==(Fluid), particles.Type)
    v_sq = 0.0
    v_max = 0.0
    for i in fluid_idx
        vi = particles.Velocity[i]
        s2 = Float64(dot(vi, vi))
        v_sq += s2
        v_max = max(v_max, sqrt(s2))
    end
    v_rms = sqrt(v_sq / length(fluid_idx))
    t_ms = loop_time(res.performance.phase_timings) * 1e3
    steps = res.performance.steps
    return (t_ms = t_ms, steps = steps, v_rms = v_rms, v_max = v_max)
end

function benchmark_gpu_simulation(; rounds = 3)
    dev = CUDA.name(CUDA.device())
    println("=== Part 2: GPU StillWedgeMDBC (2D, Float32, T = 1.0 s) on $dev ===")
    save = mktempdir()

    # Warmup all kernels
    for (name, k) in KERNELS
        run_still_wedge_case(k, Float32, save; sim_time = Float32(0.05))
    end

    results = Dict{String, Vector{NamedTuple}}()
    for (name, _) in KERNELS
        results[name] = NamedTuple[]
    end

    for r in 1:rounds
        order = isodd(r) ? KERNELS : reverse(KERNELS)
        for (name, k) in order
            push!(results[name], run_still_wedge_case(k, Float32, save; sim_time = Float32(1.0)))
        end
    end

    c2_ms = median([x.t_ms for x in results["WendlandC2"]])
    @printf("%-14s | %8s | %6s | %9s | %7s | %10s | %10s\n",
        "Kernel", "Time(ms)", "Steps", "us/step", "vs C2", "v_rms(m/s)", "v_max(m/s)")
    println("-"^78)
    for (name, _) in KERNELS
        xs = results[name]
        med_ms = median([x.t_ms for x in xs])
        steps = xs[1].steps
        us_per_step = (med_ms * 1e3) / steps
        rel = c2_ms / med_ms
        @printf("%-14s | %8.2f | %6d | %9.2f | %6.2fx | %10.4e | %10.4e\n",
            name, med_ms, steps, us_per_step, rel, xs[1].v_rms, xs[1].v_max)
    end
    try
        rm(save; recursive = true, force = true)
    catch
    end
end

benchmark_operator_accuracy()
benchmark_gpu_simulation()
