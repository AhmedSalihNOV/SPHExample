using Test
using Sockets
using StaticArrays
using SPHExampleGPU

@testset "Auto-Tuner (Speed & Precision)" begin
    dx = 0.04
    Dimensions = 2
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(Dimensions; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, CFL = 0.2)
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); dx = FloatType(dx))

    tank = outline(rectangle((0.0, 0.0), 0.8, 0.5); thickness = 2 * dx)
    water = rectangle((2 * dx, 2 * dx), 0.3, 0.25)
    regions = [
        ParticleRegion("Tank", tank, Fixed; include_surface = true),
        ParticleRegion("Water", water, Fluid; include_surface = false),
    ]
    sampled = sample_particles(regions, dx)

    SimGeometry = [
        SPHGeometry{Dimensions, FloatType}(sampled[1].positions; Density = fill(SimConstants.ρ₀, length(sampled[1].positions)), GroupMarker = 1, Type = Fixed),
        SPHGeometry{Dimensions, FloatType}(sampled[2].positions; Density = FloatType.(hydrostatic_density(sampled[2].positions, SimConstants)), GroupMarker = 2, Type = Fluid),
    ]

    SimMetaData = SimulationMetaData{Dimensions, FloatType, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "TunerTest",
        SaveLocation = mktempdir(),
        SimulationTime = 0.1,
        OutputTimes = 0.05,
        GPUUseGraph = false,
        GPUDoublePosition = true,
        GPUOriginShift = false,
        GPUInteractionFastMath = false,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()

    # 1. Tune for Speed (capped at 10 seconds)
    res_speed = auto_tune(
        SimGeometry, SimMetaData, SimConstants, SimKernel,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        mode = :speed,
        max_seconds = 10.0,
        steps_per_candidate = 8,
        warmup_steps = 2,
    )
    @test res_speed isa TuneResult
    @test res_speed.mode == "speed"
    @test res_speed.particle_count == length(sampled[1].positions) + length(sampled[2].positions)
    @test res_speed.dimensions == 2
    @test res_speed.elapsed_seconds <= 12.0  # 10s budget + small teardown tolerance
    @test !isempty(res_speed.candidates)
    @test res_speed.baseline.status == "ok"
    @test res_speed.recommended.status == "ok"
    @test !isempty(res_speed.julia_snippet)
    @test !isempty(res_speed.summary)

    dict_speed = tune_result_to_dict(res_speed)
    json_speed = SPHExampleGPU.LiveViewerModule.to_json(dict_speed)
    @test occursin("\"mode\":\"speed\"", json_speed)
    @test occursin("\"currentParams\"", json_speed)
    @test occursin("\"suggestedParams\"", json_speed)

    # 2. Tune for Precision (capped at 10 seconds)
    SimMetaDataFast = SimulationMetaData{Dimensions, FloatType, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "TunerTestFast",
        SaveLocation = mktempdir(),
        SimulationTime = 0.1,
        OutputTimes = 0.05,
        GPUUseGraph = true,
        GPUDoublePosition = false,
        GPUOriginShift = true,
        GPUInteractionFastMath = true,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
    )
    res_prec = auto_tune(
        SimGeometry, SimMetaDataFast, SimConstants, SimKernel,
        SimViscosity, SimDensityDiffusion, SingleNeighborTimeStepping();
        mode = :precision,
        max_seconds = 10.0,
        steps_per_candidate = 8,
        warmup_steps = 2,
    )
    @test res_prec isa TuneResult
    @test res_prec.mode == "precision"
    @test res_prec.elapsed_seconds <= 12.0
    @test res_prec.recommended.status == "ok"
    @test res_prec.suggested_params["GPUDoublePosition"] == true
    @test res_prec.suggested_params["GPUInteractionFastMath"] == false
    @test res_prec.suggested_params["GPUCellSubdivision"] == 1
    @test res_prec.suggested_params["timeStepping"] == "SymplecticTimeStepping"
    @test !isempty(res_prec.changes)

    # 3. Regression: auto_tune must not fail with EADDRINUSE when SPH_LIVE_VIEWER=1
    #    and SPH_LIVE_PORT is already occupied by a running LiveViewer server.
    port, occupied_sock = Sockets.listenany(ip"127.0.0.1", 18088)
    old_lv = get(ENV, "SPH_LIVE_VIEWER", nothing)
    old_port = get(ENV, "SPH_LIVE_PORT", nothing)
    try
        ENV["SPH_LIVE_VIEWER"] = "1"
        ENV["SPH_LIVE_PORT"] = string(port)
        res_env = auto_tune(
            SimGeometry, SimMetaDataFast, SimConstants, SimKernel,
            SimViscosity, SimDensityDiffusion, SimTimeStepping;
            mode = :speed,
            max_seconds = 6.0,
            steps_per_candidate = 6,
            warmup_steps = 1,
        )
        @test res_env.baseline.status == "ok"
        @test res_env.recommended.status == "ok"
    finally
        close(occupied_sock)
        if old_lv === nothing
            delete!(ENV, "SPH_LIVE_VIEWER")
        else
            ENV["SPH_LIVE_VIEWER"] = old_lv
        end
        if old_port === nothing
            delete!(ENV, "SPH_LIVE_PORT")
        else
            ENV["SPH_LIVE_PORT"] = old_port
        end
    end

    # 4. Unlimited tuning time (enforce_time_budget = false): no candidates skipped for budget
    res_unlim = auto_tune(
        SimGeometry, SimMetaDataFast, SimConstants, SimKernel,
        SimViscosity, SimDensityDiffusion, SingleNeighborTimeStepping();
        mode = :precision,
        enforce_time_budget = false,
        steps_per_candidate = 6,
        warmup_steps = 1,
    )
    @test !isfinite(res_unlim.budget_seconds)
    @test all(c -> c.status != "skipped_budget", res_unlim.candidates)
    dict_unlim = tune_result_to_dict(res_unlim)
    @test dict_unlim["enforceTimeBudget"] == false
    @test dict_unlim["budgetSeconds"] === nothing
end
