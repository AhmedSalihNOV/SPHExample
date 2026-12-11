using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra

function _build_restart_dambreak_case(save_dir::AbstractString;
    T::Type = Float32,
    sim_time::Float64 = 0.08,
    output_each::Float64 = 0.02,
    dx_val = 0.02,
    rho0_val = 1000.0,
    visc_alpha = 0.01,
    kernel = WendlandC2,
    diffusion = LinearDensityDiffusion(),
    time_stepping = SymplecticTimeStepping(),
    clip_to_output::Bool = true,
)
    dx = T(dx_val)
    SimConstants = SimulationConstants{T}(2; ρ₀ = T(rho0_val), dx = dx, c₀ = T(20.0))
    SimKernel = SPHKernelInstance{2, T}(kernel === CubicSpline ? CubicSpline{T}() : kernel(); h = T(1.2) * dx)
    SimMetaData = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "RestartDamBreak2D",
        SaveLocation = String(save_dir),
        SimulationTime = sim_time,
        OutputEach = output_each,
        VisualizeInParaview = false,
        OpenLogFile = false,
        GPUClipTimeStepToOutput = clip_to_output,
        GPUAsyncOutput = false,
    )

    # Small 2D dam-break tank with fluid column and fixed walls
    wall_pts = SVector{2, T}[]
    for x in 0.0:dx_val:0.60, y in 0.0:dx_val:0.04
        push!(wall_pts, SVector{2, T}(x, y))
    end
    for x in (0.0, dx_val, 0.56, 0.56 + dx_val), y in (0.04 + dx_val):dx_val:0.40
        push!(wall_pts, SVector{2, T}(x, y))
    end
    fluid_pts = SVector{2, T}[]
    for x in 0.06:dx_val:0.24, y in 0.06:dx_val:0.24
        push!(fluid_pts, SVector{2, T}(x, y))
    end

    SimGeometry = SPHGeometry{2, T}[
        SPHGeometry{2, T}(;
            Particles = particle_struct_array(wall_pts, SimConstants.ρ₀),
            Type = Fixed,
            GroupMarker = 1,
        ),
        SPHGeometry{2, T}(;
            Particles = particle_struct_array(fluid_pts, SimConstants.ρ₀),
            Type = Fluid,
            GroupMarker = 2,
        ),
    ]
    SimParticles = AllocateDataStructures(SimGeometry, SimMetaData)
    SimLogger = SimulationLogger(String(save_dir))
    return (;
        SimGeometry,
        SimMetaData,
        SimConstants,
        SimKernel,
        SimLogger,
        SimParticles,
        SimViscosity = ArtificialViscosity(; α = T(visc_alpha)),
        SimDensityDiffusion = diffusion,
        SimTimeStepping = time_stepping,
    )
end

function _compare_particles_by_id(p1, p2)
    @test length(p1) == length(p2)
    idx2 = Dict{Int, Int}()
    for (j, id) in enumerate(p2.ID)
        idx2[Int(id)] = j
    end
    max_pos_diff = 0.0
    max_vel_diff = 0.0
    max_rho_diff = 0.0
    for (i, id) in enumerate(p1.ID)
        j = idx2[Int(id)]
        @test p1.Type[i] == p2.Type[j]
        @test p1.GroupMarker[i] == p2.GroupMarker[j]
        max_pos_diff = max(max_pos_diff, norm(Float64.(p1.Position[i]) - Float64.(p2.Position[j])))
        max_vel_diff = max(max_vel_diff, norm(Float64.(p1.Velocity[i]) - Float64.(p2.Velocity[j])))
        max_rho_diff = max(max_rho_diff, abs(Float64(p1.Density[i]) - Float64(p2.Density[j])))
    end
    return (; max_pos_diff, max_vel_diff, max_rho_diff)
end

@testset "Simulation restart" begin
    if !CUDA.functional()
        @warn "Skipping GPU simulation restart tests because CUDA is not functional."
    else
        @testset "Restart from arbitrary mid-run time-step matches uninterrupted run" begin
            t_end = 0.08
            t_split = 0.037 # Arbitrary non-output-aligned time-step

            # 1. Uninterrupted reference run: 0 -> t_end
            dir_ref = mktempdir()
            ref_case = _build_restart_dambreak_case(dir_ref; sim_time = t_end, output_each = 0.02)
            res_ref = RunSimulation(; ref_case...)
            @test res_ref.termination_reason == :completed
            @test isapprox(res_ref.final_state.time, t_end; atol = 1e-6)

            # 2. First leg: 0 -> t_split, save checkpoint to disk
            dir_part1 = mktempdir()
            part1_case = _build_restart_dambreak_case(dir_part1; sim_time = t_split, output_each = 0.02)
            res_part1 = RunSimulation(; part1_case...)
            @test res_part1.termination_reason == :completed
            @test isapprox(res_part1.final_state.time, t_split; atol = 1e-6)

            ckpt = capture_restart_checkpoint(res_part1;
                SimMetaData = part1_case.SimMetaData,
                SimConstants = part1_case.SimConstants,
                SimKernel = part1_case.SimKernel,
                SimViscosity = part1_case.SimViscosity,
                SimDensityDiffusion = part1_case.SimDensityDiffusion,
                SimTimeStepping = part1_case.SimTimeStepping,
            )
            ckpt_path = joinpath(dir_part1, "checkpoint.h5")
            save_restart_checkpoint(ckpt_path, ckpt)
            @test isfile(ckpt_path)

            # 3. Second leg: restart from checkpoint file (t_split -> t_end)
            dir_part2 = mktempdir()
            part2_case = _build_restart_dambreak_case(dir_part2; sim_time = t_end, output_each = 0.02)
            res_part2 = RunSimulation(; part2_case..., SimRestart = ckpt_path)
            @test res_part2.termination_reason == :completed
            @test isapprox(res_part2.final_state.time, t_end; atol = 1e-6)
            @test res_part2.final_state.iteration > res_part1.final_state.iteration

            # Compare uninterrupted vs restarted particle states
            diffs = _compare_particles_by_id(res_ref.final_state.particles, res_part2.final_state.particles)
            dx = Float64(ref_case.SimConstants.dx)
            @test diffs.max_pos_diff < 1e-3 * dx
            @test diffs.max_vel_diff < 5e-3
            @test diffs.max_rho_diff < 0.5
        end

        @testset "Restart from any saved VTKHDF frame matches uninterrupted run" begin
            t_end = 0.08
            dir_ref = mktempdir()
            ref_case = _build_restart_dambreak_case(dir_ref; sim_time = t_end, output_each = 0.02)
            res_ref = RunSimulation(; ref_case...)

            vtk_path = joinpath(dir_ref, "RestartDamBreak2D.vtkhdf")
            @test isfile(vtk_path)

            # Restart from frame 3 (t = 0.04)
            ckpt_vtk = load_restart_checkpoint(vtk_path; step = 3)
            @test isapprox(ckpt_vtk.time, 0.04; atol = 1e-5)

            dir_restart = mktempdir()
            restart_case = _build_restart_dambreak_case(dir_restart; sim_time = t_end, output_each = 0.02)
            res_restart = RunSimulation(; restart_case..., SimRestart = ckpt_vtk)
            @test res_restart.termination_reason == :completed
            @test isapprox(res_restart.final_state.time, t_end; atol = 1e-6)

            diffs = _compare_particles_by_id(res_ref.final_state.particles, res_restart.final_state.particles)
            dx = Float64(ref_case.SimConstants.dx)
            @test diffs.max_pos_diff < 1e-3 * dx
            @test diffs.max_vel_diff < 5e-3
            @test diffs.max_rho_diff < 0.5
        end

        @testset "Base parameter mismatch validation" begin
            dir1 = mktempdir()
            c1 = _build_restart_dambreak_case(dir1; sim_time = 0.02, output_each = 0.02)
            res1 = RunSimulation(; c1...)
            ckpt = capture_restart_checkpoint(res1;
                SimMetaData = c1.SimMetaData,
                SimConstants = c1.SimConstants,
                SimKernel = c1.SimKernel,
                SimViscosity = c1.SimViscosity,
                SimDensityDiffusion = c1.SimDensityDiffusion,
                SimTimeStepping = c1.SimTimeStepping,
            )

            # Different reference density
            c_rho = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, rho0_val = 1025.0)
            @test_throws ArgumentError RunSimulation(; c_rho..., SimRestart = ckpt)

            # Different viscosity parameter
            c_visc = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, visc_alpha = 0.05)
            @test_throws ArgumentError RunSimulation(; c_visc..., SimRestart = ckpt)

            # Different kernel
            c_kern = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, kernel = CubicSpline)
            @test_throws ArgumentError RunSimulation(; c_kern..., SimRestart = ckpt)

            # Different density diffusion
            c_diff = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, diffusion = ZeroDensityDiffusion())
            @test_throws ArgumentError RunSimulation(; c_diff..., SimRestart = ckpt)

            # Different time stepping
            c_ts = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, time_stepping = SingleNeighborTimeStepping())
            @test_throws ArgumentError RunSimulation(; c_ts..., SimRestart = ckpt)

            # SimulationTime < checkpoint.time
            c_time = _build_restart_dambreak_case(mktempdir(); sim_time = 0.01)
            @test_throws ArgumentError RunSimulation(; c_time..., SimRestart = ckpt)
        end
    end
end
