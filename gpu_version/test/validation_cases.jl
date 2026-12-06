module ValidationCasesTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays: SVector
using LinearAlgebra: dot, norm
using SHA
using TOML

const VALIDATION_DIR = joinpath(@__DIR__, "..", "validation cases")

@testset "SPHERIC Test 06 official reference fixtures" begin
    ref_dir = joinpath(VALIDATION_DIR, "spheric_test_06", "reference")
    hashes = TOML.parsefile(joinpath(ref_dir, "sha256.toml"))
    for (name, expected_cols) in (
        ("Motion_Body.dat", 4),
        ("Force_Re050.dat", 3),
        ("Force_Re100.dat", 3),
        ("Force_Re150.dat", 3),
    )
        path = joinpath(ref_dir, name)
        @test isfile(path)
        @test bytes2hex(sha256(read(path))) == hashes[name]
        rows = Vector{Float64}[]
        for line in eachline(path)
            s = strip(line)
            (isempty(s) || !occursin(r"^[+-]?[0-9.]", s)) && continue
            vals = parse.(Float64, split(s))
            @test length(vals) == expected_cols && all(isfinite, vals)
            push!(rows, vals)
        end
        table = permutedims(reduce(hcat, rows))
        @test size(table, 1) > 10
        @test all(>(0), diff(table[:, 1]))
        @test table[end, 1] >= 8.0
    end
end

@testset "SPHERIC Tests 02, 03, 05, 10, 12, 13 official reference fixtures" begin
    for folder in ("spheric_test_02", "spheric_test_03", "spheric_test_05", "spheric_test_10", "spheric_test_12", "spheric_test_13")
        ref_dir = joinpath(VALIDATION_DIR, folder, "reference")
        hashes = TOML.parsefile(joinpath(ref_dir, "sha256.toml"))
        @test !isempty(hashes)
        for (name, expected_hash) in hashes
            path = joinpath(ref_dir, name)
            @test isfile(path)
            @test bytes2hex(sha256(read(path))) == expected_hash
        end
    end
end

@testset "Validation scripts parse cleanly" begin
    scripts = (
        joinpath(VALIDATION_DIR, "spheric_test_02", "DamBreak3DObstacle.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_03", "LidDrivenCavity.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_04", "RippledBed.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_05", "WetBedDamBreak.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_06", "MovingSquare.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_10", "SloshingImpact.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_12", "FloatingBodyWaves.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_13", "PerforatedBreakwater.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_14", "FreeHeave3D.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_14", "FreeHeave2D.jl"),
        joinpath(VALIDATION_DIR, "spheric_test_22", "TaylorGreenVortex.jl"),
    )
    for script in scripts
        @test isfile(script)
        expr = Meta.parseall(read(script, String); filename = script)
        @test expr isa Expr
    end
end

if CUDA.functional()
    @testset "Boundary pair-force parity with GPU solver" begin
        for T in (Float32, Float64), background_pressure in (0, 101325)
            constants = SimulationConstants{T}(2; dx = 0.025, c₀ = 40, g = 0, BackgroundPressure = background_pressure)
            kernel = SPHKernelInstance{2, T}(WendlandC2(); h = T(sqrt(2) * 0.025))
            geometry = [
                SPHGeometry{2, T}([SVector(1.99, 2.5)]; Density = 1001, Type = Moving, GroupMarker = 3),
                SPHGeometry{2, T}([SVector(2.02, 2.5)]; Density = 1002, Type = Fluid, GroupMarker = 2),
            ]
            metadata = SimulationMetaData{2, T}(SimulationName = "Pair", SaveLocation = tempdir(),
                GPUBoundaryForces = true, GPUCellSubdivision = 1, GPUXCellSubdivision = 1,
                GPUInteractionFastMath = false)
            host = AllocateDataStructures(geometry, metadata)
            host.Velocity[1] = SVector{2, T}(1, 0)
            gpu = upload_particles(host, metadata)
            support = GPUSupportArrays{2, T}(gpu, metadata)
            cells = CellListWorkspace{2, T}(2)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cells, kernel.H⁻¹; support, constants, kernel)
            function eval_acc(viscosity)
                launch_interactions!(support.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient,
                    support.∇Cᵢ, support.∇◌rᵢ, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cells.CellStart, gpu.CellID, cells.grid_dev, HostStep(T(0.001), zero(T)),
                    ZeroDensityDiffusion(), viscosity, kernel, constants, Val(false), Val(false);
                    lanes = Val(1), boundary_forces = Val(true), fastmath = false)
                return Array(gpu.Acceleration)
            end
            pressure = eval_acc(ZeroViscosity())
            total = eval_acc(Laminar(ν₀ = 0.01))
            pos, vel, rho = Array(gpu.Position), Array(gpu.Velocity), Array(gpu.Density)
            i = findfirst(==(3), Array(gpu.GroupMarker))
            j = findfirst(==(2), Array(gpu.GroupMarker))
            sep = pos[i] - pos[j]
            d2 = dot(sep, sep)
            grad = ∇Wᵢⱼ(kernel, sqrt(d2) * kernel.h⁻¹, sep)
            pi = EquationOfStateGamma7(rho[i], constants.c₀, constants.ρ₀, inv(constants.ρ₀), constants.BackgroundPressure)
            pj = EquationOfStateGamma7(rho[j], constants.c₀, constants.ρ₀, inv(constants.ρ₀), constants.BackgroundPressure)
            expected_pressure = -constants.m₀^2 * (pi + pj) / (rho[i] * rho[j]) * grad
            visc_acc, _ = compute_viscosity(Laminar(ν₀ = 0.01), kernel, constants, nothing, sep,
                vel[i] - vel[j], grad, d2, rho[i], rho[j], inv(rho[i]), inv(rho[j]), 1, 2)
            expected_viscous = constants.m₀ * visc_acc
            tol = T == Float32 ? 1e-4 : 1e-11
            @test constants.m₀ * pressure[i] ≈ expected_pressure rtol = tol
            @test constants.m₀ * (total[i] - pressure[i]) ≈ expected_viscous rtol = tol atol = 8 * eps(T) * norm(expected_pressure)
            @test pressure[i] ≈ -pressure[j] rtol = tol
            @test total[i] ≈ -total[j] rtol = tol
        end
    end

    @testset "Validation scripts GPU smoke tests" begin
        function run_patched_script(script_path, expected_state, replacements...)
            mktempdir() do tmpdir
                src = read(script_path, String)
                src = replace(src,
                    "open_paraview = true" => "open_paraview = false",
                    "OpenLogFile = true" => "OpenLogFile = false",
                    r"SaveLocation = joinpath\(@__DIR__,[^\n]+" => "SaveLocation = $(repr(tmpdir)),",
                    "@__DIR__" => repr(dirname(script_path)),
                    replacements...,
                )
                sandbox = Module()
                particles = redirect_stdout(devnull) do
                    Base.include_string(sandbox, src, script_path)
                end
                @test length(particles) > 0
                @test all(isfinite, particles.Density)
                @test any(name -> isfile(joinpath(tmpdir, name)), expected_state)
            end
        end

        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_02", "DamBreak3DObstacle.jl"),
            ("DamBreak3DComparison.py",),
            "dx = 0.02" => "dx = 0.08",
            "duration = 6.0" => "duration = 0.02",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_03", "LidDrivenCavity.jl"),
            ("CavityComparison_Re100.py",),
            "Re = 1000" => "Re = 100",
            "N = 100" => "N = 20",
            "duration = Re <= 100 ? 15.0 : Re <= 400 ? 25.0 : 35.0" => "duration = 0.05",
            "OutputTimes = 0.5" => "OutputTimes = 0.025",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_04", "RippledBed.jl"),
            ("circulation_paraview.pvsm", "RippledBed_SingleVTKHDFStateFile.py"),
            "dx = 0.0025" => "dx = 0.05",
            "SimulationTime = period" => "SimulationTime = 0.02",
            "OutputTimes = period / 850" => "OutputTimes = 0.01",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_05", "WetBedDamBreak.jl"),
            ("WetBedComparison_d18.py",),
            "dx = 0.002" => "dx = 0.01",
            "duration = wet_depth_mm == 38 ? 0.62 : 0.56" => "duration = 0.04",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_05", "WetBedDamBreak.jl"),
            ("WetBedComparison_d18.py",),
            "boundary_mode = NoMDBC" => "boundary_mode = UpdatedMDBC",
            "dx = 0.002" => "dx = 0.01",
            "duration = wet_depth_mm == 38 ? 0.62 : 0.56" => "duration = 0.04",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_06", "MovingSquare.jl"),
            ("ForceComparison_Re100.py",),
            "dx = 0.025" => "dx = 0.1",
            "SimulationTime = 8.0" => "SimulationTime = 0.04",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_10", "SloshingImpact.jl"),
            ("SloshingComparison_lateral_water.py",),
            "dx = 0.002" => "dx = 0.01",
            "sim_duration = min(cfg.duration, last(ref_times))" => "sim_duration = 0.02",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_10", "SloshingImpact.jl"),
            ("SloshingComparison_lateral_water.py",),
            "boundary_mode = UpdatedMDBC" => "boundary_mode = NoMDBC",
            "dx = 0.002" => "dx = 0.01",
            "sim_duration = min(cfg.duration, last(ref_times))" => "sim_duration = 0.02",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_12", "FloatingBodyWaves.jl"),
            ("FloatingWavesComparison.py",),
            "dx = 0.004" => "dx = 0.02",
            "duration = 10.0" => "duration = 0.04",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_12", "FloatingBodyWaves.jl"),
            ("FloatingWavesComparison.py",),
            "boundary_mode = NoMDBC" => "boundary_mode = UpdatedMDBC",
            "dx = 0.004" => "dx = 0.02",
            "duration = 10.0" => "duration = 0.04",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_13", "PerforatedBreakwater.jl"),
            ("BreakwaterComparison_n1.py",),
            "dx = 0.005" => "dx = 0.01",
            "sim_time = 7.5" => "sim_time = 0.06",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_13", "PerforatedBreakwater.jl"),
            ("BreakwaterComparison_n1.py",),
            "boundary_mode = UpdatedMDBC" => "boundary_mode = SimpleMDBC",
            "dx = 0.005" => "dx = 0.01",
            "sim_time = 7.5" => "sim_time = 0.06",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_14", "FreeHeave3D.jl"),
            ("FreeHeave_Comparison.py", "FreeHeave3D_SingleVTKHDFStateFile.py"),
            "dx = 0.020" => "dx = 0.05",
            "half_width = 1.5" => "half_width = 0.8",
            "sponge_width = 0.6" => "sponge_width = 0.2",
            "SimulationTime = 4.5" => "SimulationTime = 0.01",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_14", "FreeHeave2D.jl"),
            ("FreeHeave_Comparison.py", "FreeHeave2D_SingleVTKHDFStateFile.py"),
            "dx = 0.0125" => "dx = 0.05",
            "half_width = 8.0" => "half_width = 1.0",
            "sponge_width = 1.0" => "sponge_width = 0.2",
            "pause_time = 0.5" => "pause_time = 0.0",
            "SimulationTime = pause_time + 4.5" => "SimulationTime = 0.01",
        )
        run_patched_script(
            joinpath(VALIDATION_DIR, "spheric_test_22", "TaylorGreenVortex.jl"),
            ("TaylorGreenComparison.py",),
            "N = 100" => "N = 24",
            "duration = 1.5" => "duration = 0.04",
        )
    end
end

end
