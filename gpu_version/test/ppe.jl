using Test
using CUDA
using LinearAlgebra: norm
using Random: MersenneTwister
using Statistics: mean
using StaticArrays
using SPHExampleGPU
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!
using SPHExampleGPU.ProduceHDFVTK.HDF5: h5open

@testset "GPU Matrix-Free PPE & ISPHTimeStepping" begin
    @test CUDA.functional()

    @testset "Low-level PCG divergence projection (2D closed box)" begin
        dx = 0.05f0
        h = 1.5f0 * dx
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)

        pos = SVector{2, Float32}[]
        vel = SVector{2, Float32}[]
        ptype = Int32[]
        for j in -3:23, i in -3:23
            x = i * dx
            y = j * dx
            is_fluid = (0 <= i <= 20) && (0 <= j <= 20)
            push!(pos, SVector{2, Float32}(x, y))
            s = is_fluid ? Float32(sin(pi * x) * sin(pi * y)) : 0.0f0
            push!(vel, SVector{2, Float32}(s, s))
            push!(ptype, is_fluid ? Int32(Fluid) : Int32(Fixed))
        end

        n = length(pos)
        d_pos = CuArray(pos)
        d_vel = CuArray(vel)
        d_ptype = CuArray(ptype)
        d_pos_s = similar(d_pos)
        d_vel_s = similar(d_vel)
        d_ptype_s = similar(d_ptype)
        d_acc = CUDA.zeros(SVector{2, Float32}, n)
        d_p = CUDA.zeros(Float32, n)

        grid_ws = CellListWorkspace{2, Float32}(n)
        update_cell_list!(grid_ws, d_pos, kernel.H⁻¹, (d_pos, d_vel, d_ptype), (d_pos_s, d_vel_s, d_ptype_s))
        d_pos, d_vel, d_ptype = d_pos_s, d_vel_s, d_ptype_s

        ws = PPEWorkspace{Float32}(n)
        dt = 0.005f0

        iters, rel_res = solve_ppe!(
            d_p, ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
            kernel, consts, dt; rtol = 1e-4, maxiter = 300,
        )
        @test iters > 0
        @test rel_res <= 1e-4

        div_before = sqrt(Float64(sum(abs2, ws.b)))
        launch_ppe_project!(d_acc, d_p, d_pos, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, consts.ρ₀)
        @. d_vel = d_vel + dt * d_acc
        launch_ppe_rhs!(ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, consts.ρ₀, dt)
        div_after = sqrt(Float64(sum(abs2, ws.b)))

        @info "GPU PPE projection test" iters rel_res div_before div_after reduction = div_before / div_after
        @test div_after < 0.25 * div_before
    end

    @testset "WCSPH zero-overhead Pressure buffer check" begin
        pts = [SVector(0.0f0, 0.0f0), SVector(0.1f0, 0.0f0)]
        geoms = [SPHGeometry{2, Float32}(pts; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
        meta_wc = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "wc_check", SaveLocation = mktempdir(),
        )
        sp_wc = AllocateDataStructures(geoms, meta_wc)
        @test !hasproperty(sp_wc, :Pressure)
        gpu_wc = upload_particles(sp_wc, meta_wc)
        @test !hasproperty(gpu_wc, :Pressure)
        @test !hasproperty(gpu_wc.scratch, :Pressure)
    end

    @testset "RunSimulation 2D Hydrostatic Free-Surface Tank + Adami BC + Probe + VTKHDF" begin
        dx = 0.05
        h = 1.5 * dx
        nx, ny = 12, 10
        walls = SVector{2, Float64}[]
        fluid = SVector{2, Float64}[]
        for j in -3:(ny + 4), i in -3:(nx + 2)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if j < 0 || i < 0 || i >= nx
                j <= ny + 2 && push!(walls, p)
            elseif j < ny
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
        ]
        save_dir = mktempdir()
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_hydro",
            SaveLocation = save_dir,
            SimulationTime = 0.05,
            OutputTimes = 0.025,
            OutputVariables = ["Density", "Pressure", "Velocity", "Acceleration", "Type", "GroupMarker"],
            ExportSingleVTKHDF = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
            TimeSteppingMode = ISPHTimeStepping(
                rtol = 1e-4,
                maxiter = 200,
                free_surface = true,
                free_surface_threshold = 0.75,
                density_invariant = true,
                density_relaxation = 0.01,
                boundary_pressure_bc = :adami,
                shifting_strength = 0.2,
                fixed_dt = 0.005,
            ),
        )
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        @test hasproperty(sp, :Pressure)
        probes = MeasurementConfig(
            pressure_probes = [MeasurementProbe("BottomCenter", SVector(0.3, 0.075))],
        )
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = meta.TimeSteppingMode,
            SimMeasurements = probes,
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 10
        vtk_path = joinpath(save_dir, "isph_hydro.vtkhdf")
        @test isfile(vtk_path)
        h5open(vtk_path, "r") do f
            root = haskey(f, "VTKHDF/Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
            p_all = read(root["PointData/Pressure"])
            t_all = read(root["PointData/Type"])
            pts = read(root["Points"])
            n_last = Int(read(root["NumberOfPoints"])[end])
            off = Int(read(root["Steps/PointOffsets"])[end])
            cols = (off + 1):(off + n_last)
            p_f = [p_all[k] for k in cols if t_all[k] == Int(Fluid)]
            y_f = [pts[2, k] for k in cols if t_all[k] == Int(Fluid)]
            @test all(isfinite, p_f)
            # Hydrostatic pressure at bottom (~1000 * 9.81 * 0.45 ≈ 4414 Pa) > top (~0 Pa)
            p_bot = sum(p for (p, y) in zip(p_f, y_f) if y < 0.12) / count(<(0.12), y_f)
            p_top = sum(p for (p, y) in zip(p_f, y_f) if y > 0.42) / count(>(0.42), y_f)
            @info "ISPH 2D Hydrostatic check" p_bot p_top expected_bot = 1000.0 * 9.81 * 0.425
            @test p_bot > 2500.0
            @test abs(p_top) < 800.0
            @test p_bot > p_top
        end
    end

    @testset "RunSimulation 2D PeriodicBox + All Viscosity Models" begin
        dx = 0.1
        h = 1.5 * dx
        nx, ny = 10, 10
        fluid = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in 0:(ny - 1), i in 0:(nx - 1)] |> vec
        vels = [SVector(Float32(sin(2pi * p[1]) * cos(2pi * p[2])),
                        Float32(-cos(2pi * p[1]) * sin(2pi * p[2]))) for p in fluid]
        for visc in (ZeroViscosity(), Laminar(ν₀ = 0.01), MonaghanGingold(ν₀ = 0.01),
                     ArtificialViscosity(α = 0.05), LaminarSPS(ν₀ = 0.01))
            geoms = [SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
            save_dir = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_per",
                SaveLocation = save_dir,
                SimulationTime = 0.02,
                OutputTimes = 0.02,
                OutputVariables = ["Pressure", "Velocity"],
                ExportSingleVTKHDF = true,
                VisualizeInParaview = false,
                OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)),
            )
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(save_dir)
            sp = AllocateDataStructures(geoms, meta)
            sp.Velocity .= vels
            res = RunSimulation(
                SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                SimViscosity = visc,
                SimDensityDiffusion = ZeroDensityDiffusion(),
                SimTimeStepping = ISPHTimeStepping(rtol = 1e-3, maxiter = 80, fixed_dt = 0.005),
            )
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            @test res.final_state.iteration >= 4
            @test all(v -> all(isfinite, v), sp.Velocity)
        end
    end

    @testset "RunSimulation 2D SimMotion + GPUBoundaryForces + ExportGridCells" begin
        dx = 0.1
        h = 1.5 * dx
        nx, ny = 12, 8
        walls = SVector{2, Float64}[]
        fluid = SVector{2, Float64}[]
        body = SVector{2, Float64}[]
        for j in -3:(ny + 2), i in -3:(nx + 2)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if !(0 <= i < nx && 0 <= j < ny)
                push!(walls, p)
            elseif 3 <= i <= 4 && 3 <= j <= 4
                push!(body, p)
            else
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            SPHGeometry{2, Float32}(body; Density = 1000.0f0, GroupMarker = 3, Type = Moving),
        ]
        motion = PrescribedMotion(
            3;
            translation = SampledTrajectory([0.0, 0.1], [SVector(0.0, 0.0), SVector(0.05, 0.0)];
                velocities = [SVector(0.5, 0.0), SVector(0.5, 0.0)]),
        )
        save_dir = mktempdir()
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_motion",
            SaveLocation = save_dir,
            SimulationTime = 0.02,
            OutputTimes = 0.02,
            OutputVariables = ["Pressure", "Velocity", "Acceleration", "Type", "GroupMarker"],
            ExportSingleVTKHDF = true,
            ExportGridCells = true,
            GPUBoundaryForces = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
        )
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimMotion = motion,
            SimTimeStepping = ISPHTimeStepping(rtol = 1e-3, maxiter = 100, fixed_dt = 0.005),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 4
        # Body particles moved and experienced nonzero drag acceleration
        body_idx = findall(==(Moving), sp.Type)
        @test !isempty(body_idx)
        body_fx = sum(sp.Acceleration[i][1] for i in body_idx)
        @test isfinite(body_fx) && body_fx < 0.0
    end

    @testset "RunSimulation 3D Free-Surface Gravity Box + Density-Invariant + Adami BC" begin
        dx = 0.1
        h = 1.5 * dx
        nx, ny, nz = 5, 5, 5
        walls = SVector{3, Float64}[]
        fluid = SVector{3, Float64}[]
        for k in -2:(nz + 1), j in -2:(ny + 1), i in -2:(nx + 1)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
            if k < 0 || i < 0 || i >= nx || j < 0 || j >= ny
                k <= nz && push!(walls, p)
            elseif k < nz
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{3, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{3, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
        ]
        save_dir = mktempdir()
        meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_3d",
            SaveLocation = save_dir,
            SimulationTime = 0.02,
            OutputTimes = 0.02,
            OutputVariables = ["Pressure", "Velocity", "Type"],
            ExportSingleVTKHDF = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
        )
        consts = SimulationConstants{Float32}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(
                rtol = 1e-3, maxiter = 100, free_surface = true,
                density_invariant = true, boundary_pressure_bc = :adami, fixed_dt = 0.005,
            ),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 4
        @test all(v -> all(isfinite, v), sp.Velocity)
    end

    @testset "RunSimulation 2D Floating Rigid Body in ISPH" begin
        dx = 0.05
        h = 1.5 * dx
        nx, ny = 12, 10
        walls = SVector{2, Float64}[]
        fluid = SVector{2, Float64}[]
        flt = SVector{2, Float64}[]
        for j in -3:(ny + 2), i in -3:(nx + 2)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if j < 0 || i < 0 || i >= nx
                push!(walls, p)
            elseif 5 <= i <= 6 && 6 <= j <= 7
                push!(flt, p)
            elseif j < ny
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            SPHGeometry{2, Float32}(flt; Density = 500.0f0, GroupMarker = 3, Type = Floating,
                Floating = FloatingDetails(RelativeWeight = 0.5f0)),
        ]
        save_dir = mktempdir()
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_float",
            SaveLocation = save_dir,
            SimulationTime = 0.025,
            OutputTimes = 0.025,
            OutputVariables = ["Pressure", "Velocity", "Type"],
            ExportSingleVTKHDF = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
        )
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(
                rtol = 1e-3, maxiter = 120, free_surface = true,
                boundary_pressure_bc = :adami, fixed_dt = 0.005,
            ),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 5
        @test all(x -> all(isfinite, x), sp.Position)
        @test all(v -> all(isfinite, v), sp.Velocity)
    end

    @testset "2nd-order Taylor velocity correction on ISPH shifting (2D/3D, Float32/Float64)" begin
        for D in (2, 3), T in (Float32, Float64)
            rng = MersenneTwister(42)
            dx = T(0.1)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), c₀ = T(10.0))
            N = D == 2 ? 12 : 7
            pos = SVector{D, T}[]
            ptype = Int32[]
            if D == 2
                for j in -3:(N + 2), i in -3:(N + 2)
                    is_f = (0 <= i < N) && (0 <= j < N)
                    jit = is_f ? SVector{2, T}(T(0.18 * (rand(rng) - 0.5)) * dx, T(0.18 * (rand(rng) - 0.5)) * dx) : zero(SVector{2, T})
                    push!(pos, SVector{2, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx) + jit)
                    push!(ptype, is_f ? Int32(Fluid) : Int32(Fixed))
                end
            else
                for k in -2:(N + 1), j in -2:(N + 1), i in -2:(N + 1)
                    is_f = (0 <= i < N) && (0 <= j < N) && (0 <= k < N)
                    jit = is_f ? SVector{3, T}(T(0.18 * (rand(rng) - 0.5)) * dx, T(0.18 * (rand(rng) - 0.5)) * dx, T(0.18 * (rand(rng) - 0.5)) * dx) : zero(SVector{3, T})
                    push!(pos, SVector{3, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx) + jit)
                    push!(ptype, is_f ? Int32(Fluid) : Int32(Fixed))
                end
            end
            A = D == 2 ? SMatrix{2, 2, T}(T(1.3), T(-0.7), T(2.1), T(-1.3)) :
                         SMatrix{3, 3, T}(T(1.2), T(-0.5), T(0.4), T(0.8), T(-0.9), T(0.3), T(-0.6), T(0.7), T(-0.3))
            v0 = D == 2 ? SVector{2, T}(T(0.4), T(-0.2)) : SVector{3, T}(T(0.4), T(-0.2), T(0.1))
            vel = [v0 + A * p for p in pos]
            n = length(pos)
            grid_ws = CellListWorkspace{D, T}(n)
            d_pos0 = CuArray(pos); d_vel0 = CuArray(vel); d_pt0 = CuArray(ptype)
            d_pos_s = similar(d_pos0); d_vel_s = similar(d_vel0); d_pt_s = similar(d_pt0)
            update_cell_list!(grid_ws, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0), (d_pos_s, d_vel_s, d_pt_s))
            ws = PPEWorkspace{T}(n)
            d_sh = CUDA.zeros(SVector{D, T}, n)
            d_vsh = CUDA.zeros(SVector{D, T}, n)
            sc = T(0.5) * h * h
            ms = T(0.1) * dx

            # 1st-order (no velocity correction) vs 2nd-order Taylor correction
            dp0 = copy(d_pos_s); dv0 = copy(d_vel_s)
            launch_isph_shift!(d_sh, d_vsh, ws, dp0, dv0, d_pt_s, grid_ws.CellStart, grid_ws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, sc, ms; velocity_correction = false)
            dp1 = copy(d_pos_s); dv1 = copy(d_vel_s)
            launch_isph_shift!(d_sh, d_vsh, ws, dp1, dv1, d_pt_s, grid_ws.CellStart, grid_ws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, sc, ms; velocity_correction = true)

            hp0 = Array(dp0); hv0 = Array(dv0)
            hp1 = Array(dp1); hv1 = Array(dv1)
            hp_ref = Array(d_pos_s); hv_ref = Array(d_vel_s); hpt = Array(d_pt_s)
            fidx = findall(==(Int32(Fluid)), hpt)
            widx = findall(!=(Int32(Fluid)), hpt)
            err_no_corr = maximum(norm(hv0[k] - (v0 + A * hp0[k])) for k in fidx)
            err_taylor = maximum(norm(hv1[k] - (v0 + A * hp1[k])) for k in fidx)
            @test err_no_corr > T(1e-3)
            @test err_taylor < (T === Float32 ? 1e-5 : 1e-12)
            # Non-fluid particles must stay bit-exact unchanged
            @test all(k -> hp1[k] == hp_ref[k] && hv1[k] == hv_ref[k], widx)
        end

        # Backward-compatible 11-arg signature shifts positions without requiring Velocity
        dx = 0.1f0; h = 1.5f0 * dx
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)
        pos_b = [SVector{2, Float32}((i + 0.5f0 + (i == 4 && j == 4 ? 0.2f0 : 0.0f0)) * dx, (j + 0.5f0) * dx) for j in 0:7, i in 0:7] |> vec
        pt_b = fill(Int32(Fluid), length(pos_b))
        d_pb = CuArray(pos_b); d_ptb = CuArray(pt_b)
        d_pbs = similar(d_pb); d_ptbs = similar(d_ptb)
        gws = CellListWorkspace{2, Float32}(length(pos_b))
        update_cell_list!(gws, d_pb, kernel.H⁻¹, (d_pb, d_ptb), (d_pbs, d_ptbs))
        d_pb_before = copy(d_pbs)
        ws_b = PPEWorkspace{Float32}(length(pos_b))
        d_shb = CUDA.zeros(SVector{2, Float32}, length(pos_b))
        launch_isph_shift!(d_shb, ws_b, d_pbs, d_ptbs, gws.CellStart, gws.grid_dev,
            kernel, consts.m₀, consts.ρ₀, 0.5f0 * h * h, 0.1f0 * dx)
        @test maximum(norm, Array(d_pbs) .- Array(d_pb_before)) > 1e-4

        # Spatial refinement on smooth nonlinear periodic Taylor-Green field: +2 orders with Taylor remap
        v_tg(x) = SVector{2, Float64}(sin(2pi * x[1]) * cos(2pi * x[2]), -cos(2pi * x[1]) * sin(2pi * x[2]))
        rmses = Dict{Bool, Vector{Float64}}(false => Float64[], true => Float64[])
        for vc in (false, true), N in (16, 32, 64)
            dx_n = 1.0 / N; h_n = 1.5 * dx_n
            kn = SPHKernelInstance{2, Float64}(WendlandC2(); h = h_n)
            cn = SimulationConstants{Float64}(2; dx = dx_n, ρ₀ = 1000.0, c₀ = 10.0)
            per_n = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0))
            pts = [SVector{2, Float64}((i + 0.5 + 0.2 * sin(2pi * (i + 0.5) / N)) * dx_n,
                                       (j + 0.5 + 0.2 * cos(2pi * (j + 0.5) / N)) * dx_n)
                   for j in 0:(N - 1), i in 0:(N - 1)] |> vec
            vels = [v_tg(p) for p in pts]
            pt = fill(Int32(Fluid), length(pts))
            g = CellListWorkspace{2, Float64}(length(pts))
            dp = CuArray(pts); dv = CuArray(vels); dpt = CuArray(pt)
            dps = similar(dp); dvs = similar(dv); dpts = similar(dpt)
            update_cell_list!(g, dp, kn.H⁻¹, (dp, dv, dpt), (dps, dvs, dpts))
            w = PPEWorkspace{Float64}(length(pts))
            sh = CUDA.zeros(SVector{2, Float64}, length(pts))
            vsh = CUDA.zeros(SVector{2, Float64}, length(pts))
            launch_isph_shift!(sh, vsh, w, dps, dvs, dpts, g.CellStart, g.grid_dev,
                kn, cn.m₀, cn.ρ₀, 0.5 * h_n * h_n, 0.2 * dx_n;
                velocity_correction = vc, periodicity = per_n)
            hp = Array(dps); hv = Array(dvs)
            push!(rmses[vc], sqrt(mean(sum(abs2, hv[k] - v_tg(hp[k])) for k in eachindex(hp))))
        end
        order_1st = log2(rmses[false][2] / rmses[false][3])
        order_2nd = log2(rmses[true][2] / rmses[true][3])
        @test order_2nd > order_1st + 1.5
        @test rmses[true][3] < 0.01 * rmses[false][3]
    end

    @testset "Clearance-aware wall-normal projection near boundaries (2D & 3D)" begin
        for D in (2, 3)
            T = Float32
            dx = T(0.05)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), c₀ = T(10.0))
            pos = SVector{D, T}[]
            ptype = Int32[]
            if D == 2
                # Thin 1-layer floor at j=-1 creates raw shift into wall (-y); perturb (i=6, j=0) in x
                for j in -1:8, i in 0:12
                    xoff = (j == 0 && i == 6) ? T(0.25) * dx : zero(T)
                    push!(pos, SVector{2, T}((i + T(0.5)) * dx + xoff, (j + T(0.5)) * dx))
                    push!(ptype, j >= 0 ? Int32(Fluid) : Int32(Fixed))
                end
            else
                for k in -1:6, j in 0:8, i in 0:8
                    xoff = (k == 0 && i == 4 && j == 4) ? T(0.25) * dx : zero(T)
                    push!(pos, SVector{3, T}((i + T(0.5)) * dx + xoff, (j + T(0.5)) * dx, (k + T(0.5)) * dx))
                    push!(ptype, k >= 0 ? Int32(Fluid) : Int32(Fixed))
                end
            end
            vel = [D == 2 ? SVector{2, T}(T(5) * p[2], zero(T)) : SVector{3, T}(T(5) * p[3], zero(T), zero(T)) for p in pos]
            n = length(pos)
            gws = CellListWorkspace{D, T}(n)
            dp0 = CuArray(pos); dv0 = CuArray(vel); dpt0 = CuArray(ptype)
            dps = similar(dp0); dvs = similar(dv0); dpts = similar(dpt0)
            update_cell_list!(gws, dp0, kernel.H⁻¹, (dp0, dv0, dpt0), (dps, dvs, dpts))
            ws = PPEWorkspace{T}(n)
            d_sh = CUDA.zeros(SVector{D, T}, n)
            d_vsh = CUDA.zeros(SVector{D, T}, n)
            target = D == 2 ? SVector{2, T}(T(6.75) * dx, T(0.5) * dx) : SVector{3, T}(T(4.75) * dx, T(4.5) * dx, T(0.5) * dx)
            hp_ref = Array(dps)
            idx = argmin([norm(hp_ref[k] - target) for k in eachindex(hp_ref)])

            dp_raw = copy(dps); dv_raw = copy(dvs)
            launch_isph_shift!(d_sh, d_vsh, ws, dp_raw, dv_raw, dpts, gws.CellStart, gws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, T(0.5) * h * h, T(0.1) * dx;
                velocity_correction = true, wall_normal_projection = false)
            sh_raw = Array(d_sh)[idx]

            dp_prj = copy(dps); dv_prj = copy(dvs)
            launch_isph_shift!(d_sh, d_vsh, ws, dp_prj, dv_prj, dpts, gws.CellStart, gws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, T(0.5) * h * h, T(0.1) * dx;
                velocity_correction = true, wall_normal_projection = true)
            sh_prj = Array(d_sh)[idx]
            v_prj = Array(dv_prj)[idx]
            p_prj = Array(dp_prj)[idx]

            # Raw shift dives into the thin floor; projection kills inward normal shift while keeping tangential shift
            @test sh_raw[D] < -1e-3
            @test abs(sh_prj[D]) < 1e-4 * abs(sh_raw[D]) + 1e-5
            @test abs(sh_prj[1]) > 1e-3
            # Remapped Couette velocity matches exact linear shear at shifted position
            v_exact_prj = D == 2 ? SVector{2, T}(T(5) * p_prj[2], zero(T)) : SVector{3, T}(T(5) * p_prj[3], zero(T), zero(T))
            @test norm(v_prj - v_exact_prj) < 1e-4
        end

        # Compressed particle (d_n = 0.7 dx) next to a full wall keeps restorative outward shift (+y)
        dx = 0.05f0; h = 1.5f0 * dx
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)
        pos_c = SVector{2, Float32}[]; pt_c = Int32[]
        for j in -3:8, i in 0:12
            y = (j == 0 && i == 6) ? 0.2f0 * dx : (j + 0.5f0) * dx # 0.7 dx from j=-1 wall at -0.5 dx
            push!(pos_c, SVector{2, Float32}((i + 0.5f0) * dx, y))
            push!(pt_c, j >= 0 ? Int32(Fluid) : Int32(Fixed))
        end
        vel_c = [SVector{2, Float32}(2.0f0 * p[2], 0.0f0) for p in pos_c]
        gws_c = CellListWorkspace{2, Float32}(length(pos_c))
        dpc = CuArray(pos_c); dvc = CuArray(vel_c); dptc = CuArray(pt_c)
        dpcs = similar(dpc); dvcs = similar(dvc); dptcs = similar(dptc)
        update_cell_list!(gws_c, dpc, kernel.H⁻¹, (dpc, dvc, dptc), (dpcs, dvcs, dptcs))
        wsc = PPEWorkspace{Float32}(length(pos_c))
        d_shc = CUDA.zeros(SVector{2, Float32}, length(pos_c))
        d_vshc = CUDA.zeros(SVector{2, Float32}, length(pos_c))
        hp_c0 = Array(dpcs)
        ic = argmin([norm(hp_c0[k] - SVector{2, Float32}(6.5f0 * dx, 0.2f0 * dx)) for k in eachindex(hp_c0)])
        launch_isph_shift!(d_shc, d_vshc, wsc, dpcs, dvcs, dptcs, gws_c.CellStart, gws_c.grid_dev,
            kernel, consts.m₀, consts.ρ₀, 0.5f0 * h * h, 0.1f0 * dx;
            velocity_correction = true, wall_normal_projection = true)
        @test Array(d_shc)[ic][2] > 1e-3
        # Free-surface marked particle gets zero position and zero velocity shift
        fill!(wsc.free_surface, UInt8(1))
        dp_fs0 = copy(dpcs); dv_fs0 = copy(dvcs)
        launch_isph_shift!(d_shc, d_vshc, wsc, dpcs, dvcs, dptcs, gws_c.CellStart, gws_c.grid_dev,
            kernel, consts.m₀, consts.ρ₀, 0.5f0 * h * h, 0.1f0 * dx;
            free_surface = true, velocity_correction = true, wall_normal_projection = true)
        @test Array(dpcs) == Array(dp_fs0)
        @test Array(dvcs) == Array(dv_fs0)
    end
end

