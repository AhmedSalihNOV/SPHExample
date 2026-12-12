using Test
using CUDA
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
end

