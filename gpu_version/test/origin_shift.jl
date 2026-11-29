module OriginShiftTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using HDF5
using LinearAlgebra: norm
using Statistics: mean

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const TEST_CASES_LOADED = isdefined(Main, :BENCH_CASES)
if !TEST_CASES_LOADED
    include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))
end

function shift_geometry(geoms::Vector{SPHGeometry{D, T}}, offset::SVector{D, Float64}) where {D, T}
    out = SPHGeometry{D, T}[]
    for g in geoms
        pts = [SVector{D, Float64}(x) + offset for x in g.Particles.Position]
        fields = Dict{Symbol, Any}()
        for name in propertynames(g.Particles)
            name in (:Position, :Density) && continue
            col = getproperty(g.Particles, name)
            if name === :GhostPoints
                fields[name] = [iszero(v) ? zero(SVector{D, Float64}) : SVector{D, Float64}(v) + offset for v in col]
            else
                fields[name] = copy(col)
            end
        end
        sa = particle_struct_array(pts, g.Particles.Density[1]; fields...)
        sa.Density .= g.Particles.Density
        push!(out, SPHGeometry{D, T}(; Particles = sa, GroupMarker = g.GroupMarker, Type = g.Type,
            Motion = g.Motion, Floating = g.Floating))
    end
    return out
end

function shifted_normals_file(path::String, ::Val{D}, offset::SVector{D, Float64}, dir::String) where {D}
    out = joinpath(dir, "shifted_normals.csv")
    lines = readlines(path)
    open(out, "w") do io
        println(io, first(lines))
        header = split(first(lines), ',')
        ix = findfirst(==("\"Points:0\""), header); ix === nothing && (ix = findfirst(==("Points:0"), header))
        iy = findfirst(==("\"Points:1\""), header); iy === nothing && (iy = findfirst(==("Points:1"), header))
        iz = findfirst(==("\"Points:2\""), header); iz === nothing && (iz = findfirst(==("Points:2"), header))
        for line in @view lines[2:end]
            isempty(strip(line)) && continue
            cols = split(line, ',')
            if D == 2
                cols[ix] = repr(parse(Float64, cols[ix]) + offset[1])
                cols[iz] = repr(parse(Float64, cols[iz]) + offset[2])
            else
                cols[ix] = repr(parse(Float64, cols[ix]) + offset[1])
                cols[iy] = repr(parse(Float64, cols[iy]) + offset[2])
                cols[iz] = repr(parse(Float64, cols[iz]) + offset[3])
            end
            println(io, join(cols, ','))
        end
    end
    return out
end

function read_vtkhdf_last_points(path::String)
    return h5open(path, "r") do f
        root = haskey(f["VTKHDF"], "Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
        pts = read(root["Points"])
        n = read(root["NumberOfPoints"])[end]
        return pts[:, (end - n + 1):end]
    end
end

@testset "GPUOriginShift configuration and defaults" begin
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
    diff = LinearDensityDiffusion()
    visc = ArtificialViscosity()

    # Enabled by default on Float32
    m_shift = SimulationMetaData{3, Float32}(SimulationName = "Shift", SaveLocation = tempdir())
    @test m_shift.GPUOriginShift == true
    @test position_float_type(m_shift) === Float32
    @test host_position_float_type(m_shift) === Float64
    cfg = SPHExampleGPU.GPUConfiguration.effective_configuration(m_shift, kernel, diff, visc; particle_count = 1000)
    @test cfg.requested.origin_shift == true
    @test cfg.effective.origin_shift == true
    @test cfg.effective.position_type === Float32
    @test cfg.effective.pair_coordinates === :origin_shifted
    @test isempty(cfg.fallbacks)

    m_off = SimulationMetaData{3, Float32}(SimulationName = "Off", SaveLocation = tempdir(),
        GPUOriginShift = false)
    @test position_float_type(m_off) === Float32
    @test host_position_float_type(m_off) === Float32
    cfg_off = SPHExampleGPU.GPUConfiguration.effective_configuration(m_off, kernel, diff, visc; particle_count = 1000)
    @test cfg_off.effective.origin_shift == false
    @test cfg_off.effective.pair_coordinates === :absolute

    m_dbl = SimulationMetaData{3, Float32}(SimulationName = "Dbl", SaveLocation = tempdir(),
        GPUDoublePosition = true)
    @test position_float_type(m_dbl) === Float64
    @test host_position_float_type(m_dbl) === Float64
    cfg_dbl = SPHExampleGPU.GPUConfiguration.effective_configuration(m_dbl, kernel, diff, visc; particle_count = 1000)
    @test cfg_dbl.effective.origin_shift == false
    @test isempty(cfg_dbl.fallbacks)

    m_f64 = SimulationMetaData{3, Float64}(SimulationName = "F64", SaveLocation = tempdir())
    cfg_f64 = SPHExampleGPU.GPUConfiguration.effective_configuration(m_f64,
        SPHKernelInstance{3, Float64}(WendlandC2(); dx = 0.02), diff, visc; particle_count = 1000)
    @test cfg_f64.effective.origin_shift == false
    @test isempty(cfg_f64.fallbacks)
end

@testset "GPUOriginShift saves VRAM vs GPUDoublePosition on 3D Float32" begin
    points = vec([SVector{3, Float64}(10_000.0 + 0.02 * i, 20_000.0 + 0.02 * j, 5_000.0 + 0.02 * k)
                  for i in 0:15, j in 0:15, k in 0:15])
    n = length(points)
    geom = [SPHGeometry{3, Float32}(points; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
    constants = SimulationConstants{Float32}(dx = 0.02f0)

    function live_bytes(; double_pos, origin_shift, fuse_pred)
        meta = SimulationMetaData{3, Float32}(SimulationName = "Mem", SaveLocation = tempdir(),
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift,
            GPUCompactBuffers = true, GPUFusePredictor = fuse_pred)
        host = AllocateDataStructures(geom, meta)
        gpu = upload_particles(host, meta)
        cl = CellListWorkspace{3, position_float_type(meta)}(n; partitioned = true)
        sup = GPUSupportArrays{3, Float32}(gpu, meta; kernel, fuse_predictor = fuse_pred)
        @test uses_pos_cells(sup) == double_pos
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kernel.H⁻¹; support = sup, constants, kernel)
        CUDA.synchronize()
        return SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes((gpu, sup))
    end

    for (fuse_pred, min_saved_per_p) in ((false, 40), (true, 56))
        b_dbl = live_bytes(; double_pos = true, origin_shift = false, fuse_pred)
        b_shf = live_bytes(; double_pos = false, origin_shift = true, fuse_pred)
        saved_per_p = (b_dbl - b_shf) / n
        @test saved_per_p >= min_saved_per_p
    end
end

@testset "GPUOriginShift recovers accuracy on far-offset 2D mDBC and 3D DBC domains" begin
    # 2D SimpleMDBC shifted by (50_000, 120_000) m
    offset2 = SVector{2, Float64}(50_000.0, 120_000.0)
    function run_wedge_shifted(; double_pos = false, origin_shift = false, single_file = true,
                               export_grid = false, async_out = true, ws = nothing)
        dir = mktempdir()
        kw = still_wedge_mdbc(Float32, dir; dx = 0.02)
        geom = shift_geometry(kw.SimGeometry, offset2)
        npath = shifted_normals_file(kw.ParticleNormalsPath, Val(2), offset2, dir)
        meta = kw.SimMetaData
        meta.SimulationTime = 0.02
        meta.OutputTimes = 0.01
        meta.GPUDoublePosition = double_pos
        meta.GPUOriginShift = origin_shift
        meta.ExportSingleVTKHDF = single_file
        meta.ExportGridCells = export_grid
        meta.GPUAsyncOutput = async_out
        meta.OutputVariables = ["Velocity", "Density", "Pressure", "ID", "Type", "GroupMarker", "GhostPoints"]
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = kw.SimConstants,
            SimKernel = kw.SimKernel, SimLogger = logger, SimParticles = host,
            SimViscosity = kw.SimViscosity, SimDensityDiffusion = kw.SimDensityDiffusion,
            SimTimeStepping = kw.SimTimeStepping, ParticleNormalsPath = npath, SimWorkspace = ws)
        return res, dir
    end

    res_dbl, dir_dbl = run_wedge_shifted(; double_pos = true, export_grid = true)
    res_shf, dir_shf = run_wedge_shifted(; origin_shift = true, export_grid = true)
    res_shf_multi, dir_shf_multi = run_wedge_shifted(; origin_shift = true, single_file = false, async_out = false)

    @test res_shf.configuration.effective.origin_shift == true
    @test res_shf.configuration.effective.position_type === Float32
    @test res_shf.performance.steps == res_dbl.performance.steps

    # Compare particle states sorted by ID
    function sort_by_id(p)
        ord = sortperm(p.ID)
        gp = hasproperty(p, :GhostPoints) ? p.GhostPoints[ord] : nothing
        return p.Position[ord], p.Velocity[ord], p.Density[ord], gp
    end
    pos_d, vel_d, rho_d, gp_d = sort_by_id(res_dbl.final_state.particles)
    pos_s, vel_s, rho_s, gp_s = sort_by_id(res_shf.final_state.particles)
    pos_m, vel_m, rho_m, gp_m = sort_by_id(res_shf_multi.final_state.particles)

    @test maximum(norm.(pos_s .- pos_d)) < 1e-5
    @test maximum(norm.(vel_s .- vel_d)) < 5e-4
    @test maximum(abs.(rho_s .- rho_d)) < 5e-2
    @test maximum(norm.(gp_s .- gp_d)) < 1e-5
    @test pos_m == pos_s && vel_m == vel_s && rho_m == rho_s

    # Verify VTKHDF Points and GridCells are in world coordinates (~50_000, ~120_000)
    vtk_pts_d = read_vtkhdf_last_points(joinpath(dir_dbl, "StillWedgeMDBC.vtkhdf"))
    vtk_pts_s = read_vtkhdf_last_points(joinpath(dir_shf, "StillWedgeMDBC.vtkhdf"))
    @test mean(vtk_pts_s[1, :]) ≈ mean(vtk_pts_d[1, :]) atol = 1e-4
    @test mean(vtk_pts_s[2, :]) ≈ mean(vtk_pts_d[2, :]) atol = 1e-4
    @test mean(vtk_pts_s[1, :]) > 49_990.0 && mean(vtk_pts_s[2, :]) > 119_990.0

    h5open(joinpath(dir_shf, "StillWedgeMDBC_GridCells.vtkhdf"), "r") do f
        gpts = read(f["VTKHDF/Points"])
        @test minimum(gpts[1, :]) > 49_990.0
        @test minimum(gpts[2, :]) > 119_990.0
    end

    # Verify GPUWorkspace reuse with GPUOriginShift = true
    ws = GPUWorkspace()
    r1, _ = run_wedge_shifted(; origin_shift = true, ws)
    r2, _ = run_wedge_shifted(; origin_shift = true, ws)
    @test ws.runs == 2 && ws.reuses == 1
    p1, v1, d1, _ = sort_by_id(r1.final_state.particles)
    p2, v2, d2, _ = sort_by_id(r2.final_state.particles)
    @test p1 == p2 && v1 == v2 && d1 == d2

    # 3D DamBreak shifted by (100_000, -80_000, 25_000) m
    offset3 = SVector{3, Float64}(100_000.0, -80_000.0, 25_000.0)
    function run_db3_shifted(; double_pos = false, origin_shift = false)
        dir = mktempdir()
        kw = dambreak_3d(Float32, dir; dx = 0.02)
        geom = shift_geometry(kw.SimGeometry, offset3)
        meta = kw.SimMetaData
        meta.SimulationTime = 0.01
        meta.OutputTimes = 0.005
        meta.GPUDoublePosition = double_pos
        meta.GPUOriginShift = origin_shift
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = kw.SimConstants,
            SimKernel = kw.SimKernel, SimLogger = logger, SimParticles = host,
            SimViscosity = kw.SimViscosity, SimDensityDiffusion = kw.SimDensityDiffusion,
            SimTimeStepping = kw.SimTimeStepping, ParticleNormalsPath = nothing)
        return res, dir
    end
    db_d, _ = run_db3_shifted(; double_pos = true)
    db_s, dir_db_s = run_db3_shifted(; origin_shift = true)
    @test db_s.configuration.effective.origin_shift == true
    @test db_s.configuration.effective.pack_vel_rho == true
    p3d, v3d, r3d, _ = sort_by_id(db_d.final_state.particles)
    p3s, v3s, r3s, _ = sort_by_id(db_s.final_state.particles)
    @test maximum(norm.(p3s .- p3d)) < 1e-4
    @test maximum(norm.(v3s .- v3d)) < 5e-3
    @test maximum(abs.(r3s .- r3d)) < 0.5
    pts3 = read_vtkhdf_last_points(joinpath(dir_db_s, "DamBreak3D.vtkhdf"))
    @test abs(mean(pts3[1, :]) - 100_000.0) < 5.0
    @test abs(mean(pts3[2, :]) + 80_000.0) < 5.0
    @test abs(mean(pts3[3, :]) - 25_000.0) < 5.0
end

@testset "GPUOriginShift with damping, external force, floating body, and validation" begin
    offset = SVector{2, Float64}(25_000.0, -40_000.0)
    dx = 0.02f0
    consts = SimulationConstants{Float32}(dx = dx, c₀ = 20.0f0, CFL = 0.2f0)
    kernel = SPHKernelInstance{2, Float32}(WendlandC2(); dx = dx)

    function run_aux(; double_pos = false, origin_shift = false)
        dir = mktempdir()
        fluid_pts = [SVector{2, Float64}(offset[1] + 0.02 * i, offset[2] + 0.02 * j) for i in 1:6 for j in 1:6]
        body_pts  = [SVector{2, Float64}(offset[1] + 0.02 * i, offset[2] + 0.02 * j) for i in 2:3 for j in 8:9]
        wall_pts  = [SVector{2, Float64}(offset[1] + 0.02 * i, offset[2] + 0.0) for i in 0:7]
        geom = [
            SPHGeometry{2, Float32}(wall_pts; Density = 1000.0f0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(fluid_pts; Density = 1000.0f0, GroupMarker = 2, Type = Fluid),
            SPHGeometry{2, Float32}(body_pts; Density = 1000.0f0, GroupMarker = 3, Type = Floating,
                Floating = FloatingDetails{Float32}(RelativeWeight = 0.8f0,
                    Springs = (LinearSpring{2, Float32}(Anchor = Tuple(offset .+ SVector(0.05, 0.3)),
                        Attachment = Tuple(offset .+ SVector(0.05, 0.17)), Stiffness = 10.0f0, Damping = 0.1f0),))),
        ]
        damp = DampingZone(Tuple(offset .+ SVector(0.08, 0.0)), Tuple(offset .+ SVector(0.14, 0.0)); rate = 5.0)
        eforce = ExternalForce{2, Float32}(2; times = [0.0f0, 1.0f0],
            angular_acceleration = [0.5f0, 0.5f0], center = Tuple(offset .+ SVector(0.06, 0.06)))
        meta = SimulationMetaData{2, Float32}(SimulationName = "AuxShift", SaveLocation = dir,
            SimulationTime = 0.004, OutputTimes = 0.002,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift)
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
            SimKernel = kernel, SimLogger = logger, SimParticles = host,
            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(), SimDamping = damp, SimExternalForces = eforce)
        return res, dir
    end

    r_dbl, _ = run_aux(; double_pos = true)
    r_shf, dir_shf = run_aux(; origin_shift = true)
    @test norm(r_shf.final_state.floating.center[1] - r_dbl.final_state.floating.center[1]) < 1e-5
    @test r_shf.final_state.floating.center[1][1] > 24_999.0
    @test r_shf.final_state.floating.center[1][2] < -39_999.0
    # Verify _Floating.csv logged world-space centers
    csv_lines = readlines(joinpath(dir_shf, "AuxShift_Floating.csv"))
    last_cols = split(csv_lines[end], ',')
    @test parse(Float64, last_cols[4]) > 24_999.0
    @test parse(Float64, last_cols[5]) < -39_999.0

    # GPULegacyTimestep = true automatically disables origin shifting (no error).
    dir = mktempdir()
    pts = [SVector{2, Float64}(0.02 * i, 0.0) for i in 1:4]
    geom = [SPHGeometry{2, Float32}(pts; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
    meta = SimulationMetaData{2, Float32}(SimulationName = "LegacyAutoOff", SaveLocation = dir,
        SimulationTime = 0.001, OutputTimes = 0.001, VisualizeInParaview = false, OpenLogFile = false,
        GPUOriginShift = true, GPULegacyTimestep = true)
    host = AllocateDataStructures(geom, meta)
    res_leg = RunSimulation(; SimGeometry = geom, SimMetaData = meta,
        SimConstants = consts, SimKernel = kernel, SimLogger = SimulationLogger(dir),
        SimParticles = host, SimViscosity = ArtificialViscosity(),
        SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping())
    @test res_leg.configuration.effective.origin_shift == false
    @test res_leg.configuration.effective.pair_coordinates === :absolute
end

end # module
