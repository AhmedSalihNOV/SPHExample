module PeriodicAndOpenFastPathTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra

const CL = SPHExampleGPU.SPHCellList
const GRID = SPHExampleGPU.GPUCellGrid
const OB = SPHExampleGPU.OpenBoundaries

function sorted_state(p)
    ord = sortperm(p.ID)
    return (; pos = SVector{length(eltype(p.Position)), Float64}.(p.Position[ord]),
              vel = copy(p.Velocity[ord]),
              rho = copy(p.Density[ord]),
              typ = copy(p.Type[ord]),
              grp = copy(p.GroupMarker[ord]))
end

@testset "effective_configuration enables fast paths on periodic runs" begin
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
    periodic = PeriodicBoundary{3}(1; min = 0.0, max = 0.6, shift = (0.0, 0.0, 0.04))

    m_img = SimulationMetaData{3, Float32}(SimulationName = "PerImg", SaveLocation = tempdir(),
        Periodicity = periodic, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPULanesPerParticle = 1)
    c_img = effective_configuration(m_img, kernel, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 512)
    @test c_img.effective.periodic_images
    @test c_img.effective.partitioned_cell_list
    @test c_img.effective.pack_vel_rho
    @test c_img.effective.origin_shift
    @test c_img.effective.spherical_row_clip
    @test c_img.effective.net_displacement_rebuild
    @test c_img.effective.pair_coordinates === :periodic_images_origin_shifted

    m_img_dbl = SimulationMetaData{3, Float32}(SimulationName = "PerImgDbl", SaveLocation = tempdir(),
        Periodicity = periodic, GPUDoublePosition = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPULanesPerParticle = 1)
    c_img_dbl = effective_configuration(m_img_dbl, kernel, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 512)
    @test c_img_dbl.effective.periodic_images
    @test c_img_dbl.effective.partitioned_cell_list
    @test c_img_dbl.effective.pack_vel_rho
    @test !c_img_dbl.effective.origin_shift
    @test c_img_dbl.effective.spherical_row_clip
    @test c_img_dbl.effective.net_displacement_rebuild
    @test c_img_dbl.effective.pair_coordinates === :periodic_images_cell_relative

    m_qry = SimulationMetaData{3, Float32}(SimulationName = "PerQry", SaveLocation = tempdir(),
        Periodicity = periodic, GPUPeriodicImages = false, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPULanesPerParticle = 1)
    c_qry = effective_configuration(m_qry, kernel, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 512)
    @test !c_qry.effective.periodic_images
    @test c_qry.effective.partitioned_cell_list
    @test c_qry.effective.pack_vel_rho
    @test c_qry.effective.origin_shift
    @test !c_qry.effective.spherical_row_clip
    @test c_qry.effective.net_displacement_rebuild
    @test c_qry.effective.pair_coordinates === :periodic_origin_shifted

    m_mdbc = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, UpdatedMDBC}(
        SimulationName = "PerMDBC", SaveLocation = tempdir(),
        Periodicity = periodic, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPULanesPerParticle = 1)
    c_mdbc = effective_configuration(m_mdbc, kernel, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 512)
    @test !c_mdbc.effective.periodic_images
    @test c_mdbc.effective.partitioned_cell_list
    @test c_mdbc.effective.pack_vel_rho
    @test c_mdbc.effective.origin_shift
    @test !c_mdbc.effective.spherical_row_clip
    @test c_mdbc.effective.net_displacement_rebuild
end

if CUDA.functional()
    CUDA.allowscalar(false)

    @testset "partitioned PeriodicImageWorkspace rejects unpartitioned CellListWorkspace" begin
        periodic = PeriodicBoundary{3}(1; min = 0.0, max = 0.6)
        pts = [SVector{3, Float64}(0.1, 0.1, 0.1), SVector{3, Float64}(0.5, 0.1, 0.1)]
        geom = [SPHGeometry{3, Float32}(pts; Density = 1000, GroupMarker = 1, Type = Fluid)]
        meta = SimulationMetaData{3, Float32}(SimulationName = "Mismatch", SaveLocation = tempdir(),
            Periodicity = periodic, GPUDoublePosition = true)
        kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
        constants = SimulationConstants{Float32}(3; dx = 0.02, c₀ = 20, g = 0)
        gpu = upload_particles(AllocateDataStructures(geom, meta), meta)
        sup = GPUSupportArrays{3, Float32}(gpu, meta; kernel, partitioned_images = true)
        cl = CellListWorkspace{3, Float64}(2; periodicity = periodic, partitioned = false)
        CL.rebuild_cell_list!(gpu, cl, kernel.H⁻¹; support = sup, constants, kernel)
        CL.configure_periodic_images!(sup.PeriodicImages, periodic, cl.grid, kernel)
        ctx = (; gpu, sup, cl, SimKernel = kernel, SimConstants = constants,
            SimDensityDiffusion = LinearDensityDiffusion(), SimViscosity = ArtificialViscosity(),
            FlagKernel = Val(false), FlagShift = Val(false), threads = 128, lanes = Val(1), bforces = Val(false))
        @test_throws ArgumentError CL.launch_solver_interactions!(ctx, gpu.Position, gpu.Density, gpu.Velocity,
            sup.PosCells, SPHExampleGPU.GPUStepState.HostStep(0.001, 0.0))
    end

    @testset "3D periodic DBC (images & queries) with partitioned + VelRho4 + OriginShift + SphClip + NetDisp" begin
        dx = 0.04f0
        L = 0.48
        offset = SVector{3, Float64}(15_000.0, -25_000.0, 8_000.0)

        function build_periodic_3d(shift_vec; with_floating::Bool = false)
            wall_pts = [SVector{3, Float64}(x, y, z) + shift_vec
                        for x in 0.0:dx:(L - dx + 1e-6), y in 0.0:dx:0.20, z in (-dx, 0.0)
                        if !(z == 0.0 && 0.04 <= y <= 0.16)]
            # Bottom floor at z = -dx and z = 0 outside fluid channel; side walls at y = 0, 0.20.
            wall_pts = SVector{3, Float64}[]
            for ix in 0:11, iy in 0:5
                x = ix * Float64(dx)
                y = iy * Float64(dx)
                push!(wall_pts, SVector(x, y, 0.0) + shift_vec)
                if iy == 0 || iy == 5
                    for iz in 1:4
                        push!(wall_pts, SVector(x, y, iz * Float64(dx)) + shift_vec)
                    end
                end
            end
            fluid_pts = SVector{3, Float64}[]
            float_pts = SVector{3, Float64}[]
            for ix in 0:11, iy in 1:4, iz in 1:3
                p = SVector(ix * Float64(dx), iy * Float64(dx), iz * Float64(dx)) + shift_vec
                if with_floating && ix in (10, 11) && iy in (2, 3) && iz in (2, 3)
                    push!(float_pts, p)
                else
                    push!(fluid_pts, p)
                end
            end
            v0 = [SVector{3, Float32}(0.6f0, 0.0f0, 0.0f0) for _ in fluid_pts]
            rho0 = Float32[1000.0f0 + 2.0f0 * Float32(3 * dx - (p[3] - shift_vec[3])) for p in fluid_pts]
            geoms = [
                SPHGeometry{3, Float32}(wall_pts; Density = 1000.0f0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, Float32}(Particles = particle_struct_array(fluid_pts, 1000.0f0;
                    Density = rho0, Velocity = v0), GroupMarker = 2, Type = Fluid),
            ]
            if with_floating
                push!(geoms, SPHGeometry{3, Float32}(Particles = particle_struct_array(float_pts, 1000.0f0;
                    Velocity = fill(SVector{3, Float32}(0.6f0, 0.0f0, 0.0f0), length(float_pts))),
                    GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails{Float32}(RelativeWeight = 0.8f0)))
            end
            periodic = PeriodicBoundary{3}(1; min = shift_vec[1], max = shift_vec[1] + L)
            return geoms, periodic
        end

        function run_per(geoms, periodic; images::Bool, fast::Bool, double_pos::Bool, R::Int = 2, Rx::Int = 4, sim_time = 0.03)
            mktempdir() do dir
                meta = SimulationMetaData{3, Float32}(SimulationName = "Per3D", SaveLocation = dir,
                    SimulationTime = sim_time, OutputTimes = sim_time,
                    VisualizeInParaview = false, OpenLogFile = false,
                    Periodicity = periodic, GPUPeriodicImages = images,
                    GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
                    GPUBoundaryForces = false, GPUUseGraph = true, GPUAsyncOutput = false,
                    GPUDoublePosition = double_pos,
                    GPUOriginShift = fast && !double_pos,
                    GPUPartitionedCellList = fast,
                    GPUPackVelRho = fast,
                    GPUSphericalRowClip = fast,
                    GPUNetDisplacementRebuild = fast)
                constants = SimulationConstants{Float32}(3; dx = dx, c₀ = 20.0f0, g = 9.81f0)
                kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = dx)
                host = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geoms, SimMetaData = meta, SimConstants = constants,
                            SimKernel = kernel, SimLogger = logger, SimParticles = host,
                            SimViscosity = ArtificialViscosity(),
                            SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping())
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                return res, sorted_state(host)
            end
        end

        for images in (true, false)
            geoms0, per0 = build_periodic_3d(zero(SVector{3, Float64}))
            r_base, s_base = run_per(geoms0, per0; images, fast = false, double_pos = true)
            r_fast, s_fast = run_per(geoms0, per0; images, fast = true, double_pos = false)

            @test r_fast.configuration.effective.partitioned_cell_list == true
            @test r_fast.configuration.effective.pack_vel_rho == true
            @test r_fast.configuration.effective.origin_shift == true
            @test r_fast.configuration.effective.spherical_row_clip == images
            @test r_fast.configuration.effective.net_displacement_rebuild == true
            @test r_fast.configuration.execution.graph_capture_failures == 0
            @test r_fast.configuration.execution.path === :cuda_graph
            @test r_fast.performance.steps == r_base.performance.steps
            @test maximum(norm.(s_fast.pos .- s_base.pos)) < 2e-5
            @test maximum(norm.(s_fast.vel .- s_base.vel)) < 2e-3
            @test maximum(abs.(s_fast.rho .- s_base.rho)) < 5e-2

            # Far-offset periodic domain with GPUOriginShift matches GPUDoublePosition in world coordinates.
            geoms_off, per_off = build_periodic_3d(offset)
            r_off_dbl, s_off_dbl = run_per(geoms_off, per_off; images, fast = false, double_pos = true)
            r_off_shf, s_off_shf = run_per(geoms_off, per_off; images, fast = true, double_pos = false)
            @test r_off_shf.configuration.effective.origin_shift == true
            @test r_off_shf.performance.steps == r_off_dbl.performance.steps
            @test maximum(norm.(s_off_shf.pos .- s_off_dbl.pos)) < 2e-5
            @test maximum(norm.(s_off_shf.vel .- s_off_dbl.vel)) < 2e-3
            @test maximum(abs.(s_off_shf.rho .- s_off_dbl.rho)) < 5e-2
        end

        # Periodic 3D floating body crossing the seam with full fast-path stack.
        geoms_fl, per_fl = build_periodic_3d(offset; with_floating = true)
        r_fl_base, s_fl_base = run_per(geoms_fl, per_fl; images = true, fast = false, double_pos = true, sim_time = 0.04)
        r_fl_fast, s_fl_fast = run_per(geoms_fl, per_fl; images = true, fast = true, double_pos = false, sim_time = 0.04)
        @test r_fl_fast.configuration.effective.partitioned_cell_list
        @test r_fl_fast.configuration.effective.pack_vel_rho
        @test r_fl_fast.configuration.effective.origin_shift
        @test r_fl_fast.configuration.effective.spherical_row_clip
        @test r_fl_fast.configuration.execution.graph_capture_failures == 0
        @test maximum(norm.(s_fl_fast.pos .- s_fl_base.pos)) < 5e-5
        @test maximum(norm.(s_fl_fast.vel .- s_fl_base.vel)) < 5e-3
    end

    @testset "3D periodic SimpleMDBC and UpdatedMDBC with partitioned + VelRho4 + OriginShift" begin
        dx = 0.04f0
        L = 0.48
        offset = SVector{3, Float64}(5_000.0, 2_000.0, -3_000.0)
        wall_pts, ghost_pts, normals = SVector{3, Float64}[], SVector{3, Float64}[], SVector{3, Float32}[]
        for ix in 0:11, iy in 0:4
            w = SVector(ix * Float64(dx), iy * Float64(dx), 0.0) + offset
            nrm = SVector{3, Float32}(0, 0, dx)
            push!(wall_pts, w)
            push!(ghost_pts, w + SVector{3, Float64}(nrm))
            push!(normals, nrm)
        end
        fluid_pts = [SVector(ix * Float64(dx), iy * Float64(dx), iz * Float64(dx)) + offset
                     for ix in 0:11 for iy in 0:4 for iz in 1:3]
        geoms = [
            SPHGeometry{3, Float32}(Particles = particle_struct_array(wall_pts, 1000.0f0;
                GhostPoints = ghost_pts, GhostNormals = normals), GroupMarker = 1, Type = Fixed),
            SPHGeometry{3, Float32}(Particles = particle_struct_array(fluid_pts, 1000.0f0;
                Velocity = fill(SVector{3, Float32}(0.5f0, 0.0f0, 0.0f0), length(fluid_pts))),
                GroupMarker = 2, Type = Fluid),
        ]
        periodic = PeriodicBoundary{3}(1; min = offset[1], max = offset[1] + L)
        constants = SimulationConstants{Float32}(3; dx = dx, c₀ = 20.0f0, g = 9.81f0)
        kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = dx)

        for BMode in (SimpleMDBC, UpdatedMDBC)
            runs = map((false, true)) do fast
                mktempdir() do dir
                    meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, BMode}(
                        SimulationName = "PerMDBC3D", SaveLocation = dir,
                        SimulationTime = 0.02, OutputTimes = 0.02,
                        VisualizeInParaview = false, OpenLogFile = false,
                        Periodicity = periodic, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                        GPUBoundaryForces = false, GPUUseGraph = true, GPUAsyncOutput = false,
                        GPUDoublePosition = !fast,
                        GPUOriginShift = fast,
                        GPUPartitionedCellList = fast,
                        GPUPackVelRho = fast,
                        GPUNetDisplacementRebuild = fast)
                    host = AllocateDataStructures(geoms, meta)
                    logger = SimulationLogger(dir)
                    res = try
                        redirect_stdout(devnull) do
                            RunSimulation(; SimGeometry = geoms, SimMetaData = meta, SimConstants = constants,
                                SimKernel = kernel, SimLogger = logger, SimParticles = host,
                                SimViscosity = ArtificialViscosity(),
                                SimDensityDiffusion = LinearDensityDiffusion(),
                                SimTimeStepping = SymplecticTimeStepping())
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    return res, sorted_state(host)
                end
            end
            (r_base, s_base), (r_fast, s_fast) = runs
            @test r_fast.configuration.effective.partitioned_cell_list
            @test r_fast.configuration.effective.pack_vel_rho
            @test r_fast.configuration.effective.origin_shift
            @test r_fast.configuration.effective.net_displacement_rebuild
            @test r_fast.configuration.execution.graph_capture_failures == 0
            @test r_fast.performance.steps == r_base.performance.steps
            @test maximum(norm.(s_fast.pos .- s_base.pos)) < 2e-5
            @test maximum(norm.(s_fast.vel .- s_base.vel)) < 2e-3
            @test maximum(abs.(s_fast.rho .- s_base.rho)) < 5e-2
        end
    end

    @testset "3D OpenChannel with partitioned + VelRho4 + OriginShift + SphClip + NetDisp" begin
        dx = 0.02f0
        offset = SVector{3, Float64}(25_000.0, -15_000.0, 8_000.0)

        function build_open_3d(shift_vec; duration = 0.055)
            positions(xs) = [SVector{3, Float64}(x, y, z) + shift_vec
                             for x in xs for y in (0.02, 0.04, 0.06) for z in (0.02, 0.04, 0.06)]
            # Include floor and side-wall particles right on x == inlet and x == outlet
            # (computed from Float32 multiples of dx so the Float64 domain midpoint tests
            # Float32 rounding at the open planes).
            wall_pts = SVector{3, Float64}[]
            for ix in -4:24, iy in 0:4
                x = ix * Float64(dx)
                y = iy * Float64(dx)
                push!(wall_pts, SVector(x, y, 0.0) + shift_vec)
                if iy == 0 || iy == 4
                    for iz in 1:4
                        push!(wall_pts, SVector(x, y, iz * Float64(dx)) + shift_vec)
                    end
                end
            end
            geometry = [
                SPHGeometry{3, Float32}(positions([ix * Float64(dx) for ix in 1:19]); Density = 1000, Type = Fluid, GroupMarker = 1),
                SPHGeometry{3, Float32}(positions((0.0,)); Density = 1000, Type = Fluid, GroupMarker = 2),
                SPHGeometry{3, Float32}(positions((20 * Float64(dx),)); Density = 1000, Type = Fluid, GroupMarker = 3),
                SPHGeometry{3, Float32}(wall_pts; Density = 1000, Type = Fixed, GroupMarker = 5),
            ]
            flow = OpenChannel{Float32}(Inlet = shift_vec[1], Outlet = shift_vec[1] + 20 * Float64(dx),
                WaterLevel = shift_vec[3] + 0.06, Velocity = 1.0f0, Spacing = dx,
                Duration = duration, OutletLayers = 5, HydrostaticCorrection = true)
            return open_channel_geometry(geometry, flow), flow
        end

        function run_open(geometry, flow; fast::Bool, double_pos::Bool, R::Int = 2, Rx::Int = 4)
            mktempdir() do dir
                meta = SimulationMetaData{3, Float32}(SimulationName = "Open3DFast", SaveLocation = dir,
                    SimulationTime = 0.055, OutputTimes = 0.055,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
                    GPUBoundaryForces = false, GPUUseGraph = true, GPUAsyncOutput = false,
                    GPUClipTimeStepToOutput = true,
                    GPUDoublePosition = double_pos,
                    GPUOriginShift = fast && !double_pos,
                    GPUPartitionedCellList = fast,
                    GPUPackVelRho = fast,
                    GPUSphericalRowClip = fast,
                    GPUNetDisplacementRebuild = fast)
                constants = SimulationConstants{Float32}(3; dx = dx, g = 9.81f0, c₀ = 20.0f0)
                kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = dx)
                host = AllocateDataStructures(geometry, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geometry, SimMetaData = meta, SimConstants = constants,
                            SimKernel = kernel, SimLogger = logger, SimParticles = host,
                            SimOpenBoundaries = flow, SimViscosity = ArtificialViscosity(),
                            SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping())
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                return res, sorted_state(host)
            end
        end

        for shift_vec in (zero(SVector{3, Float64}), offset)
            geom, flow = build_open_3d(shift_vec)
            r_base, s_base = run_open(geom, flow; fast = false, double_pos = true)
            r_fast, s_fast = run_open(geom, flow; fast = true, double_pos = false)

            @test r_fast.configuration.effective.partitioned_cell_list == true
            @test r_fast.configuration.effective.pack_vel_rho == true
            @test r_fast.configuration.effective.origin_shift == true
            @test r_fast.configuration.effective.spherical_row_clip == true
            @test r_fast.configuration.effective.net_displacement_rebuild == true
            @test r_fast.configuration.execution.graph_capture_failures == 0
            @test r_fast.configuration.execution.path === :cuda_graph
            @test r_fast.final_state.open_boundary.emitted_particles == r_base.final_state.open_boundary.emitted_particles
            @test r_fast.final_state.open_boundary.emitted_particles == 18
            @test r_fast.final_state.open_boundary.retired_particles > 0
            @test r_fast.final_state.open_boundary.active_fluid ==
                r_fast.final_state.open_boundary.initial_active_fluid +
                r_fast.final_state.open_boundary.emitted_particles -
                r_fast.final_state.open_boundary.retired_particles
            active = findall(==(Fluid), s_fast.typ)
            @test active == findall(==(Fluid), s_base.typ)
            @test maximum(norm.(s_fast.pos[active] .- s_base.pos[active])) < 5e-5
            @test maximum(norm.(s_fast.vel[active] .- s_base.vel[active])) < 5e-3
            @test maximum(abs.(s_fast.rho[active] .- s_base.rho[active])) < 0.2
        end
    end

    @testset "2D ImpingingJet (SimpleMDBC & UpdatedMDBC) with partitioned + OriginShift + SphClip + NetDisp" begin
        dx = 0.02f0
        offset = SVector{2, Float64}(10_000.0, 0.0)
        wall_pts = [SVector{2, Float64}(x, 0.0) + offset for x in -0.20:0.02:0.20]
        ghost_pts = [p + SVector{2, Float64}(0.0, dx) for p in wall_pts]
        normals = fill(SVector{2, Float32}(0.0f0, dx), length(wall_pts))
        inlet_pts = [SVector{2, Float64}(x, 0.14 + layer * dx) + offset for layer in 0:3 for x in -0.02:0.02:0.02]
        fluid_pts = [SVector{2, Float64}(x, y) + offset for y in 0.02:0.02:0.12 for x in -0.02:0.02:0.02]
        events = ceil(Int, 0.06 * 1.0 / dx) + 1
        reserve_pts = [SVector{2, Float64}(x, 0.14 + 3 * dx) + offset for _ in 1:events for x in -0.02:0.02:0.02]
        geoms = [
            SPHGeometry{2, Float32}(Particles = particle_struct_array(wall_pts, 1000.0f0;
                GhostPoints = ghost_pts, GhostNormals = normals), GroupMarker = 10, Type = Fixed),
            SPHGeometry{2, Float32}(Particles = particle_struct_array(fluid_pts, 1000.0f0;
                Velocity = fill(SVector{2, Float32}(0.0f0, -1.0f0), length(fluid_pts))), GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(Particles = particle_struct_array(inlet_pts, 1000.0f0;
                Velocity = fill(SVector{2, Float32}(0.0f0, -1.0f0), length(inlet_pts))), GroupMarker = 2, Type = Fluid),
            SPHGeometry{2, Float32}(reserve_pts; Density = 1000.0f0, GroupMarker = 5, Type = Frozen),
        ]
        flow = ImpingingJet{Float32}(Spacing = dx, Duration = 0.06, Velocity = 1.0f0,
            Inlet = (offset[1] - 0.02, offset[1] + 0.02, offset[2] + 0.14),
            Outlets = (offset[1] - 0.12, offset[1] + 0.12),
            OutletHeight = offset[2] + 0.10, Layers = 4,
            VerticalLimits = (offset[2] - 0.10, offset[2] + 0.40))
        constants = SimulationConstants{Float32}(2; dx = dx, g = 0.0f0, c₀ = 20.0f0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = dx)

        for BMode in (SimpleMDBC, UpdatedMDBC)
            runs = map((false, true)) do fast
                mktempdir() do dir
                    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, BMode}(
                        SimulationName = "JetFast", SaveLocation = dir,
                        SimulationTime = 0.05, OutputTimes = 0.05,
                        VisualizeInParaview = false, OpenLogFile = false,
                        GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                        GPUBoundaryForces = false, GPUUseGraph = true, GPUAsyncOutput = false,
                        GPUClipTimeStepToOutput = true,
                        GPUDoublePosition = !fast,
                        GPUOriginShift = fast,
                        GPUPartitionedCellList = fast,
                        GPUSphericalRowClip = fast,
                        GPUNetDisplacementRebuild = fast)
                    host = AllocateDataStructures(geoms, meta)
                    logger = SimulationLogger(dir)
                    res = try
                        redirect_stdout(devnull) do
                            RunSimulation(; SimGeometry = geoms, SimMetaData = meta, SimConstants = constants,
                                SimKernel = kernel, SimLogger = logger, SimParticles = host,
                                SimOpenBoundaries = flow, SimViscosity = ArtificialViscosity(),
                                SimDensityDiffusion = LinearDensityDiffusion(),
                                SimTimeStepping = SymplecticTimeStepping())
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    return res, sorted_state(host)
                end
            end
            (r_base, s_base), (r_fast, s_fast) = runs
            @test r_fast.configuration.effective.partitioned_cell_list == true
            @test r_fast.configuration.effective.origin_shift == true
            @test r_fast.configuration.effective.spherical_row_clip == true
            @test r_fast.configuration.effective.net_displacement_rebuild == true
            @test r_fast.configuration.execution.graph_capture_failures == 0
            @test r_fast.final_state.open_boundary.emitted_particles == r_base.final_state.open_boundary.emitted_particles
            @test r_fast.final_state.open_boundary.emitted_particles > 0
            active = findall(==(Fluid), s_fast.typ)
            @test active == findall(==(Fluid), s_base.typ)
            @test maximum(norm.(s_fast.pos[active] .- s_base.pos[active])) < 5e-5
            @test maximum(norm.(s_fast.vel[active] .- s_base.vel[active])) < 5e-3
            @test maximum(abs.(s_fast.rho[active] .- s_base.rho[active])) < 0.2
        end
    end
end

end # module
