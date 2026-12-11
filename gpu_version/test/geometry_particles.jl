using Test
using SPHExampleGPU
using StaticArrays
using StructArrays
using Meshes

@testset "particle_struct_array builds particle fields" begin
    positions = [SVector(1.0, 2.0), SVector(3.0, 4.0)]
    particles = particle_struct_array(positions, 1000.0; GroupMarker = [1, 2])
    @test particles isa StructArray
    @test particles.Position == positions
    @test particles.Density == fill(1000.0, length(positions))
    @test particles.GroupMarker == [1, 2]
    @test !any(
        method -> method.module === SPHExampleGPU,
        methods(StructArray, Tuple{typeof(positions), Float64}),
    )
end

@testset "SPHGeometry holds input particles" begin
    mktempdir() do dir
        for d in (2, 3)
            positions = [SVector{d, Float64}(ntuple(k -> k + 0.123456789, d)),
                         SVector{d, Float64}(ntuple(k -> k + 0.234567891, d))]
            density = [1000.0, 1001.0]
            path = joinpath(dir, "particles$(d).csv")
            write_particle_csv(path, positions; density, first_id = 10)
            loaded = SPHGeometry{d, Float32}(CSVFile = path,
                GroupMarker = 1, Type = Fluid)
            direct = SPHGeometry{d, Float32}(Particles = StructArray((
                Position = positions, Density = density, ID = [11, 12])),
                GroupMarker = 1, Type = Fluid)
            @test loaded.Particles isa StructArray
            rm(path) # Allocation uses stored data, not the source file.
            meta = SimulationMetaData{d, Float32}(SimulationName = "geometry",
                SaveLocation = dir, GPUDoublePosition = true)
            a = AllocateDataStructures([loaded], meta)
            b = AllocateDataStructures([direct], meta)
            @test a == b
            @test a.Position == positions
            @test eltype(a.Position) == SVector{d, Float64}
            a.Position[1] = zero(eltype(a.Position))
            @test loaded.Particles.Position == positions
            @test AllocateDataStructures([loaded], meta) == b
            @test eltype(AllocateDataStructures([direct]).Position) ==
                SVector{d, Float32}
        end

        for d in (2, 3)
            positions = [SVector{d, Float32}(ntuple(k -> Float32(k) * 0.1f0, d)),
                         SVector{d, Float32}(ntuple(k -> Float32(k + 1) * 0.1f0, d)),
                         SVector{d, Float32}(ntuple(k -> Float32(k) * 0.1f0, d))]
            density = Float32[1000.1, 1000.2, 1000.3]
            path = joinpath(dir, "float32_particles$(d).csv")
            write_particle_csv(path, positions; density)
            loaded = SPHGeometry{d, Float32}(CSVFile = path,
                GroupMarker = 1, Type = Fluid)
            direct = SPHGeometry{d, Float32}(Particles = StructArray((
                Position = positions, Density = density, ID = [1, 2, 3])),
                GroupMarker = 1, Type = Fluid)
            meta = SimulationMetaData{d, Float32}(SimulationName = "geometry",
                SaveLocation = dir, GPUDoublePosition = true)
            loaded_particles = AllocateDataStructures([loaded], meta)
            direct_particles = AllocateDataStructures([direct], meta)
            @test loaded_particles == direct_particles
            @test loaded_particles.Position[1] == loaded_particles.Position[3]
        end

        regions = [ParticleRegion("wall", PolyArea([(0., 0.), (1., 0.),
                    (1., 1.), (0., 1.)]), Fixed)]
        region = only(sample_particles(regions, 0.5))
        overlapping = sample_particles([
            ParticleRegion("first", regions[1].geometry, Fixed),
            ParticleRegion("second", regions[1].geometry, Fluid),
        ], 0.5)
        @test !isempty(overlapping[1].positions)
        @test isempty(overlapping[2].positions)

        geometry = SPHGeometry{2, Float32}(region.positions;
            Density = 1000, GroupMarker = 1, Type = region.type)
        fluid = SPHGeometry{2, Float32}([SVector(2., 2.)];
            Density = [1001], GroupMarker = 2, Type = Fluid)
        particles = AllocateDataStructures([geometry, fluid])
        @test particles.ID == collect(1:length(particles))
        @test count(==(Fixed), particles.Type) == length(region.positions)
        @test particles.GroupMarker[end] == 2

        source = StructArray((Position = [SVector(1., 2.)], Density = [1000.],
            ID = [20], Velocity = [SVector(3., 4.)],
            GhostPoints = [SVector(1., 3.)], GhostNormals = [SVector(0., 1.)]))
        prescribed = SPHGeometry{2, Float32}(Particles = source,
            GroupMarker = 3, Type = Moving,
            Motion = MotionDetails{2, Float32}(; Velocity = 1, StartTime = 0,
                Duration = 1, Direction = SVector(1, 0)))
        mixed = AllocateDataStructures([geometry, prescribed])
        @test length(unique(mixed.ID)) == length(mixed)
        @test mixed.ID[end] > 20 # Automatically assigned IDs follow explicit IDs.
        k = findfirst(==(20), mixed.ID)
        @test mixed.Velocity[k] == SVector(3f0, 4f0)
        @test mixed.GhostPoints[k] == SVector(1f0, 3f0)
        @test mixed.GhostNormals[k] == SVector(0f0, 1f0)
        @test prescribed.Motion !== nothing
        @test_throws ArgumentError AllocateDataStructures([prescribed, prescribed])
        @test_throws ArgumentError SPHGeometry{2, Float32}(
            Particles = source, CSVFile = "unused", GroupMarker = 1, Type = Fluid)
        @test_throws DimensionMismatch SPHGeometry{3, Float32}(
            Particles = source, GroupMarker = 1, Type = Fluid)
        @test_throws DimensionMismatch SPHGeometry{2, Float32}(
            region.positions; Density = [1000], GroupMarker = 1, Type = Fixed)
        @test_throws ArgumentError SPHGeometry{2, Float32}(
            Particles = StructArray((Position = [SVector(0., 0.)],)),
            GroupMarker = 1, Type = Fluid)
    end
end

let path = joinpath(@__DIR__, "..", "example", "StillWedgeMDBC.jl")
    source = read(path, String)
    source = replace(source, r"\r?\n# Including this file starts the simulation\.[\s\S]*\z" => "\n")
    include_string(@__MODULE__, source, path)
end
@testset "StillWedge generates geometry without CSV" begin
    constants = SimulationConstants{Float64}(dx = 0.02)
    geometry = still_wedge_2d_geometry(constants)
    @test length.(getproperty.(geometry, :Particles)) == [580, 2447]
    @test all(geom -> isempty(geom.CSVFile), geometry)
    particles = AllocateDataStructures(geometry)
    @test length(particles) == 3027
    @test all(isfinite, particles.Density)
end

@testset "generate_mdbc_ghosts normal modes (2D & 3D)" begin
    dx = 0.02

    # 1. 2D vertical baffle (2 layers thick: x = 0.50 and x = 0.52)
    baffle_pts_path = [(0.50, 0.0), (0.50, 0.40)]
    baffle = polyline(baffle_pts_path; thickness = dx, side = :right)
    baffle_sampled = only(sample_particles([ParticleRegion("Baffle", baffle, Fixed)], dx)).positions
    @test !isempty(baffle_sampled)
    interior_y = [p for p in baffle_sampled if 0.06 <= p[2] <= 0.34]
    @test !isempty(interior_y)

    # :both generates outward normals in BOTH directions (left layer -> -x, right layer -> +x)
    g_both = generate_mdbc_ghosts(baffle, interior_y, dx;
        normal_mode = :both, path_points = baffle_pts_path, path_closed = false, wall_side = :right)
    @test length(g_both.ghost_points) == length(interior_y)
    @test g_both.ghost_normals ≈ g_both.ghost_points .- interior_y
    left_layer  = [i for (i, p) in enumerate(interior_y) if isapprox(p[1], 0.50; atol = 1e-6)]
    right_layer = [i for (i, p) in enumerate(interior_y) if isapprox(p[1], 0.52; atol = 1e-6)]
    @test !isempty(left_layer) && !isempty(right_layer)
    @test all(i -> isapprox(g_both.ghost_normals[i][1], -dx; atol = 1e-9) &&
                   isapprox(g_both.ghost_normals[i][2], 0.0; atol = 1e-9), left_layer)
    @test all(i -> isapprox(g_both.ghost_normals[i][1], +dx; atol = 1e-9) &&
                   isapprox(g_both.ghost_normals[i][2], 0.0; atol = 1e-9), right_layer)

    # :left forces ALL layers of the baffle to point left (-x, path left_normal)
    g_left = generate_mdbc_ghosts(baffle, interior_y, dx;
        normal_mode = :left, path_points = baffle_pts_path, path_closed = false, wall_side = :right)
    @test all(i -> isapprox(g_left.ghost_normals[i][1], -dx; atol = 1e-9), left_layer)
    @test all(i -> isapprox(g_left.ghost_normals[i][1], -3dx; atol = 1e-9), right_layer)

    # :right forces ALL layers of the baffle to point right (+x, path right normal)
    g_right = generate_mdbc_ghosts(baffle, interior_y, dx;
        normal_mode = :right, path_points = baffle_pts_path, path_closed = false, wall_side = :right)
    @test all(i -> isapprox(g_right.ghost_normals[i][1], +3dx; atol = 1e-9), left_layer)
    @test all(i -> isapprox(g_right.ghost_normals[i][1], +dx; atol = 1e-9), right_layer)

    # :auto on side=:right polyline defaults to the cavity side (:left)
    g_auto = generate_mdbc_ghosts(baffle, interior_y, dx;
        normal_mode = :auto, path_points = baffle_pts_path, path_closed = false, wall_side = :right)
    @test g_auto.ghost_normals ≈ g_left.ghost_normals

    # 2. Odd 3-layer wall in :both mode gives deterministic centerline tie-breaking
    baffle3 = rectangle((0.50, 0.0), 2dx, 0.40)
    b3_pts = [p for p in only(sample_particles([ParticleRegion("B3", baffle3, Fixed)], dx)).positions
              if 0.06 <= p[2] <= 0.34]
    g_b3 = generate_mdbc_ghosts(baffle3, b3_pts, dx; normal_mode = :both)
    center_idxs = [i for (i, p) in enumerate(b3_pts) if isapprox(p[1], 0.50 + dx; atol = 1e-6)]
    @test !isempty(center_idxs)
    center_signs = unique(sign(g_b3.ghost_normals[i][1]) for i in center_idxs)
    @test length(center_signs) == 1 && only(center_signs) != 0.0

    # 3. 2D closed hollow tank outline: :inward vs :outward vs :both
    tank = outline(rectangle((0.0, 0.0), 0.40, 0.40); thickness = 3dx, side = :outward)
    tank_pts = only(sample_particles([ParticleRegion("Tank", tank, Fixed)], dx)).positions
    left_wall = [p for p in tank_pts if p[1] <= 1e-6 && 0.10 <= p[2] <= 0.30]
    @test !isempty(left_wall)

    t_in  = generate_mdbc_ghosts(tank, left_wall, dx; normal_mode = :inward)
    t_out = generate_mdbc_ghosts(tank, left_wall, dx; normal_mode = :outward)
    t_bth = generate_mdbc_ghosts(tank, left_wall, dx; normal_mode = :both)
    # Left tank wall x ∈ [-3dx, 0]: inward points +x, outward points -x, both splits by half-thickness
    @test all(n -> n[1] > 0.0, t_in.ghost_normals)
    @test all(n -> n[1] < 0.0, t_out.ghost_normals)
    inner_half = [i for (i, p) in enumerate(left_wall) if p[1] > -1.5dx]
    outer_half = [i for (i, p) in enumerate(left_wall) if p[1] < -1.5dx]
    @test !isempty(inner_half) && !isempty(outer_half)
    @test all(i -> t_bth.ghost_normals[i][1] > 0.0, inner_half)
    @test all(i -> t_bth.ghost_normals[i][1] < 0.0, outer_half)

    # 4. Explicit direction vector mode on a solid rectangle
    piston = rectangle((0.0, 0.0), 2dx, 0.30)
    piston_pts = [p for p in only(sample_particles([ParticleRegion("P", piston, Moving)], dx)).positions
                  if 0.06 <= p[2] <= 0.24]
    g_dir = generate_mdbc_ghosts(piston, piston_pts, dx; normal_mode = SVector(1.0, 0.0))
    @test all(n -> n[1] >= dx - 1e-9 && abs(n[2]) < 1e-9, g_dir.ghost_normals)

    # 5. Multi-region generate_mdbc_ghosts honoring per-region ParticleRegion.normal_mode and override
    water = rectangle((0.0, 0.0), 0.40, 0.20)
    divider = rectangle((0.18, 0.0), dx, 0.30)
    regs = [
        ParticleRegion("Tank", tank, Fixed; normal_mode = :inward),
        ParticleRegion("Divider", divider, Fixed; normal_mode = :both),
        ParticleRegion("Water", water, Fluid),
    ]
    samp = sample_particles(regs, dx)
    multi = generate_mdbc_ghosts(regs, samp, dx)
    @test length(multi) == 3
    @test length(multi[1].ghost_points) == length(samp[1].positions)
    @test length(multi[2].ghost_points) == length(samp[2].positions)
    @test isempty(multi[3].ghost_points) && isempty(multi[3].ghost_normals)
    # Divider has particles pointing both -x and +x
    div_mid = [i for (i, p) in enumerate(samp[2].positions) if 0.06 <= p[2] <= 0.24]
    @test any(i -> multi[2].ghost_normals[i][1] < -0.5dx, div_mid)
    @test any(i -> multi[2].ghost_normals[i][1] >  0.5dx, div_mid)
    # Global override normal_mode = :both overrides Tank's :inward
    multi_override = generate_mdbc_ghosts(regs, samp, dx; normal_mode = :both)
    tank_left_outer = [i for (i, p) in enumerate(samp[1].positions)
                       if isapprox(p[1], -3dx; atol = 1e-6) && 0.10 <= p[2] <= 0.30]
    @test all(i -> multi[1].ghost_normals[i][1] > 0.0, tank_left_outer)
    @test all(i -> multi_override[1].ghost_normals[i][1] < 0.0, tank_left_outer)

    # 6. 3D ExtrudedPolygon :both vs :inward vs :outward
    dx3 = 0.05
    box3 = prism(rectangle((0.0, 0.0), 0.20, 0.20), 0.0, 0.20)
    box3_pts = only(sample_particles([ParticleRegion("Box3", box3, Fixed)], dx3)).positions
    g3_both = generate_mdbc_ghosts(box3, box3_pts, dx3; normal_mode = :both)
    @test any(n -> n[1] < -0.5dx3, g3_both.ghost_normals)
    @test any(n -> n[1] >  0.5dx3, g3_both.ghost_normals)
    @test any(n -> n[2] < -0.5dx3, g3_both.ghost_normals)
    @test any(n -> n[2] >  0.5dx3, g3_both.ghost_normals)
    @test any(n -> n[3] < -0.5dx3, g3_both.ghost_normals)
    @test any(n -> n[3] >  0.5dx3, g3_both.ghost_normals)

    ring3 = prism(outline(rectangle((0.0, 0.0), 0.30, 0.30); thickness = 2dx3, side = :outward), 0.0, 0.20)
    ring3_pts = [p for p in only(sample_particles([ParticleRegion("Ring3", ring3, Fixed)], dx3)).positions
                 if p[1] <= 1e-6 && 0.10 <= p[2] <= 0.20 && isapprox(p[3], 0.10; atol = 1e-6)]
    r3_in  = generate_mdbc_ghosts(ring3, ring3_pts, dx3; normal_mode = :inward)
    r3_out = generate_mdbc_ghosts(ring3, ring3_pts, dx3; normal_mode = :outward)
    r3_bth = generate_mdbc_ghosts(ring3, ring3_pts, dx3; normal_mode = :both)
    @test all(n -> n[1] > 0.0, r3_in.ghost_normals)
    @test all(n -> n[1] < 0.0, r3_out.ghost_normals)
    @test any(n -> n[1] > 0.0, r3_bth.ghost_normals) && any(n -> n[1] < 0.0, r3_bth.ghost_normals)

    # 7. Validation errors
    @test_throws ArgumentError ParticleRegion("Bad", baffle, Fixed; normal_mode = :bogus)
    @test_throws ArgumentError generate_mdbc_ghosts(baffle, interior_y, dx; normal_mode = :bogus)
    @test_throws ArgumentError generate_mdbc_ghosts(baffle, interior_y, dx; normal_mode = SVector(0.0, 0.0))
    @test_throws DimensionMismatch generate_mdbc_ghosts(baffle, interior_y, dx; normal_mode = SVector(1.0, 0.0, 0.0))
end
