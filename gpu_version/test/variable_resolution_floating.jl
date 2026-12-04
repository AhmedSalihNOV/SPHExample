module VariableResolutionFloatingTests

using Test, SPHExampleGPU, CUDA, StaticArrays, StructArrays, LinearAlgebra, HDF5, CSV

const FLOAT2 = (
    mass = 23.42, cog = 0.100, radius = 0.20, corner = 0.15,
    height = 0.33, draft = 0.23, offset = -0.088,
)

function _in_float(p, r, base)
    z = p[3] - base
    rad = hypot(p[1], p[2])
    core = r.radius - r.corner
    return z <= r.height && hypot(max(rad - core, 0.0), max(r.corner - z, 0.0)) <= r.corner
end

function _project_float(p, r, base)
    rad = hypot(p[1], p[2])
    core = r.radius - r.corner
    cz, top = base + r.corner, base + r.height
    candidates = [SVector(rad, top), SVector(r.radius, clamp(p[3], cz, top))]
    if rad <= core
        push!(candidates, SVector(rad, base))
    else
        off = SVector(rad - core, min(p[3] - cz, 0.0))
        dir = iszero(off) ? SVector(1.0, 0.0) : off / norm(off)
        push!(candidates, SVector(core + r.corner * dir[1], cz + r.corner * dir[2]))
    end
    q = candidates[argmin(norm.(candidates .- Ref(SVector(rad, p[3]))))]
    dir = iszero(rad) ? SVector(1.0, 0.0) : SVector(p[1], p[2]) / rad
    return SVector(q[1] * dir[1], q[1] * dir[2], q[2])
end

function _sample_float_tank(constants::SimulationConstants{T}, kernel; dx, half_width, depth,
        wall_top_z = 0.25, pause_time = 0.01, sampling_box = nothing) where {T}
    nx, nz = round(Int, 2 * half_width / dx), round(Int, depth / dx)
    layers = ceil(Int, kernel.H / dx)
    base = FLOAT2.offset - FLOAT2.draft
    eq_z = FLOAT2.cog - FLOAT2.draft
    top = max(nz - 1, ceil(Int, (depth + base + FLOAT2.height) / dx))
    wall_top = ceil(Int, (depth + wall_top_z) / dx)
    rx, ry, rz = -layers:nx+layers-1, -layers:nx+layers-1, -layers:max(top, wall_top)
    if sampling_box !== nothing
        clip(inds, orig, ax) = max(first(inds), ceil(Int, (sampling_box.lower[ax] - orig) / dx - 0.5)):min(last(inds), floor(Int, (sampling_box.upper[ax] - orig) / dx - 0.5))
        rx, ry, rz = clip(rx, -nx * dx / 2, 1), clip(ry, -nx * dx / 2, 2), clip(rz, -depth, 3)
    end
    wall, water, body = SVector{3, Float64}[], SVector{3, Float64}[], SVector{3, Float64}[]
    for iz in rz, iy in ry, ix in rx
        p = SVector((ix + 0.5 - nx / 2) * dx, (iy + 0.5 - nx / 2) * dx, (iz + 0.5) * dx - depth)
        if iz < 0 || !(0 <= ix < nx && 0 <= iy < nx)
            iz <= wall_top && push!(wall, p)
        elseif _in_float(p, FLOAT2, base)
            push!(body, p)
        elseif iz < nz
            push!(water, p)
        end
    end
    floating = FloatingDetails{T}(
        RelativeWeight = FLOAT2.mass / (constants.m₀ * length(body)),
        PauseTime = pause_time,
        Center = (0.0, 0.0, eq_z + FLOAT2.offset),
    )
    hydro(pts) = hydrostatic_density(pts, constants; water_level = 0.0)
    wall_ghosts = [2 * SVector(clamp(p[1], -half_width, half_width), clamp(p[2], -half_width, half_width), max(p[3], -depth)) - p for p in wall]
    body_ghosts = [2 * _project_float(p, FLOAT2, base) - p for p in body]
    bd(pts, g) = StructArray((; Position = pts, Density = T.(hydro(pts)), GhostPoints = g, GhostNormals = g .- pts))
    return [
        SPHGeometry{3, T}(Particles = bd(wall, wall_ghosts), GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(water; Density = hydro(water), GroupMarker = 2, Type = Fluid),
        SPHGeometry{3, T}(Particles = bd(body, body_ghosts), GroupMarker = 3, Type = Floating, Floating = floating),
    ]
end

@testset "Fixed 3D refinement with a fine-only floating body" begin
    mktempdir() do path
        dx, half_width, depth, h_fac = 0.05, 0.8, 0.8, 1.0
        box = VariableResolutionBox((-0.60, -0.60, -0.625), (0.60, 0.60, 0.50))
        constants = SimulationConstants{Float32}(3; dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, CFL = 0.2, ν₀ = 1e-6, δᵩ = 0.1)
        kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h_fac * dx))
        coarse_all = _sample_float_tank(constants, kernel; dx, half_width, depth)
        coarse_geometry = coarse_all[1:2]

        fine_dx = dx / box.ratio
        fine_constants = SimulationConstants{Float32}(3; dx = fine_dx, ρ₀ = constants.ρ₀, g = constants.g,
            c₀ = constants.c₀, CFL = constants.CFL, ν₀ = constants.ν₀, δᵩ = constants.δᵩ)
        fine_kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h_fac * fine_dx))
        limits = SPHExampleGPU.VariableResolution.resolution_limits(box, Float64(kernel.h), Float64(fine_kernel.h))
        fine_geometry = filter(g -> !isempty(g.Particles),
            _sample_float_tank(fine_constants, fine_kernel; dx = fine_dx, half_width, depth,
                sampling_box = (; lower = limits.fine_outer_lo, upper = limits.fine_outer_hi)))

        metadata = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, StoreLog}(
            SimulationName = "FreeHeave", SaveLocation = path, SimulationTime = 0.025, OutputTimes = 0.025,
            OutputVariables = ["Type", "Resolution", "Spacing", "Mass"],
            ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
            GPUDoublePosition = true, GPUUseGraph = true, GPUClipTimeStepToOutput = true, GPUMaxStepsPerSync = 4,
        )
        metadata.VariableResolution = VariableResolutionConfig(box; fine_geometry, fine_constants, fine_kernel)
        damping = DampingCylinder((0.0, 0.0, -depth), (0.0, 0.0, 0.25), half_width - 0.20, half_width; rate = 12.0)

        body = only(filter(g -> g.Type == Floating, fine_geometry))
        @test all(g -> g.Type != Floating, coarse_geometry)
        @test body.Floating.RelativeWeight * fine_constants.m₀ * length(body.Particles) ≈ FLOAT2.mass rtol = 2e-7
        @test fine_constants.m₀ ≈ constants.m₀ / 8
        @test length(only(filter(g -> g.Type == Fluid, fine_geometry)).Particles) > 0

        if CUDA.functional()
            sampling = (; times = collect(0.005:0.005:0.025), floating_history = true)
            logger = SimulationLogger(path)
            host = AllocateDataStructures(coarse_geometry, metadata)
            result = try
                RunSimulation(
                    SimGeometry = coarse_geometry, SimMetaData = metadata, SimConstants = constants,
                    SimKernel = kernel, SimLogger = logger, SimParticles = host,
                    SimViscosity = Laminar(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(), SimDamping = damping,
                    SimStateSampling = sampling,
                )
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test result.final_state.complete
            @test result.diagnostics.output_frames == 2
            @test all(e -> iszero(e[3]) && iszero(e[4]), result.diagnostics.resolution.events)
            (; coarse, fine) = result.final_state.resolution
            @test count(==(Floating), coarse.Type) == 0
            @test count(==(Floating), fine.Type) == length(body.Particles)
            @test length(unique(host.ID)) == length(host)
            @test all(isfinite, host.Density)
            samples = CSV.File(joinpath(path, "FreeHeave_Floating.csv"))
            center = getproperty(samples, Symbol("Center:2"))
            force = getproperty(samples, Symbol("Force:2"))
            @test samples.Time == [0.0; sampling.times]
            @test all(==(first(center)), center[1:3])
            @test center[end] > first(center)
            @test all(isfinite, force) && force[3] > 0
            h5open(joinpath(path, "FreeHeave.vtkhdf"), "r") do file
                @test read(file["VTKHDF/Particles/Steps/Values"]) == [0.0, 0.025]
                @test read(file["VTKHDF/FloatingBodies/Steps/Values"]) == [0.0, 0.025]
                @test Set(read(file["VTKHDF/Particles/PointData/Resolution"])) == Set(Int8[0, 1])
            end
        end
    end
end

end
