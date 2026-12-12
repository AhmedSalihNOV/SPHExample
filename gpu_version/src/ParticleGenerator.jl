module ParticleGenerator

"""
Fill Meshes.jl polygons with SPH particles.

One lattice of spacing `dx` is laid over all regions with `RegularSampling`
and every lattice point is handed to the *first* region that contains it.
Listing the walls before the fluid therefore guarantees that boundary and
fluid particles never overlap, without any pairwise distance checks.

Selected 2D regions can instead be sampled along their own shape
(`sampling = :conforming`): their particles lie on layers parallel to the
outline, so arcs and slanted walls are followed closely at the right spacing,
while every other region keeps the common lattice.
"""

export ParticleRegion, sample_particles, hydrostatic_density, write_particle_csv,
       MDBC_NORMAL_MODES, generate_mdbc_ghosts

using LinearAlgebra: dot, norm
using Meshes
using StaticArrays

using ..SimulationGeometry: ParticleType, Fluid
using ..PolygonDrawing: ExtrudedPolygon, normalized_rings, layer_points,
                        shapes_signed_distance
using ..STLDiscretization: TriangleSurface, signed_distance as stl_signed_distance,
                           nearest_surface as stl_nearest_surface,
                           inside_surface as stl_inside_surface

const PolygonGeometry = Union{PolyArea, Multi}
const GeometryUnion   = Union{Tuple, AbstractVector}

"""Supported symbolic normal-generation modes for [`generate_mdbc_ghosts`](@ref)."""
const MDBC_NORMAL_MODES = (:auto, :both, :inward, :outward, :left, :right)

@inline function _validate_normal_mode(mode::Symbol)
    mode in MDBC_NORMAL_MODES ||
        throw(ArgumentError("normal_mode must be one of $(MDBC_NORMAL_MODES), got $(repr(mode))"))
    return mode
end

"""
    ParticleRegion(name, geometry, type; include_surface = type != Fluid, offset = 0,
                   sampling = :lattice, layers = nothing, normal_mode = :auto)

A geometry to fill with particles of a given `ParticleType`: a `PolyArea` or a
`Multi` of `PolyArea`s in 2D, an `ExtrudedPolygon` (see `prism`) in 3D, or a
tuple or vector of such geometries filled as their union. With
`include_surface = true` lattice points on the outline belong to the region, so
walls own their surfaces. With `false` only the open interior is filled and the
particles stop one lattice spacing short of the outline, which is what a fluid
resting against a wall or a free surface needs.

`offset` shrinks the region by that distance: only lattice points at least
`offset` inside the outline are filled, so the particles keep this gap to the
original edges (a negative `offset` grows the region instead). The surface rule
then applies to the shrunk outline. For a union the distance is measured to the
nearest part, which is exact outside but may underestimate the depth near seams
where parts overlap.

`sampling = :conforming` (2D only) samples the region along its own shape
instead of on the lattice. The particles lie on layers parallel to the
outline (every ring, holes included), at depths `0, dx, 2dx, …` inside it, and
each layer is split evenly into steps of about `dx` with a particle on every
sharp corner. The first layer lies on the outline with `include_surface`
and one spacing inside without, both moved inwards by `offset`. `layers` limits
the number of layers; by default the region is filled to its core. A particle
closer than `dx / 2` to one already placed is dropped. See `sample_particles`
for how conforming and lattice regions share the domain.

`normal_mode` controls how [`generate_mdbc_ghosts`](@ref) orients mDBC ghost
points and normals for boundary regions (`:auto`, `:both`, `:inward`,
`:outward`, `:left`, or `:right`; default `:auto`). Use `:both` for internal
baffles, dividers, floating bodies, or obstacles that fluid may hit from any
side; use `:inward` / `:outward` (or `:left` / `:right` on polyline walls) for
single-sided walls so every boundary layer mirrors into the fluid.
"""
struct ParticleRegion{G}
    name::String
    geometry::G
    type::ParticleType
    include_surface::Bool
    offset::Float64
    sampling::Symbol
    layers::Union{Nothing, Int}
    normal_mode::Symbol
end

function ParticleRegion(name, geometry, type::ParticleType; include_surface = type != Fluid,
                        offset::Real = 0, sampling::Symbol = :lattice,
                        layers::Union{Nothing, Integer} = nothing,
                        normal_mode::Symbol = :auto)
    sampling in (:lattice, :conforming) ||
        throw(ArgumentError("sampling must be :lattice or :conforming, got $(repr(sampling))"))
    if layers !== nothing
        sampling === :conforming ||
            throw(ArgumentError("layers only applies to sampling = :conforming"))
        layers >= 1 || throw(ArgumentError("layers must be at least 1, got $layers"))
    end
    _validate_normal_mode(normal_mode)
    return ParticleRegion(String(name), geometry, type, include_surface, Float64(offset),
                          sampling, layers === nothing ? nothing : Int(layers), normal_mode)
end

"""
    sample_particles(regions, dx; tolerance = 1e-6 * dx)

Sample all `regions` with particle spacing `dx` and return a vector with one
entry `(; name, type, positions)` per region, in the order of `regions`.
`tolerance` is the distance within which a point counts as lying on an outline.

Lattice regions share one lattice and each lattice point is given to the first
region that contains it. A region with `sampling = :conforming` places its own
particles along its shape (see `ParticleRegion`) and claims the band they cover,
reaching `dx / 2` beyond its first and last layers. Later regions skip the
lattice points in that band, so they keep at least half a spacing from these
particles. Its own particles are dropped where an earlier region owns the
point or within `dx / 2` of an earlier particle. List conforming boundaries
before the fluid and the walls around them.

A lower precision `dx` such as `SimConstants.dx` with `Float32` is used as the
decimal it represents (`0.02f0` → `0.02`), see `lattice_spacing`.
"""
function sample_particles(@nospecialize(regions::AbstractVector{<:ParticleRegion}), dx::Real;
                          tolerance::Real = 1e-6 * lattice_spacing(dx))
    return _sample_particles_impl(ParticleRegion[r for r in regions], lattice_spacing(dx), Float64(tolerance))
end

@noinline function _sample_particles_impl(regions::Vector{ParticleRegion}, dx::Float64, tolerance::Float64)
    lattice = particle_lattice(regions, dx)
    D = length(eltype(lattice))
    claimed = falses(length(lattice))
    placed = PointHash{D}(dx)
    territories = Function[]  # whether an earlier region owns a point
    results = Vector{NamedTuple{(:name, :type, :positions), Tuple{String, ParticleType, Vector{SVector{D, Float64}}}}}(undef, length(regions))

    for (k, region) in enumerate(regions)
        positions, territory = if region.sampling === :conforming
            conforming_positions!(claimed, lattice, region, dx, tolerance, territories, placed)
        else
            lattice_positions!(claimed, lattice, region, tolerance),
            x -> owns(region, x, tolerance)
        end
        push!(territories, territory)
        foreach(x -> push!(placed, x), positions)
        results[k] = (; region.name, region.type, positions)
    end
    return results
end

"""
    lattice_spacing(dx) -> Float64

The particle spacing in `Float64`. Lower precision floats are widened to their
shortest decimal form, because `Float64(0.02f0) = 0.019999999552965164` would
shift lattice point `k` by `k * 4.5e-10` from the `Float64` outlines. Points on
the walls then miss the outline tolerance, so walls lose particles and the
fluid takes their places.
"""
lattice_spacing(dx::Float64) = dx
lattice_spacing(dx::Union{Float16, Float32}) = parse(Float64, string(dx))
lattice_spacing(dx::Real) = Float64(dx)

"""Unclaimed lattice points owned by `region`, which are marked as claimed."""
function lattice_positions!(claimed, lattice, region, tolerance)
    # Points further than this outside the bounding box cannot be owned,
    # which spares the distance computation for most of the lattice.
    margin = max(-region.offset, 0.0) + tolerance
    positions = eltype(lattice)[]
    for i in candidate_indices(claimed, lattice, region.geometry, margin)
        if owns(region, lattice[i], tolerance)
            claimed[i] = true
            push!(positions, lattice[i])
        end
    end
    return positions
end

"""Indices of unclaimed lattice points within `margin` of the bounding box of `geometry`."""
function candidate_indices(claimed, lattice, geometry, margin)
    lo, hi = geometry_bounds(geometry)
    lo, hi = lo .- margin, hi .+ margin
    return (i for (i, x) in enumerate(lattice) if !claimed[i] && all(lo .<= x .<= hi))
end

# Turns sharper than this make a vertex a corner that always gets a particle.
const CONFORMING_CORNER_ANGLE = deg2rad(30)

"""
    conforming_positions!(claimed, lattice, region, dx, tolerance, territories, placed)

Particles of a conforming `region` and the test for its territory. Particles in
the territory of an earlier region or within `dx / 2` of a particle already
placed are dropped. The lattice points the region's band covers are marked as
claimed.
"""
function conforming_positions!(claimed, lattice, region, dx, tolerance, territories, placed)
    geometry_dim(region.geometry) == 2 ||
        throw(ArgumentError("conforming sampling supports 2D regions only"))
    clearance = dx / 2
    first_depth = region.offset + (region.include_surface ? 0.0 : Float64(dx))
    shapes = [normalized_rings(p) for p in conforming_polygons(region.geometry)]
    candidates, last_depth = conforming_layers(shapes, region.geometry, dx, first_depth,
                                               region.layers)
    own = PointHash{2}(dx)
    positions = eltype(lattice)[]
    for x in candidates
        any(owned -> owned(x), territories) && continue
        (isnear(placed, x, clearance) || isnear(own, x, clearance)) && continue
        push!(own, x)
        push!(positions, x)
    end

    shallowest, deepest = first_depth - clearance, last_depth + clearance
    function territory(x)
        depth = shapes_signed_distance(shapes, x)
        return shallowest + tolerance < depth < deepest - tolerance
    end
    for i in candidate_indices(claimed, lattice, region.geometry, max(-shallowest, 0.0))
        territory(lattice[i]) && (claimed[i] = true)
    end
    return positions, territory
end

"""
    conforming_layers(shapes, geometry, dx, first_depth, layers)

Points on the layers `first_depth + k dx` (`k = 0, 1, …`) inside the union of
`shapes` (the rings of the polygons of `geometry`), at most `layers` of them,
and the depth of the last layer (`Inf` when the geometry is filled to its
core). Each layer is sampled with `layer_points`.
"""
function conforming_layers(shapes, geometry, dx, first_depth, layers)
    lo, hi = geometry_bounds(geometry)
    max_layers = something(layers, ceil(Int, (maximum(hi - lo) + abs(first_depth)) / dx) + 2)
    points = SVector{2, Float64}[]
    for k in 0:(max_layers - 1)
        layer = layer_points(shapes, first_depth + k * dx, dx, CONFORMING_CORNER_ANGLE)
        isempty(layer) && return points, Inf
        append!(points, (round.(x; sigdigits = 12) for x in layer))
    end
    return points, layers === nothing ? Inf : first_depth + (max_layers - 1) * dx
end

conforming_polygons(geometry::PolyArea)      = [geometry]
conforming_polygons(geometry::Multi)         = reduce(vcat, map(conforming_polygons, parent(geometry)))
conforming_polygons(geometry::GeometryUnion) = reduce(vcat, map(conforming_polygons, collect(geometry)))
conforming_polygons(geometry) = unsupported_geometry(geometry)

"""Points bucketed in square cells of `cell`, to find neighbours within one cell size."""
struct PointHash{D}
    cell::Float64
    buckets::Dict{NTuple{D, Int}, Vector{SVector{D, Float64}}}
end
PointHash{D}(cell) where {D} =
    PointHash{D}(Float64(cell), Dict{NTuple{D, Int}, Vector{SVector{D, Float64}}}())

bucket(hash::PointHash{D}, x) where {D} = ntuple(d -> floor(Int, x[d] / hash.cell), D)

Base.push!(hash::PointHash, x) = push!(get!(Vector{eltype(valtype(hash.buckets))},
                                            hash.buckets, bucket(hash, x)), x)

"""Whether a point of `hash` lies closer than `radius` (at most the cell size) to `x`."""
function isnear(hash::PointHash{D}, x, radius) where {D}
    centre = bucket(hash, x)
    for shift in CartesianIndices(ntuple(_ -> -1:1, D))
        points = get(hash.buckets, centre .+ Tuple(shift), nothing)
        points === nothing && continue
        any(p -> norm(p - x) < radius, points) && return true
    end
    return false
end

"""
    particle_lattice(regions, dx)

Lattice points of spacing `dx` covering every region, sampled with
`RegularSampling` over the common bounding box. The box is widened to whole
multiples of `dx` so that the lattice passes through the origin, and the
coordinates are rounded to remove the floating point noise of the sampling.
"""
function particle_lattice(regions, dx::Real)
    D = geometry_dim(first(regions).geometry)
    all(region -> geometry_dim(region.geometry) == D, regions) ||
        throw(ArgumentError("all particle regions must have the same dimension"))
    lo = fill(Inf, D)
    hi = fill(-Inf, D)
    for region in regions
        box_lo, box_hi = geometry_bounds(region.geometry)
        growth = max(-region.offset, 0.0)  # a negative offset extends past the outline
        lo .= min.(lo, box_lo .- growth)
        hi .= max.(hi, box_hi .+ growth)
    end
    lo = floor.(lo ./ dx) .* dx
    hi = ceil.(hi ./ dx) .* dx
    sizes = round.(Int, (hi .- lo) ./ dx) .+ 1

    box = Box(Point(lo...), Point(hi...))
    return [snap_to_lattice(plain_coordinates(p), dx)
            for p in sample(box, RegularSampling(sizes...))]
end

plain_coordinates(p::Point) = SVector(Meshes.ustrip.(to(p))...)

# Round to the nearest lattice node and drop binary noise (0.8600000000000001 → 0.86).
snap_to_lattice(x, dx) = round.(round.(x ./ dx) .* dx; sigdigits = 12)

"""
Whether `region` claims the lattice point `x`; see `ParticleRegion` for the
surface and offset rules. The test uses the signed distance to the outline
(positive inside), so `offset` shrinks or grows the region without rebuilding
its polygons.
"""
function owns(region::ParticleRegion, x, tolerance)
    signed_distance = geometry_signed_distance(region.geometry, x)
    return region.include_surface ? signed_distance >= region.offset - tolerance :
                                    signed_distance >  region.offset + tolerance
end

"""
    geometry_signed_distance(geometry, x)

Distance from the point `x` (plain coordinates) to the outline of `geometry`,
positive inside and negative outside.
"""
function geometry_signed_distance(geometry::PolygonGeometry, x)
    point = Point(x...)
    distance = minimum(outline_segments(geometry)) do segment
        Meshes.ustrip(Meshes.evaluate(Meshes.Euclidean(), point, segment))
    end
    return point in geometry ? distance : -distance
end

# A prism is the intersection of its base column and the slab bottom ≤ z ≤ top.
function geometry_signed_distance(geometry::ExtrudedPolygon, x)
    across = geometry_signed_distance(geometry.base, SVector(x[1], x[2]))
    along  = min(x[3] - geometry.bottom, geometry.top - x[3])
    across >= 0 && along >= 0 && return min(across, along)
    return -hypot(min(across, 0.0), min(along, 0.0))
end

geometry_signed_distance(geometry::TriangleSurface, x) =
    -stl_signed_distance(geometry, x)

geometry_signed_distance(geometry::GeometryUnion, x) =
    maximum(part -> geometry_signed_distance(part, x), geometry)

geometry_signed_distance(geometry, x) = unsupported_geometry(geometry)

outline_segments(geometry) = (s for ring in rings(geometry) for s in segments(ring))

"""Lower and upper corners of the bounding box of `geometry`, as plain coordinates."""
function geometry_bounds(geometry::PolygonGeometry)
    box = boundingbox(geometry)
    return plain_coordinates(minimum(box)), plain_coordinates(maximum(box))
end

function geometry_bounds(geometry::ExtrudedPolygon)
    lo, hi = geometry_bounds(geometry.base)
    return SVector(lo[1], lo[2], geometry.bottom), SVector(hi[1], hi[2], geometry.top)
end

geometry_bounds(geometry::TriangleSurface) =
    (geometry.nodes[1].lower, geometry.nodes[1].upper)

function geometry_bounds(geometry::GeometryUnion)
    isempty(geometry) && throw(ArgumentError("a union of geometries cannot be empty"))
    bounds = map(geometry_bounds, collect(geometry))
    return reduce((a, b) -> min.(a, b), first.(bounds)),
           reduce((a, b) -> max.(a, b), last.(bounds))
end

geometry_bounds(geometry) = unsupported_geometry(geometry)

geometry_dim(geometry::PolygonGeometry) = embeddim(geometry)
geometry_dim(::ExtrudedPolygon)         = 3
geometry_dim(::TriangleSurface)         = 3
function geometry_dim(geometry::GeometryUnion)
    isempty(geometry) && throw(ArgumentError("a union of geometries cannot be empty"))
    dims = unique(geometry_dim(part) for part in geometry)
    length(dims) == 1 ||
        throw(ArgumentError("a union cannot mix 2D and 3D geometries"))
    return only(dims)
end
geometry_dim(geometry) = unsupported_geometry(geometry)

unsupported_geometry(geometry) =
    throw(ArgumentError("particle regions must be a PolyArea, a Multi of PolyAreas, " *
                        "an ExtrudedPolygon, a TriangleSurface or a tuple or vector of those; got " *
                        "$(typeof(geometry))"))

"""
    hydrostatic_density(positions, SimConstants; water_level = highest particle)

Initial densities for which the solver's equation of state returns the
hydrostatic pressure `P = ρ₀ g (water_level - z)`, so a fluid at rest starts
with the correct pressure profile. `z` is the vertical (last) coordinate, the
`y` of 2D positions. `ρ₀`, `g` and `c₀` are taken from `SimConstants`.

By default the water level is the height of the highest particle, the
convention of DualSPHysics that reproduces `input/still_wedge`. Particles above
`water_level` get `ρ₀`.
"""
function hydrostatic_density(positions, SimConstants; water_level = maximum(last, positions))
    (; ρ₀, g, c₀) = SimConstants
    # `Pressure!` uses `EquationOfStateGamma7`, so invert it with γ = 7 as well.
    # The exact root is used: `Estimate7thRoot` (inside
    # `InverseHydrostaticEquationOfState`) is ~1e-13 off even at P = 0.
    invCb = SimConstants.γ / (c₀^2 * ρ₀)
    return map(positions) do x
        depth = max(water_level - last(x), zero(water_level))
        ρ₀ * (1 + ρ₀ * g * depth * invCb)^(1 / SimConstants.γ)
    end
end

"""
    write_particle_csv(path, positions; density, first_id = 0)

Write particles in the CSV layout read by `SPHGeometry` (`Idp`, `Vel:0..2`,
`Rhop`, `Points:0..2`). 2D positions are stored as `(x, 0, y)` because the
loader reads `Points:0` and `Points:2` in 2D. `density` is a number or one
value per particle. Coordinates and densities are written as `Float64`, the
precision used by the CSV loader, so `Float32` inputs round-trip exactly when
promoted for double-position simulations. Returns the id following the last
particle written, so consecutive files can continue the numbering.
"""
function write_particle_csv(path::AbstractString, positions; density, first_id::Integer = 0)
    densities = density isa Number ? Iterators.repeated(density) : density
    header    = ["Idp", "Vel:0", "Vel:1", "Vel:2", "Rhop", "Points:0", "Points:1", "Points:2"]
    open(path, "w") do io
        println(io, join("\"" .* header .* "\"", ","))
        for (k, (x, ρ)) in enumerate(zip(positions, densities))
            xyz = length(x) == 2 ? (Float64(x[1]), 0.0, Float64(x[2])) :
                                   Float64.(x)
            println(io, first_id + k - 1, ",0,0,0,", Float64(ρ), ",",
                    join(xyz, ","))
        end
    end
    return first_id + length(positions)
end

# ------------------------------------------------------------------------------
# Geometric mDBC ghost point & normal generation (2D and 3D)
# ------------------------------------------------------------------------------
const _Vec2 = SVector{2, Float64}
const _Vec3 = SVector{3, Float64}
const _Seg2 = Tuple{_Vec2, _Vec2, _Vec2}

@inline _left_normal2(u::_Vec2) = _Vec2(-u[2], u[1])

_base_polygons_2d(geometry::PolyArea)        = PolyArea[geometry]
_base_polygons_2d(geometry::Multi)           = reduce(vcat, map(_base_polygons_2d, parent(geometry)); init = PolyArea[])
_base_polygons_2d(geometry::ExtrudedPolygon) = _base_polygons_2d(geometry.base)
_base_polygons_2d(geometry::GeometryUnion)   = reduce(vcat, map(_base_polygons_2d, collect(geometry)); init = PolyArea[])
_base_polygons_2d(geometry)                  = unsupported_geometry(geometry)

_extruded_parts_3d(geometry::ExtrudedPolygon) = ExtrudedPolygon[geometry]
_extruded_parts_3d(geometry::GeometryUnion)   = reduce(vcat, map(_extruded_parts_3d, collect(geometry)); init = ExtrudedPolygon[])
_extruded_parts_3d(geometry)                  = unsupported_geometry(geometry)

function _extract_2d_ring_groups(geometry)
    outer_segs = _Seg2[]
    hole_segs  = _Seg2[]
    for poly in _base_polygons_2d(geometry)
        rings_list = normalized_rings(poly)
        for (ring_idx, ring) in enumerate(rings_list)
            target = ring_idx == 1 ? outer_segs : hole_segs
            n = length(ring)
            for i in 1:n
                a = _Vec2(Float64(ring[i][1]), Float64(ring[i][2]))
                b = _Vec2(Float64(ring[mod1(i + 1, n)][1]), Float64(ring[mod1(i + 1, n)][2]))
                e = b - a
                el = norm(e)
                el > 1e-12 || continue
                # normalized_rings orients outer rings CCW and holes CW so left_normal
                # points into the solid; -left_normal points out of the solid.
                n_out = -_left_normal2(e / el)
                push!(target, (a, b, n_out))
            end
        end
    end
    return outer_segs, hole_segs
end

function _point_in_any_fluid_2d(pt::_Vec2, fluid_geometries)::Bool
    isempty(fluid_geometries) && return false
    mp = Point(pt[1], pt[2])
    for fg in fluid_geometries
        if fg isa GeometryUnion
            _point_in_any_fluid_2d(pt, fg) && return true
        else
            g2 = fg isa ExtrudedPolygon ? fg.base : fg
            if mp in g2
                return true
            end
        end
    end
    return false
end

function _build_path_segments_2d(path_points, closed::Bool)
    pts = _Vec2[_Vec2(Float64(p[1]), Float64(p[2])) for p in path_points]
    n_pts = length(pts)
    p_segs = Tuple{_Vec2, _Vec2, _Vec2, _Vec2}[]
    n_pts < 2 && return p_segs
    seg_count = closed ? n_pts : (n_pts - 1)
    for i in 1:seg_count
        a = pts[i]
        b = pts[mod1(i + 1, n_pts)]
        e = b - a
        el = norm(e)
        el > 1e-12 || continue
        u = e / el
        push!(p_segs, (a, b, u, _left_normal2(u)))
    end
    return p_segs
end

function _classify_polyline_wall_segs(all_segs::Vector{_Seg2},
                                      path_segs::Vector{Tuple{_Vec2, _Vec2, _Vec2, _Vec2}},
                                      side_choice::Symbol)
    matched = _Seg2[]
    isempty(path_segs) && return matched
    for (a, b, n_out) in all_segs
        e = b - a
        el = norm(e)
        el > 1e-12 || continue
        u = e / el
        mid = 0.5 * (a + b)

        best_d2 = Inf
        best_par = -1.0
        best_left_n = _Vec2(0.0, 1.0)
        for (pa, pb, u_path, left_n) in path_segs
            ab = pb - pa
            ab2 = dot(ab, ab)
            t = ab2 > 0.0 ? clamp(dot(mid - pa, ab) / ab2, 0.0, 1.0) : 0.0
            q = pa + t * ab
            d2 = sum(abs2, mid - q)
            par = abs(dot(u, u_path))
            if !isfinite(best_d2)
                best_d2 = d2
                best_par = par
                best_left_n = left_n
            else
                tol = 1e-9 * max(best_d2, 1e-12)
                if d2 < best_d2 - tol || (abs(d2 - best_d2) <= tol && par > best_par)
                    best_d2 = d2
                    best_par = par
                    best_left_n = left_n
                end
            end
        end

        align = dot(n_out, best_left_n)
        if side_choice === :left && align > 0.5
            push!(matched, (a, b, n_out))
        elseif side_choice === :right && align < -0.5
            push!(matched, (a, b, n_out))
        end
    end
    return matched
end

function _filter_cavity_segments_2d(all_segs::Vector{_Seg2}, dx::Float64,
                                    fluid_geometries, dom_lo2, dom_hi2)
    has_fluid = !isempty(fluid_geometries)
    has_dom = dom_lo2 !== nothing && dom_hi2 !== nothing
    (!has_fluid && !has_dom) && return all_segs
    cavity_segs = _Seg2[]
    tol_box = 0.25 * dx
    for (a, b, n_out) in all_segs
        probe = 0.5 * (a + b) + (0.5 * dx) * n_out
        in_fluid = has_fluid && _point_in_any_fluid_2d(probe, fluid_geometries)
        in_box = has_dom &&
                 (dom_lo2[1] + tol_box <= probe[1] <= dom_hi2[1] - tol_box) &&
                 (dom_lo2[2] + tol_box <= probe[2] <= dom_hi2[2] - tol_box)
        if in_fluid || in_box
            push!(cavity_segs, (a, b, n_out))
        end
    end
    return isempty(cavity_segs) ? all_segs : cavity_segs
end

function _normalize_wall_side(wall_side)
    wall_side === nothing && return nothing
    s = wall_side isa Symbol ? Symbol(lowercase(String(wall_side))) :
        Symbol(lowercase(strip(String(wall_side))))
    return s
end

function _normalize_mdbc_mode(normal_mode, ::Val{D}) where {D}
    if normal_mode isa Symbol
        return _validate_normal_mode(normal_mode)
    elseif normal_mode isa AbstractString
        return _validate_normal_mode(Symbol(lowercase(strip(normal_mode))))
    elseif normal_mode isa Union{SVector, Tuple, AbstractVector}
        length(normal_mode) == D ||
            throw(DimensionMismatch("normal_mode direction vector must have length $D, got $(length(normal_mode))"))
        v = SVector{D, Float64}(ntuple(k -> Float64(normal_mode[k]), D))
        nv = norm(v)
        (isfinite(nv) && nv > 1e-12) ||
            throw(ArgumentError("normal_mode direction vector must be finite and non-zero, got $normal_mode"))
        return v / nv
    else
        throw(ArgumentError("normal_mode must be a Symbol in $(MDBC_NORMAL_MODES) or a $D-element direction vector, got $(typeof(normal_mode))"))
    end
end

function _select_segments_2d(geometry, dx::Float64, mode,
                             fluid_geometries, dom_lo2, dom_hi2,
                             path_points, path_closed::Bool, wall_side_sym)
    outer_segs, hole_segs = _extract_2d_ring_groups(geometry)
    all_segs = isempty(hole_segs) ? outer_segs : vcat(outer_segs, hole_segs)
    isempty(all_segs) && return all_segs, outer_segs, hole_segs

    if mode isa _Vec2
        matched = _Seg2[s for s in all_segs if dot(s[3], mode) > 0.5]
        return (isempty(matched) ? all_segs : matched), outer_segs, hole_segs
    end

    if mode === :both
        return all_segs, outer_segs, hole_segs
    elseif mode === :outward
        return (isempty(outer_segs) ? all_segs : outer_segs), outer_segs, hole_segs
    elseif mode === :inward
        if !isempty(hole_segs)
            return hole_segs, outer_segs, hole_segs
        end
        return _filter_cavity_segments_2d(all_segs, dx, fluid_geometries, dom_lo2, dom_hi2),
               outer_segs, hole_segs
    elseif mode === :left || mode === :right
        if path_points !== nothing
            p_segs = _build_path_segments_2d(path_points, path_closed)
            matched = _classify_polyline_wall_segs(all_segs, p_segs, mode)
            !isempty(matched) && return matched, outer_segs, hole_segs
            if !isempty(p_segs)
                sgn = mode === :left ? 1.0 : -1.0
                return _Seg2[(pa, pb, sgn * ln) for (pa, pb, _, ln) in p_segs], outer_segs, hole_segs
            end
        end
        dir_x = mode === :left ? -1.0 : 1.0
        matched = _Seg2[s for s in all_segs if s[3][1] * dir_x > 0.5]
        return (isempty(matched) ? all_segs : matched), outer_segs, hole_segs
    else
        # mode === :auto
        if path_points !== nothing && wall_side_sym !== nothing
            if path_closed
                if wall_side_sym === :outward && !isempty(hole_segs)
                    return hole_segs, outer_segs, hole_segs
                elseif wall_side_sym === :inward && !isempty(outer_segs)
                    return outer_segs, outer_segs, hole_segs
                elseif wall_side_sym === :right || wall_side_sym === :left
                    cavity_side = wall_side_sym === :right ? :left : :right
                    p_segs = _build_path_segments_2d(path_points, true)
                    matched = _classify_polyline_wall_segs(all_segs, p_segs, cavity_side)
                    !isempty(matched) && return matched, outer_segs, hole_segs
                end
            else
                if wall_side_sym === :right || wall_side_sym === :left
                    cavity_side = wall_side_sym === :right ? :left : :right
                    p_segs = _build_path_segments_2d(path_points, false)
                    matched = _classify_polyline_wall_segs(all_segs, p_segs, cavity_side)
                    !isempty(matched) && return matched, outer_segs, hole_segs
                    if !isempty(p_segs)
                        sgn = cavity_side === :left ? 1.0 : -1.0
                        return _Seg2[(pa, pb, sgn * ln) for (pa, pb, _, ln) in p_segs], outer_segs, hole_segs
                    end
                end
            end
        end
        return _filter_cavity_segments_2d(all_segs, dx, fluid_geometries, dom_lo2, dom_hi2),
               outer_segs, hole_segs
    end
end

function _closest_point_on_segments_2d(p::_Vec2, segs::Vector{_Seg2})
    best_d2 = Inf
    best_q = p
    best_n = _Vec2(0.0, 1.0)
    for (a, b, n_unit) in segs
        ab = b - a
        ab2 = dot(ab, ab)
        t = ab2 > 0.0 ? clamp(dot(p - a, ab) / ab2, 0.0, 1.0) : 0.0
        q = a + t * ab
        d2 = sum(abs2, p - q)
        # Tiny tie tolerance keeps equidistant centerline particles deterministic.
        if !isfinite(best_d2) || d2 < best_d2 - 1e-12 * max(best_d2, 1e-12)
            best_d2 = d2
            best_q = q
            best_n = n_unit
        end
    end
    return best_q, best_n, sqrt(best_d2)
end

function _reflect_2d_with_segs(p::_Vec2, dx::Float64, segs::Vector{_Seg2}, surface_shift::Float64)
    q, n_best, d_best = _closest_point_on_segments_2d(p, segs)
    # Collect distinct segment normals tied at the closest vertex q (sharp corners).
    n1 = n_best
    n2 = _Vec2(0.0, 0.0)
    has_n2 = false
    tol = 1e-5 * max(dx, 1e-6)
    for (a, b, n_unit) in segs
        ab = b - a
        ab2 = dot(ab, ab)
        t = ab2 > 0.0 ? clamp(dot(p - a, ab) / ab2, 0.0, 1.0) : 0.0
        qs = a + t * ab
        if norm(qs - q) <= tol && abs(norm(p - qs) - d_best) <= tol
            if dot(n_unit, n1) < 1.0 - 1e-6
                n2 = n_unit
                has_n2 = true
                break
            end
        end
    end
    shift_dist = surface_shift * dx
    shift_vec = if has_n2
        n_sum = n1 + n2
        if norm(n_sum) > 1e-6
            # Exact miter shift satisfying dot(shift_vec, n1) == dot(shift_vec, n2) == shift_dist,
            # clamped so acute corners stay well-conditioned.
            denom = max(1.0 + dot(n1, n2), 0.5)
            (shift_dist / denom) * n_sum
        else
            shift_dist * n_best
        end
    else
        shift_dist * n_best
    end
    q_virt = q + shift_vec
    g = 2.0 * q_virt - p
    min_offset = 0.5 * shift_dist
    if sum(abs2, g - p) < min_offset^2
        g = p + (2.0 * shift_dist) * n_best
    end
    return g
end

function _prism_3d_config(prism::ExtrudedPolygon, dx::Float64, mode,
                          fluid_geometries, dom_lo3, dom_hi3, fl_lo3,
                          path_points, path_closed::Bool, wall_side_sym)
    dom_lo2 = dom_lo3 === nothing ? nothing : _Vec2(dom_lo3[1], dom_lo3[2])
    dom_hi2 = dom_hi3 === nothing ? nothing : _Vec2(dom_hi3[1], dom_hi3[2])
    zmin = Float64(prism.bottom)
    zmax = Float64(prism.top)

    if mode isa _Vec3
        outer_segs, hole_segs = _extract_2d_ring_groups(prism.base)
        all_segs = isempty(hole_segs) ? outer_segs : vcat(outer_segs, hole_segs)
        segs2 = _Seg2[s for s in all_segs if dot(_Vec3(s[3][1], s[3][2], 0.0), mode) > 0.5]
        top_exposed = mode[3] > 0.5
        bot_exposed = mode[3] < -0.5
        is_floor_slab = isempty(segs2) && top_exposed && !bot_exposed
        return (; prism, zmin, zmax, segs2, top_exposed, bot_exposed,
                is_floor_slab, mirror_below_floor = false, fl_z_lo = NaN)
    end

    segs2, _, hole_segs = _select_segments_2d(
        prism.base, dx, mode, fluid_geometries, dom_lo2, dom_hi2,
        path_points, path_closed, wall_side_sym,
    )
    has_holes = !isempty(hole_segs)
    fl_z_lo = if fl_lo3 !== nothing && isfinite(fl_lo3[3])
        Float64(fl_lo3[3])
    elseif dom_lo3 !== nothing && isfinite(dom_lo3[3])
        Float64(dom_lo3[3])
    else
        NaN
    end

    if mode === :both
        return (; prism, zmin, zmax, segs2, top_exposed = true, bot_exposed = true,
                is_floor_slab = false, mirror_below_floor = false, fl_z_lo)
    elseif mode === :outward
        return (; prism, zmin, zmax, segs2, top_exposed = !has_holes, bot_exposed = !has_holes,
                is_floor_slab = false, mirror_below_floor = false, fl_z_lo)
    elseif mode === :left || mode === :right
        return (; prism, zmin, zmax, segs2, top_exposed = false, bot_exposed = false,
                is_floor_slab = false, mirror_below_floor = false, fl_z_lo)
    elseif mode === :inward && has_holes
        return (; prism, zmin, zmax, segs2, top_exposed = false, bot_exposed = false,
                is_floor_slab = false, mirror_below_floor = isfinite(fl_z_lo), fl_z_lo)
    else
        # :auto (or :inward on a solid prism without holes)
        if dom_lo3 !== nothing && dom_hi3 !== nothing
            tol_z = 0.25 * dx
            top_exposed = (zmax + 0.5 * dx <= dom_hi3[3] + tol_z) && (zmax < dom_hi3[3] - tol_z)
            bot_exposed = isfinite(fl_z_lo) && (zmin > fl_z_lo + tol_z) && (zmin > dom_lo3[3] + tol_z)
            is_floor_slab = !has_holes && path_points === nothing && top_exposed && !bot_exposed &&
                            isfinite(fl_z_lo) && (zmax <= fl_z_lo + dx + tol_z)
            return (; prism, zmin, zmax, segs2, top_exposed, bot_exposed,
                    is_floor_slab, mirror_below_floor = isfinite(fl_z_lo), fl_z_lo)
        else
            return (; prism, zmin, zmax, segs2, top_exposed = !has_holes, bot_exposed = !has_holes,
                    is_floor_slab = false, mirror_below_floor = false, fl_z_lo = NaN)
        end
    end
end

function _reflect_3d_with_cfg(p3::_Vec3, dx::Float64, cfg, surface_shift::Float64)
    shift_dist = surface_shift * dx
    p2 = _Vec2(p3[1], p3[2])

    if cfg.is_floor_slab
        g_z = 2.0 * (cfg.zmax + shift_dist) - p3[3]
        if g_z - p3[3] < shift_dist
            g_z = p3[3] + 2.0 * shift_dist
        end
        return _Vec3(p3[1], p3[2], g_z)
    end

    d_top = cfg.top_exposed ? max(0.0, cfg.zmax - p3[3]) : Inf
    d_bot = cfg.bot_exposed ? max(0.0, p3[3] - cfg.zmin) : Inf
    _, _, d_lat = isempty(cfg.segs2) ? (p2, _Vec2(0.0, 1.0), Inf) :
                  _closest_point_on_segments_2d(p2, cfg.segs2)
    d_min = min(d_lat, d_top, d_bot)

    if isfinite(d_lat) && d_lat <= d_min + 1e-6 * dx
        g2 = _reflect_2d_with_segs(p2, dx, cfg.segs2, surface_shift)
        g_z = p3[3]
        if cfg.top_exposed && d_top <= d_min + 1e-6 * dx
            g_z = 2.0 * (cfg.zmax + shift_dist) - p3[3]
        elseif cfg.bot_exposed && d_bot <= d_min + 1e-6 * dx
            g_z = 2.0 * (cfg.zmin - shift_dist) - p3[3]
        elseif cfg.mirror_below_floor && isfinite(cfg.fl_z_lo) && p3[3] < cfg.fl_z_lo - 0.25 * dx
            g_z = 2.0 * (cfg.fl_z_lo + shift_dist) - p3[3]
        end
        return _Vec3(g2[1], g2[2], g_z)
    elseif isfinite(d_top) && d_top <= d_bot
        g_z = 2.0 * (cfg.zmax + shift_dist) - p3[3]
        if g_z - p3[3] < shift_dist
            g_z = p3[3] + 2.0 * shift_dist
        end
        return _Vec3(p3[1], p3[2], g_z)
    elseif isfinite(d_bot)
        g_z = 2.0 * (cfg.zmin - shift_dist) - p3[3]
        if p3[3] - g_z < shift_dist
            g_z = p3[3] - 2.0 * shift_dist
        end
        return _Vec3(p3[1], p3[2], g_z)
    else
        return _Vec3(p3[1], p3[2], p3[3] + 2.0 * shift_dist)
    end
end

"""
    generate_mdbc_ghosts(geometry, positions, dx; normal_mode = :auto,
                         fluid_geometries = (), domain_bounds = nothing,
                         fluid_bounds = nothing, path_points = nothing,
                         path_closed = false, wall_side = nothing,
                         surface_shift = 0.5) -> (; ghost_points, ghost_normals)

Compute mDBC ghost node positions and normal vectors (`ghost_points .- positions`)
for boundary particles `positions` sampled inside `geometry` at spacing `dx`.

Each particle is mirrored across a virtual fluid–boundary interface offset by
`surface_shift * dx` (default `0.5 * dx`) along the outward normal of the
selected boundary surface(s).

`normal_mode` controls which faces generate normals:
- `:auto` (default): infers wetted faces using `wall_side` (for polylines),
  `fluid_geometries`, and `domain_bounds` / `fluid_bounds`.
- `:both`: uses **all** outward-facing surfaces of the solid (both sides of a
  wall, baffle, hollow ring, obstacle, or floating body), reflecting each
  particle across its nearest face. Requires at least two particle layers across
  a wall so each side has boundary particles mirroring into its adjacent fluid.
- `:inward`: points into the enclosed cavity (hole rings of hollow walls /
  `outline` shapes, or fluid/domain-facing faces of plain solids).
- `:outward`: points away from the exterior perimeter (outer ring of hollow
  walls; all exterior faces of solid polygons/prisms).
- `:left` / `:right`: points strictly to the left (`+left_normal`) or right
  (`-left_normal`) side of a polyline path when `path_points` is supplied, or
  to the `-x` / `+x` faces of a general polygon/prism.
- An explicit non-zero `D`-element direction vector (e.g. `SVector(1.0, 0.0)`
  or `(0.0, 0.0, 1.0)`): selects outward faces aligned with that direction.
"""
function generate_mdbc_ghosts(geometry, positions::AbstractVector, dx::Real;
                              normal_mode = :auto,
                              fluid_geometries = (),
                              domain_bounds = nothing,
                              fluid_bounds = nothing,
                              path_points = nothing,
                              path_closed::Bool = false,
                              wall_side = nothing,
                              surface_shift::Real = 0.5)
    dx_f = lattice_spacing(dx)
    (isfinite(dx_f) && dx_f > 0.0) ||
        throw(ArgumentError("dx must be finite and positive, got $dx"))
    shift_f = Float64(surface_shift)
    (isfinite(shift_f) && shift_f > 0.0) ||
        throw(ArgumentError("surface_shift must be finite and positive, got $surface_shift"))

    D = geometry_dim(geometry)
    mode = _normalize_mdbc_mode(normal_mode, Val(D))
    wall_side_sym = _normalize_wall_side(wall_side)
    n = length(positions)

    if D == 2
        ghost_points  = Vector{_Vec2}(undef, n)
        ghost_normals = Vector{_Vec2}(undef, n)
        n == 0 && return (; ghost_points, ghost_normals)

        dom_lo2 = domain_bounds === nothing ? nothing : _Vec2(Float64(domain_bounds[1][1]), Float64(domain_bounds[1][2]))
        dom_hi2 = domain_bounds === nothing ? nothing : _Vec2(Float64(domain_bounds[2][1]), Float64(domain_bounds[2][2]))
        segs, _, _ = _select_segments_2d(
            geometry, dx_f, mode, fluid_geometries, dom_lo2, dom_hi2,
            path_points, path_closed, wall_side_sym,
        )
        fallback_dir = mode isa _Vec2 ? mode : _Vec2(0.0, 1.0)
        for i in 1:n
            p = _Vec2(Float64(positions[i][1]), Float64(positions[i][2]))
            g = isempty(segs) ? (p + (2.0 * shift_f * dx_f) * fallback_dir) :
                                _reflect_2d_with_segs(p, dx_f, segs, shift_f)
            ghost_points[i] = g
            ghost_normals[i] = g - p
        end
        return (; ghost_points, ghost_normals)
    elseif D == 3
        ghost_points  = Vector{_Vec3}(undef, n)
        ghost_normals = Vector{_Vec3}(undef, n)
        n == 0 && return (; ghost_points, ghost_normals)

        dom_lo3 = domain_bounds === nothing ? nothing :
                  _Vec3(Float64(domain_bounds[1][1]), Float64(domain_bounds[1][2]), Float64(domain_bounds[1][3]))
        dom_hi3 = domain_bounds === nothing ? nothing :
                  _Vec3(Float64(domain_bounds[2][1]), Float64(domain_bounds[2][2]), Float64(domain_bounds[2][3]))
        fl_lo3  = fluid_bounds === nothing ? nothing :
                  _Vec3(Float64(fluid_bounds[1][1]), Float64(fluid_bounds[1][2]), Float64(fluid_bounds[1][3]))

        if geometry isa TriangleSurface
            shift_dist = shift_f * dx_f
            for i in 1:n
                p3 = _Vec3(Float64(positions[i][1]), Float64(positions[i][2]), Float64(positions[i][3]))
                dist, surf = stl_nearest_surface(geometry, p3)
                inside = stl_inside_surface(geometry, p3)
                if dist > 1e-12
                    n_out = inside ? (surf - p3) / dist : (p3 - surf) / dist
                else
                    n_out = _Vec3(0.0, 0.0, 1.0)
                end
                g = inside ? (p3 + 2.0 * (dist + shift_dist) * n_out) : (surf + 2.0 * shift_dist * n_out)
                ghost_points[i] = g
                ghost_normals[i] = g - p3
            end
            return (; ghost_points, ghost_normals)
        end

        parts = _extruded_parts_3d(geometry)
        cfgs = [_prism_3d_config(part, dx_f, mode, fluid_geometries, dom_lo3, dom_hi3, fl_lo3,
                                 path_points, path_closed, wall_side_sym) for part in parts]
        for i in 1:n
            p3 = _Vec3(Float64(positions[i][1]), Float64(positions[i][2]), Float64(positions[i][3]))
            cfg = if length(cfgs) == 1
                cfgs[1]
            else
                best_idx = 1
                best_sd = -Inf
                for (k, c) in enumerate(cfgs)
                    sd = geometry_signed_distance(c.prism, p3)
                    if sd > best_sd
                        best_sd = sd
                        best_idx = k
                    end
                end
                cfgs[best_idx]
            end
            g = _reflect_3d_with_cfg(p3, dx_f, cfg, shift_f)
            ghost_points[i] = g
            ghost_normals[i] = g - p3
        end
        return (; ghost_points, ghost_normals)
    else
        throw(ArgumentError("generate_mdbc_ghosts supports 2D and 3D geometries, got $(D)D"))
    end
end

"""
    generate_mdbc_ghosts(regions, sampled, dx; normal_mode = nothing,
                         surface_shift = 0.5)

Compute mDBC ghost points and normals for every non-`Fluid` region in `sampled`
(as returned by [`sample_particles`](@ref)). Automatically extracts fluid
geometries, domain bounds, and fluid bounds from `regions` and `sampled`.

Each boundary region uses its own `region.normal_mode` unless `normal_mode` is
passed explicitly to override all regions (for example `normal_mode = :both`).
Returns a vector aligned with `sampled` with entries
`(; name, type, ghost_points, ghost_normals)` (empty vectors for `Fluid`
regions).
"""
function generate_mdbc_ghosts(@nospecialize(regions::AbstractVector{<:ParticleRegion}),
                              @nospecialize(sampled::AbstractVector),
                              dx::Real;
                              normal_mode = nothing,
                              surface_shift::Real = 0.5)
    length(regions) == length(sampled) ||
        throw(DimensionMismatch("regions ($(length(regions))) and sampled ($(length(sampled))) must have the same length"))
    isempty(regions) && return NamedTuple[]

    D = geometry_dim(first(regions).geometry)
    fluid_geoms = Any[r.geometry for r in regions if r.type == Fluid]

    dom_lo = fill(Inf, D)
    dom_hi = fill(-Inf, D)
    fl_lo  = fill(Inf, D)
    fl_hi  = fill(-Inf, D)
    has_any = false
    has_fluid = false
    for s in sampled
        for p in s.positions
            has_any = true
            for d in 1:D
                v = Float64(p[d])
                v < dom_lo[d] && (dom_lo[d] = v)
                v > dom_hi[d] && (dom_hi[d] = v)
                if s.type == Fluid
                    has_fluid = true
                    v < fl_lo[d] && (fl_lo[d] = v)
                    v > fl_hi[d] && (fl_hi[d] = v)
                end
            end
        end
    end
    dom_bounds = has_any ? (SVector{D, Float64}(dom_lo...), SVector{D, Float64}(dom_hi...)) : nothing
    fl_bounds  = has_fluid ? (SVector{D, Float64}(fl_lo...), SVector{D, Float64}(fl_hi...)) : dom_bounds

    VecT = SVector{D, Float64}
    out = Vector{NamedTuple{(:name, :type, :ghost_points, :ghost_normals),
                            Tuple{String, ParticleType, Vector{VecT}, Vector{VecT}}}}(undef, length(regions))
    for (i, (reg, s)) in enumerate(zip(regions, sampled))
        if reg.type == Fluid
            out[i] = (; name = reg.name, type = reg.type,
                      ghost_points = VecT[], ghost_normals = VecT[])
        else
            eff_mode = normal_mode === nothing ? reg.normal_mode : normal_mode
            res = generate_mdbc_ghosts(
                reg.geometry, s.positions, dx;
                normal_mode = eff_mode,
                fluid_geometries = fluid_geoms,
                domain_bounds = dom_bounds,
                fluid_bounds = fl_bounds,
                surface_shift = surface_shift,
            )
            out[i] = (; name = reg.name, type = reg.type,
                      ghost_points = res.ghost_points,
                      ghost_normals = res.ghost_normals)
        end
    end
    return out
end

end # module ParticleGenerator