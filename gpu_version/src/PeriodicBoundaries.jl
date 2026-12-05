module PeriodicBoundaries

using StaticArrays

export AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox, wrap_periodic_position,
       periodic_min_span, periodic_inside, shift_periodic_origin, periodic_expansion_flags,
       periodic_image_factor

abstract type AbstractPeriodicBoundary{D, T <: AbstractFloat} end

"""
    PeriodicBoundary{D}(axis; min, max, shift = ntuple(_ -> 0, D))

A single periodic axis in 2D or 3D, with physical interval `[min, max)`.
Crossing `max` translates a particle by `-(max-min)` along `axis` and by
`shift` in the transverse directions; crossing `min` applies the inverse.
For DualSPHysics `XPeriodicIncZ = 0.3` in a 2D x/height simulation, use
`PeriodicBoundary{2}(1; min, max, shift = (0, 0.3))`.

The axial shift must be zero. The interval must exceed twice the kernel
support radius (validated by the solver). For periodicity along all axes
(e.g. a 2D bi-periodic torus), use `PeriodicBox{D}(min, max)`.
Floating bodies wrap together about their center; their diameter plus twice
the support radius must fit inside the interval.
"""
struct PeriodicBoundary{D, T <: AbstractFloat} <: AbstractPeriodicBoundary{D, T}
    axis::Int
    lower::T
    upper::T
    translation::SVector{D, T}

    function PeriodicBoundary{D, T}(axis::Integer; min, max, shift = ntuple(_ -> 0, D)) where {D, T <: AbstractFloat}
        D in (2, 3) || throw(ArgumentError("Periodic boundaries require 2D or 3D"))
        1 <= axis <= D || throw(ArgumentError("Periodic axis must be in 1:$D"))
        lo, hi = T(min), T(max)
        isfinite(lo) && isfinite(hi) && isfinite(hi - lo) && hi > lo ||
            throw(ArgumentError("Periodic min and max must be finite with max > min"))
        length(shift) == D || throw(ArgumentError("Periodic shift must have $D components"))
        delta = SVector{D, T}(shift)
        all(isfinite, delta) && iszero(delta[axis]) ||
            throw(ArgumentError("Periodic shift must be finite and transverse to its axis"))
        translation = setindex(delta, -(hi - lo), axis)
        new{D, T}(Int(axis), lo, hi, translation)
    end
end

"""
    PeriodicBox{D}(min, max)

An orthogonal periodic box (torus) in 2D or 3D, periodic along every axis `d in 1:D`
on `[min[d], max[d])`. Each axis span must exceed twice the kernel support radius.
Supported on GPU via dense periodic images (`GPUPeriodicImages = true`, `NoMDBC`).
"""
struct PeriodicBox{D, T <: AbstractFloat} <: AbstractPeriodicBoundary{D, T}
    lower::SVector{D, T}
    upper::SVector{D, T}
    lengths::SVector{D, T}

    function PeriodicBox{D, T}(min, max) where {D, T <: AbstractFloat}
        D in (2, 3) || throw(ArgumentError("PeriodicBox requires 2D or 3D"))
        length(min) == D && length(max) == D ||
            throw(ArgumentError("PeriodicBox min and max must each have $D components"))
        lo = SVector{D, T}(min)
        hi = SVector{D, T}(max)
        len = hi - lo
        all(isfinite, lo) && all(isfinite, hi) && all(isfinite, len) && all(>(zero(T)), len) ||
            throw(ArgumentError("PeriodicBox min and max must be finite with max > min along every axis"))
        new{D, T}(lo, hi, len)
    end
end

PeriodicBoundary{D}(axis::Integer; kwargs...) where {D} = PeriodicBoundary{D, Float64}(axis; kwargs...)
PeriodicBox{D}(min, max) where {D} = PeriodicBox{D, Float64}(min, max)
Base.convert(::Type{PeriodicBoundary{D, T}}, p::PeriodicBoundary{D}) where {D, T} =
    PeriodicBoundary{D, T}(p.axis; min = p.lower, max = p.upper,
        shift = setindex(SVector{D, T}(p.translation), zero(T), p.axis))
Base.convert(::Type{PeriodicBox{D, T}}, p::PeriodicBox{D}) where {D, T} =
    PeriodicBox{D, T}(p.lower, p.upper)
Base.convert(::Type{AbstractPeriodicBoundary{D, T}}, p::PeriodicBoundary{D}) where {D, T} =
    convert(PeriodicBoundary{D, T}, p)
Base.convert(::Type{AbstractPeriodicBoundary{D, T}}, p::PeriodicBox{D}) where {D, T} =
    convert(PeriodicBox{D, T}, p)

@inline periodic_min_span(p::PeriodicBoundary) = p.upper - p.lower
@inline periodic_min_span(p::PeriodicBox) = minimum(p.lengths)
@inline periodic_inside(x, p::PeriodicBoundary) = p.lower <= x[p.axis] < p.upper
@inline periodic_inside(x, p::PeriodicBox{D}) where {D} = all(d -> p.lower[d] <= x[d] < p.upper[d], 1:D)
@inline shift_periodic_origin(p::PeriodicBoundary{D}, origin) where {D} =
    PeriodicBoundary{D}(p.axis; min = p.lower - origin[p.axis], max = p.upper - origin[p.axis],
        shift = setindex(SVector{D, Float64}(p.translation), 0.0, p.axis))
@inline shift_periodic_origin(p::PeriodicBox{D}, origin) where {D} =
    PeriodicBox{D}(Tuple(SVector{D, Float64}(p.lower) - SVector{D, Float64}(origin)),
                   Tuple(SVector{D, Float64}(p.upper) - SVector{D, Float64}(origin)))
@inline periodic_expansion_flags(::Nothing, expansion) = expansion
@inline periodic_expansion_flags(p::PeriodicBoundary{D}, expansion) where {D} =
    ntuple(d -> d == p.axis ? (true, true) : expansion[d], D)
@inline periodic_expansion_flags(::PeriodicBox{D}, expansion) where {D} =
    ntuple(_ -> (true, true), D)
@inline periodic_image_factor(::Nothing) = 2
@inline periodic_image_factor(::PeriodicBoundary) = 2
@inline periodic_image_factor(::PeriodicBox{D}) where {D} = 1 << D

@inline wrap_periodic_position(x, ::Nothing) = x
@inline function wrap_periodic_position(x::SVector{D, T}, p::PeriodicBoundary{D}) where {D, T}
    value = x[p.axis]
    isfinite(value) || return x # the grid's normal nonfinite validation reports this
    lo, hi = T(p.lower), T(p.upper)
    lo <= value < hi && return x
    length = hi - lo
    crossings = floor((value - lo) / length)
    result = x + crossings * SVector{D, T}(p.translation)
    # mod avoids a rounded subtraction leaving an exact upper-endpoint value.
    axial = lo + mod(value - lo, length)
    return setindex(result, axial < hi ? axial : prevfloat(hi), p.axis)
end

@inline function wrap_periodic_position(x::SVector{D, T}, p::PeriodicBox{D}) where {D, T}
    return SVector{D, T}(ntuple(Val(D)) do d
        value = x[d]
        isfinite(value) || return value
        lo, hi = T(p.lower[d]), T(p.upper[d])
        lo <= value < hi && return value
        axial = lo + mod(value - lo, hi - lo)
        axial < hi ? axial : prevfloat(hi)
    end)
end

end
