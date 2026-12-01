# L2 Cache Persistence / Access Policy Window helpers (CUDA Compute Capability >= 8.0).
#
# Uses the CUDA Driver API (`cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ...)`,
# `cuStreamSetAttribute(..., CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, ...)`,
# `cuCtxResetPersistingL2Cache()`) to attach `CUaccessPolicyWindow` hints to
# interaction and mDBC kernel launches — including CUDA Graph kernel nodes captured
# via `CUDA.capture` on both primary and secondary streams.

module GPUL2Policy

using CUDA
const CC = CUDA.CUDACore

export L2AccessPolicy, L2Capabilities, l2_persistence_capabilities,
       is_l2_policy_active, resolve_l2_window, set_stream_access_policy!,
       reset_stream_access_policy!, with_l2_window,
       activate_l2_set_aside!, restore_l2_set_aside!, reset_persisting_l2!

const VALID_L2_TARGETS = (:none, :pairs, :vel_rho, :cell_start, :outputs_streaming)

"""
    L2AccessPolicy(; target = :none, hit_ratio = 0.0, miss_streaming = false,
                     set_aside_fraction = 1.0, apply_mdbc = true, reset_on_rebuild = false)

Configuration for CUDA L2 cache persistence / access policy windows on compute
capability >= 8.0 devices.

- `target`:
  - `:none`: disabled (default; zero driver calls).
  - `:pairs`: mark the active pair-position array (`PosCells`, `Pos4`, or `Position`) as
    `CU_ACCESS_PROPERTY_PERSISTING`.
  - `:vel_rho`: mark the active `VelRho` (or `Velocity`) array as `CU_ACCESS_PROPERTY_PERSISTING`.
  - `:cell_start`: mark `CellStart` (unified fluid+wall prefix sums) as `CU_ACCESS_PROPERTY_PERSISTING`.
  - `:outputs_streaming`: mark write-only interaction outputs (`AccRate` or `Acceleration`) as
    `CU_ACCESS_PROPERTY_STREAMING` with `missProp = CU_ACCESS_PROPERTY_NORMAL` (uses 0 set-aside bytes).
- `hit_ratio`: `0.0` selects `min(1.0, set_aside_bytes / window_bytes)` automatically (CUDA Best Practices
  §10.2.2); positive values in `(0, 1]` override the window hit ratio explicitly.
- `miss_streaming`: when `true` on persisting targets, sets `missProp = CU_ACCESS_PROPERTY_STREAMING`
  so accesses outside the pinned window (including write-only outputs) bypass L2 retention.
- `set_aside_fraction`: fraction in `[0, 1]` of `DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`
  reserved via `CU_LIMIT_PERSISTING_L2_CACHE_SIZE` for persisting targets.
- `apply_mdbc`: also attach the window to mDBC / Updated-mDBC kernels when `target` is a read buffer.
- `reset_on_rebuild`: call `cuCtxResetPersistingL2Cache()` after cell-list rebuilds when buffers swap.
"""
struct L2AccessPolicy
    target::Symbol
    hit_ratio::Float32
    miss_streaming::Bool
    set_aside_fraction::Float32
    apply_mdbc::Bool
    reset_on_rebuild::Bool
    fluid_prefix_only::Bool
    function L2AccessPolicy(; target::Symbol = :none,
                            hit_ratio::Real = 0.0,
                            miss_streaming::Bool = false,
                            set_aside_fraction::Real = 1.0,
                            apply_mdbc::Bool = true,
                            reset_on_rebuild::Bool = false,
                            fluid_prefix_only::Bool = false)
        target in VALID_L2_TARGETS ||
            throw(ArgumentError("L2AccessPolicy target must be one of $VALID_L2_TARGETS, got :$target"))
        hr = Float32(hit_ratio)
        (isfinite(hr) && 0.0f0 <= hr <= 1.0f0) ||
            throw(ArgumentError("L2AccessPolicy hit_ratio must lie in [0, 1], got $hit_ratio"))
        sf = Float32(set_aside_fraction)
        (isfinite(sf) && 0.0f0 <= sf <= 1.0f0) ||
            throw(ArgumentError("L2AccessPolicy set_aside_fraction must lie in [0, 1], got $set_aside_fraction"))
        return new(target, hr, miss_streaming, sf, apply_mdbc, reset_on_rebuild, fluid_prefix_only)
    end
end

struct L2Capabilities
    supported::Bool
    l2_bytes::Int
    max_persist_bytes::Int
    max_window_bytes::Int
end

function l2_persistence_capabilities(dev::CuDevice = CUDA.device())
    cc = CUDA.capability(dev)
    l2 = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_L2_CACHE_SIZE))
    if cc < v"8.0"
        return L2Capabilities(false, l2, 0, 0)
    end
    max_persist = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE))
    max_window = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE))
    return L2Capabilities(max_persist > 0 && max_window > 0, l2, max_persist, max_window)
end

struct ActiveL2Policy
    policy::L2AccessPolicy
    set_aside_bytes::Int
    max_window_bytes::Int
end

@inline is_l2_policy_active(::Nothing) = false
@inline is_l2_policy_active(p::L2AccessPolicy) = p.target !== :none
@inline is_l2_policy_active(p::ActiveL2Policy) = p.policy.target !== :none

@inline function pack_access_policy(win::CC.CUaccessPolicyWindow)
    ref = Ref{CC.CUstreamAttrValue}()
    GC.@preserve ref begin
        ptr = Ptr{UInt8}(Base.unsafe_convert(Ptr{CC.CUstreamAttrValue}, ref))
        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), ptr, 0, Csize_t(sizeof(CC.CUstreamAttrValue)))
        unsafe_store!(Ptr{CC.CUaccessPolicyWindow}(ptr), win)
    end
    return ref[]
end

const RESET_ACCESS_WINDOW = CC.CUaccessPolicyWindow(
    C_NULL, UInt64(0), 0.0f0, CC.CU_ACCESS_PROPERTY_NORMAL, CC.CU_ACCESS_PROPERTY_NORMAL)

@inline function set_stream_access_policy!(stream::CuStream, win::CC.CUaccessPolicyWindow)
    val = Ref(pack_access_policy(win))
    CC.cuStreamSetAttribute(stream, CC.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, val)
    return nothing
end

@inline function reset_stream_access_policy!(stream::CuStream)
    val = Ref(pack_access_policy(RESET_ACCESS_WINDOW))
    CC.cuStreamSetAttribute(stream, CC.CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, val)
    return nothing
end

@inline function with_l2_window(f::F, stream::CuStream, win::Union{Nothing, CC.CUaccessPolicyWindow}) where {F}
    win === nothing && return f()
    set_stream_access_policy!(stream, win)
    try
        return f()
    finally
        reset_stream_access_policy!(stream)
    end
end

@inline function raw_device_span(a::CuArray; prefix_len::Union{Nothing, Int} = nothing)
    isempty(a) && return (C_NULL, UInt64(0))
    n = prefix_len === nothing ? length(a) : min(length(a), max(0, prefix_len))
    n == 0 && return (C_NULL, UInt64(0))
    return (Ptr{Cvoid}(UInt(pointer(a))), UInt64(sizeof(eltype(a)) * n))
end
@inline function raw_device_span(a::SubArray{T, N, <:CuArray}; prefix_len::Union{Nothing, Int} = nothing) where {T, N}
    isempty(a) && return (C_NULL, UInt64(0))
    n = prefix_len === nothing ? length(a) : min(length(a), max(0, prefix_len))
    n == 0 && return (C_NULL, UInt64(0))
    return (Ptr{Cvoid}(UInt(pointer(a))), UInt64(sizeof(T) * n))
end
@inline raw_device_span(::Nothing; prefix_len::Union{Nothing, Int} = nothing) = (C_NULL, UInt64(0))
@inline function raw_device_span(a; prefix_len::Union{Nothing, Int} = nothing)
    if hasproperty(a, :pos_cells)
        return raw_device_span(getproperty(a, :pos_cells); prefix_len)
    elseif hasproperty(a, :position)
        return raw_device_span(getproperty(a, :position); prefix_len)
    elseif a isa AbstractArray
        p = parent(a)
        p === a && return (C_NULL, UInt64(0))
        return raw_device_span(p; prefix_len)
    end
    return (C_NULL, UInt64(0))
end

function resolve_l2_window(::Nothing, Pairs, Velocity, vel_rho, CellStart, Acceleration, dρdtI;
                           mdbc::Bool = false, n_fluid::Union{Nothing, Int} = nothing)
    return nothing
end

function resolve_l2_window(active::ActiveL2Policy, Pairs, Velocity, vel_rho, CellStart, Acceleration, dρdtI;
                           mdbc::Bool = false, n_fluid::Union{Nothing, Int} = nothing)
    p = active.policy
    p.target === :none && return nothing
    mdbc && (!p.apply_mdbc || p.target === :outputs_streaming) && return nothing

    prefix_len = p.fluid_prefix_only ? n_fluid : nothing
    base_ptr, raw_bytes = if p.target === :pairs
        raw_device_span(Pairs; prefix_len)
    elseif p.target === :vel_rho
        vel_rho !== nothing ? raw_device_span(vel_rho; prefix_len) : raw_device_span(Velocity; prefix_len)
    elseif p.target === :cell_start
        raw_device_span(CellStart)
    elseif p.target === :outputs_streaming
        raw_device_span(Acceleration)
    else
        (C_NULL, UInt64(0))
    end

    (base_ptr == C_NULL || raw_bytes == UInt64(0)) && return nothing
    num_bytes = min(raw_bytes, UInt64(active.max_window_bytes))
    num_bytes == UInt64(0) && return nothing

    if p.target === :outputs_streaming
        hr = p.hit_ratio > 0.0f0 ? p.hit_ratio : 1.0f0
        return CC.CUaccessPolicyWindow(base_ptr, num_bytes, hr,
            CC.CU_ACCESS_PROPERTY_STREAMING, CC.CU_ACCESS_PROPERTY_NORMAL)
    end

    active.set_aside_bytes <= 0 && return nothing
    hr = if p.hit_ratio > 0.0f0
        p.hit_ratio
    else
        clamp(Float32(active.set_aside_bytes) / Float32(num_bytes), 0.01f0, 1.0f0)
    end
    miss_prop = p.miss_streaming ? CC.CU_ACCESS_PROPERTY_STREAMING : CC.CU_ACCESS_PROPERTY_NORMAL
    return CC.CUaccessPolicyWindow(base_ptr, num_bytes, hr,
        CC.CU_ACCESS_PROPERTY_PERSISTING, miss_prop)
end

function activate_l2_set_aside!(policy::Union{Nothing, L2AccessPolicy})
    (policy === nothing || policy.target === :none) && return (nothing, nothing)
    caps = l2_persistence_capabilities()
    caps.supported || return (nothing, nothing)

    if policy.target === :outputs_streaming
        # Streaming-only policy needs no L2 persisting set-aside reservation.
        return (ActiveL2Policy(policy, 0, caps.max_window_bytes), nothing)
    end

    prev = Ref{Csize_t}(0)
    CC.cuCtxGetLimit(prev, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
    desired = clamp(round(Int, Float64(caps.max_persist_bytes) * Float64(policy.set_aside_fraction)),
                    0, caps.max_persist_bytes)
    CC.cuCtxSetLimit(CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, Csize_t(desired))
    return (ActiveL2Policy(policy, desired, caps.max_window_bytes), prev[])
end

function restore_l2_set_aside!(saved_limit::Union{Nothing, Csize_t})
    saved_limit === nothing && return nothing
    CUDA.synchronize()
    CC.cuCtxResetPersistingL2Cache()
    CC.cuCtxSetLimit(CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, saved_limit)
    return nothing
end

function reset_persisting_l2!(active::Union{Nothing, ActiveL2Policy})
    active === nothing && return nothing
    active.policy.reset_on_rebuild || return nothing
    active.set_aside_bytes > 0 || return nothing
    CC.cuCtxResetPersistingL2Cache()
    return nothing
end

end # module GPUL2Policy
