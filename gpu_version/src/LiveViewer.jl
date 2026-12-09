module LiveViewerModule

using Sockets
using SHA
using Base64
using Printf
using Dates
using StaticArrays
using CUDA
using StructArrays: StructArray

using ..SimulationGeometry: ParticleType, Fluid, Fixed, Moving, Floating, Frozen, SPHGeometry
using ..SimulationMetaDataConfiguration: SimulationMetaData, ClonedPressureBoundary, position_float_type, host_position_float_type
using ..SimulationConstantsConfiguration: SimulationConstants
using ..SPHKernels: SPHKernelInstance
using ..SimulationLoggerConfiguration: gpu_memory_bytes
using ..GPUCellGrid: decode_occupied_cells!, gpu_occupied_cells_valid, occupied_cells_host
using ..DampingZones: DampingZone, DampingBox, DampingCylinder, UniformFlowZone
using ..PeriodicBoundaries: PeriodicBoundary, PeriodicBox

export LiveViewer, start_live_viewer!, stop_live_viewer!, live_viewer_url, live_viewer_stats

# ------------------------------------------------------------------------------
# Binary wire protocol constants (little-endian, 16-byte aligned for WebGPU)
# ------------------------------------------------------------------------------
const WS_MAGIC_GUID       = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
const SPHV_MAGIC          = UInt32(0x53504856) # "SPHV" in LE
const SPHV_VERSION        = UInt16(1)
const SPHV_HEADER_BYTES   = 96
const WS_MAX_HEADER_BYTES = 10 # 2 + 8 bytes for 64-bit payload length
const MAX_GRID_CELLS_LIVE = 60_000

const FIELD_VELOCITY      = UInt32(1) << 0
const FIELD_DENSITY       = UInt32(1) << 1
const FIELD_TYPE          = UInt32(1) << 2
const FIELD_GROUP_MARKER  = UInt32(1) << 3
const FIELD_GRID_CELLS    = UInt32(1) << 4
const FIELD_CLONED_WALL_P = UInt32(1) << 5

const FRAME_FLAG_FINAL    = UInt32(1) << 0
const FRAME_FLAG_INITIAL  = UInt32(1) << 1

const WEB_ROOT = normpath(joinpath(@__DIR__, "..", "web"))

# Exact 32-byte particle record matching WGSL `struct Particle` (16-byte aligned).
struct LiveParticleRecord
    px::Float32
    py::Float32
    pz::Float32
    rho::Float32
    vx::Float32
    vy::Float32
    vz::Float32
    meta::UInt32 # bits 0..7 = ParticleType, bits 8..23 = GroupMarker, bits 24..31 = flags
end

# Exact 16-byte cell center record matching WGSL `vec4<f32>`.
struct LiveGridCellRecord
    cx::Float32
    cy::Float32
    cz::Float32
    pad::Float32
end

@assert sizeof(LiveParticleRecord) == 32
@assert sizeof(LiveGridCellRecord) == 16

# ------------------------------------------------------------------------------
# Lightweight zero-dependency JSON encoder & minimal control-message parser
# ------------------------------------------------------------------------------
function _json_escape(io::IO, s::AbstractString)
    write(io, '"')
    for c in s
        if c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        elseif codepoint(c) < 0x20
            @printf(io, "\\u%04x", UInt32(codepoint(c)))
        else
            write(io, c)
        end
    end
    write(io, '"')
    return nothing
end

function _write_json(io::IO, x::Nothing)
    write(io, "null")
end
function _write_json(io::IO, x::Bool)
    write(io, x ? "true" : "false")
end
function _write_json(io::IO, x::Integer)
    print(io, x)
end
function _write_json(io::IO, x::AbstractFloat)
    if isfinite(x)
        print(io, x)
    else
        write(io, "null")
    end
end
function _write_json(io::IO, x::AbstractString)
    _json_escape(io, x)
end
function _write_json(io::IO, x::Symbol)
    _json_escape(io, String(x))
end
function _write_json(io::IO, x::Enum)
    _json_escape(io, string(x))
end
function _write_json(io::IO, x::Union{AbstractVector, Tuple})
    write(io, '[')
    first_item = true
    for item in x
        first_item || write(io, ',')
        first_item = false
        _write_json(io, item)
    end
    write(io, ']')
end
function _write_json(io::IO, x::NamedTuple)
    write(io, '{')
    first_item = true
    for (k, v) in pairs(x)
        first_item || write(io, ',')
        first_item = false
        _json_escape(io, String(k))
        write(io, ':')
        _write_json(io, v)
    end
    write(io, '}')
end
function _write_json(io::IO, x::AbstractDict)
    write(io, '{')
    first_item = true
    for (k, v) in x
        first_item || write(io, ',')
        first_item = false
        _json_escape(io, string(k))
        write(io, ':')
        _write_json(io, v)
    end
    write(io, '}')
end
function _write_json(io::IO, x)
    _json_escape(io, string(x))
end

function to_json(x)::String
    io = IOBuffer()
    _write_json(io, x)
    return String(take!(io))
end

# Extract simple flat fields from small client JSON control messages without a
# full JSON parser dependency.
function _json_extract_string(msg::AbstractString, key::AbstractString)
    m = match(Regex("\"" * key * "\"\\s*:\\s*\"([^\"]*)\""), msg)
    return m === nothing ? nothing : String(m.captures[1])
end

function _json_extract_bool(msg::AbstractString, key::AbstractString)
    m = match(Regex("\"" * key * "\"\\s*:\\s*(true|false)"), msg)
    return m === nothing ? nothing : (m.captures[1] == "true")
end

function _json_extract_number(msg::AbstractString, key::AbstractString)
    m = match(Regex("\"" * key * "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)"), msg)
    return m === nothing ? nothing : tryparse(Float64, m.captures[1])
end

# ------------------------------------------------------------------------------
# Triple-buffered binary frame slot (pre-allocated, zero per-frame allocations)
# ------------------------------------------------------------------------------
mutable struct LiveFrameSlot
    buf::Vector{UInt8}
    ws_start::Int
    ws_end::Int
    frame_index::Int
    sim_time::Float64
    particle_count::Int
    grid_cell_count::Int
    flags::UInt32
end

LiveFrameSlot() = LiveFrameSlot(UInt8[], 1, 0, 0, 0.0, 0, 0, UInt32(0))

function _ensure_slot_capacity!(slot::LiveFrameSlot, payload_bytes::Int)
    needed = WS_MAX_HEADER_BYTES + payload_bytes
    if length(slot.buf) < needed
        resize!(slot.buf, needed)
    end
    return slot.buf
end

# Write RFC 6455 unmasked WebSocket frame header directly in front of payload
# starting at byte index `WS_MAX_HEADER_BYTES + 1`.
@inline function _finalize_ws_binary_frame!(slot::LiveFrameSlot, payload_bytes::Int)
    buf = slot.buf
    if payload_bytes < 126
        start_idx = WS_MAX_HEADER_BYTES - 1
        @inbounds buf[start_idx] = 0x82 # FIN + binary opcode 0x2
        @inbounds buf[start_idx + 1] = UInt8(payload_bytes)
    elseif payload_bytes <= 0xffff
        start_idx = WS_MAX_HEADER_BYTES - 3
        @inbounds buf[start_idx] = 0x82
        @inbounds buf[start_idx + 1] = 0x7e
        @inbounds buf[start_idx + 2] = UInt8((payload_bytes >> 8) & 0xff)
        @inbounds buf[start_idx + 3] = UInt8(payload_bytes & 0xff)
    else
        start_idx = 1
        len64 = UInt64(payload_bytes)
        @inbounds buf[1] = 0x82
        @inbounds buf[2] = 0x7f
        @inbounds buf[3] = UInt8((len64 >> 56) & 0xff)
        @inbounds buf[4] = UInt8((len64 >> 48) & 0xff)
        @inbounds buf[5] = UInt8((len64 >> 40) & 0xff)
        @inbounds buf[6] = UInt8((len64 >> 32) & 0xff)
        @inbounds buf[7] = UInt8((len64 >> 24) & 0xff)
        @inbounds buf[8] = UInt8((len64 >> 16) & 0xff)
        @inbounds buf[9] = UInt8((len64 >> 8) & 0xff)
        @inbounds buf[10] = UInt8(len64 & 0xff)
    end
    slot.ws_start = start_idx
    slot.ws_end = WS_MAX_HEADER_BYTES + payload_bytes
    return nothing
end

function _encode_ws_frame(opcode::UInt8, payload::AbstractVector{UInt8})::Vector{UInt8}
    n = length(payload)
    hdr_len = n < 126 ? 2 : (n <= 0xffff ? 4 : 10)
    out = Vector{UInt8}(undef, hdr_len + n)
    out[1] = 0x80 | (opcode & 0x0f)
    if n < 126
        out[2] = UInt8(n)
    elseif n <= 0xffff
        out[2] = 0x7e
        out[3] = UInt8((n >> 8) & 0xff)
        out[4] = UInt8(n & 0xff)
    else
        len64 = UInt64(n)
        out[2] = 0x7f
        for k in 0:7
            out[3 + k] = UInt8((len64 >> (56 - 8 * k)) & 0xff)
        end
    end
    n > 0 && copyto!(out, hdr_len + 1, payload, 1, n)
    return out
end

_encode_ws_text(s::String) = _encode_ws_frame(0x01, Vector{UInt8}(codeunits(s)))

# ------------------------------------------------------------------------------
# Connected browser client state
# ------------------------------------------------------------------------------
mutable struct LiveClient
    id::Int
    sock::TCPSocket
    write_lock::ReentrantLock
    paused::Bool
    send_grid::Bool
    max_fps::Float64
    max_particles::Int
    alive::Bool
    last_sent_ns::UInt64
end

struct _ViewerTaskRunner
    f::Any
end
(r::_ViewerTaskRunner)() = r.f()

function _spawn_viewer_task(@nospecialize(f))
    runner = _ViewerTaskRunner(f)
    here = Threads.threadpool()
    if here === :interactive && Threads.nthreads(:default) >= 1
        return Threads.@spawn :default runner()
    elseif here === :default && Threads.nthreads(:interactive) >= 1
        return Threads.@spawn :interactive runner()
    else
        return Threads.@spawn runner()
    end
end

# ------------------------------------------------------------------------------
# Main LiveViewer server & wait-free publisher handle
# ------------------------------------------------------------------------------
"""
    LiveViewer(; host = "127.0.0.1", port = 8088, max_fps = 20.0,
                 max_particles = 0, open_browser = true, keep_alive = true,
                 auto_start = true, title = nothing)

Non-blocking WebGPU live visualization server for `SPHExampleGPU`. Pass a
`LiveViewer` instance to `RunSimulation(...; SimLiveViewer = viewer)` to stream
particle states, optional occupied cell grids, floating-body states, and solver
metadata to a browser over WebSockets without stalling the CUDA simulation.

# Performance & zero-slowdown design
- Reuses frames already downloaded by the solver's asynchronous output pipeline
  (no extra CUDA kernels, no extra device synchronization, no extra PCIe reads).
- Wait-free, pre-allocated triple-buffered mailbox: if the browser or network
  falls behind, intermediate frames are silently dropped rather than applying
  backpressure to the solver or HDF5 writer.
- Zero work when no browser is connected (single atomic counter check).
- WebGPU frontend renders on demand (zero idle GPU work) and defaults to
  `powerPreference = "low-power"` so dual-GPU laptops keep the discrete NVIDIA
  GPU dedicated to CUDA.

# Keywords
- `host`: Bind address (default `"127.0.0.1"`).
- `port`: TCP port (default `8088`; pass `0` to let the OS choose a free port).
- `max_fps`: Maximum binary particle frames pushed per second (default `20.0`).
- `max_particles`: Optional particle preview cap (`0` sends all particles; a
  positive integer applies deterministic uniform striding).
- `open_browser`: Launch the system default browser on startup (default `true`).
- `keep_alive`: Keep the server running after `RunSimulation` returns so you
  can continue orbiting/scrubbing the finished run or reuse the same tab for
  subsequent runs (default `true`). Close manually with `close(viewer)`.
- `auto_start`: Start listening immediately in the constructor (default `true`).
- `title`: Optional custom title displayed in the browser header.
"""
mutable struct LiveViewer
    host::String
    requested_port::Int
    actual_port::Int
    default_max_fps::Float64
    default_max_particles::Int
    open_browser::Bool
    keep_alive::Bool
    title::Union{Nothing, String}
    web_root::String

    # Server lifecycle
    server::Union{Nothing, Sockets.TCPServer}
    accept_task::Union{Nothing, Task}
    broadcast_task::Union{Nothing, Task}
    running::Threads.Atomic{Bool}
    browser_opened::Bool
    started_ns::UInt64

    # Connected WebSocket clients
    clients_lock::ReentrantLock
    clients::Vector{LiveClient}
    next_client_id::Int
    client_count::Threads.Atomic{Int}
    active_client_count::Threads.Atomic{Int}
    grid_client_count::Threads.Atomic{Int}
    effective_min_interval_ns::Threads.Atomic{UInt64}
    effective_max_particles::Threads.Atomic{Int}

    # Wait-free triple-buffered binary frame mailbox
    mailbox_lock::Threads.SpinLock
    consumer_lock::ReentrantLock # protects slots[consumer_idx] between broadcaster and late-join handshake
    slots::NTuple{3, LiveFrameSlot}
    producer_idx::Int
    ready_idx::Int
    consumer_idx::Int
    published_seq::Int
    ready_seq::Int
    sent_seq::Int
    last_frame_ns::Threads.Atomic{UInt64}
    last_telemetry_ns::Threads.Atomic{UInt64}

    # Text message mailbox (latest telemetry + ordered lifecycle messages)
    msg_lock::ReentrantLock
    sim_status::String
    cached_init_json::Union{Nothing, String}
    cached_telemetry_json::Union{Nothing, String}
    cached_end_json::Union{Nothing, String}
    pending_text_msgs::Vector{String}
    pending_telemetry::Union{Nothing, String}

    # Wakeup signaling for broadcaster task (non-blocking)
    wake_pending::Threads.Atomic{Bool}
    wake_channel::Channel{Nothing}

    # Pre-allocated grid decode scratch (used only on collector when grid streaming enabled)
    grid_scratch_2d::Vector{CartesianIndex{2}}
    grid_scratch_3d::Vector{CartesianIndex{3}}
    grid_seen_2d::Set{CartesianIndex{2}}
    grid_seen_3d::Set{CartesianIndex{3}}

    # Diagnostics & counters
    frames_published::Threads.Atomic{Int}
    frames_broadcast::Threads.Atomic{Int}
    frames_dropped::Threads.Atomic{Int}
    telemetry_sent::Threads.Atomic{Int}
    bytes_sent::Threads.Atomic{Int64}
    cloned_pressure_boundary::Bool
    sim_dimensions::Int
    sim_cell_edge::Float32
    sim_initial_time::Float64
    sim_end_time::Float64
    sim_particle_count::Int
    sim_start_ns::UInt64
    last_step_iteration::Int
    last_step_wall_ns::UInt64
end

function LiveViewer(;
    host::AbstractString = "127.0.0.1",
    port::Integer = 8088,
    max_fps::Real = 20.0,
    max_particles::Integer = 0,
    open_browser::Bool = true,
    keep_alive::Bool = true,
    auto_start::Bool = true,
    title::Union{Nothing, AbstractString} = nothing,
    web_root::AbstractString = WEB_ROOT,
)
    port >= 0 || throw(ArgumentError("port must be nonnegative, got $port"))
    fps = Float64(max_fps)
    (isfinite(fps) && fps > 0.0) || throw(ArgumentError("max_fps must be finite and positive, got $max_fps"))
    max_particles >= 0 || throw(ArgumentError("max_particles must be nonnegative, got $max_particles"))
    min_ns = UInt64(max(1, round(Int64, 1e9 / fps)))

    viewer = LiveViewer(
        String(host), Int(port), 0, fps, Int(max_particles), open_browser, keep_alive,
        title === nothing ? nothing : String(title), String(web_root),
        nothing, nothing, nothing, Threads.Atomic{Bool}(false), false, time_ns(),
        ReentrantLock(), LiveClient[], 1,
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
        Threads.Atomic{UInt64}(min_ns), Threads.Atomic{Int}(Int(max_particles)),
        Threads.SpinLock(), ReentrantLock(),
        (LiveFrameSlot(), LiveFrameSlot(), LiveFrameSlot()),
        1, 2, 3, 0, 0, 0,
        Threads.Atomic{UInt64}(0), Threads.Atomic{UInt64}(0),
        ReentrantLock(), "idle", nothing, nothing, nothing, String[], nothing,
        Threads.Atomic{Bool}(false), Channel{Nothing}(1),
        CartesianIndex{2}[], CartesianIndex{3}[],
        Set{CartesianIndex{2}}(), Set{CartesianIndex{3}}(),
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0), Threads.Atomic{Int64}(0),
        false, 3, 0.0f0, 0.0, 0.0, 0, time_ns(), 0, time_ns(),
    )
    auto_start && start_live_viewer!(viewer)
    return viewer
end

Base.isopen(v::LiveViewer) = v.running[]
Base.close(v::LiveViewer) = stop_live_viewer!(v)

function live_viewer_url(v::LiveViewer)::String
    p = v.actual_port > 0 ? v.actual_port : v.requested_port
    h = v.host == "0.0.0.0" ? "127.0.0.1" : v.host
    return "http://$(h):$(p)/"
end

function live_viewer_stats(v::LiveViewer)
    return (;
        running = v.running[],
        url = live_viewer_url(v),
        port = v.actual_port,
        status = v.sim_status,
        connected_clients = v.client_count[],
        active_clients = v.active_client_count[],
        frames_published = v.frames_published[],
        frames_broadcast = v.frames_broadcast[],
        frames_dropped = v.frames_dropped[],
        telemetry_sent = v.telemetry_sent[],
        bytes_sent = v.bytes_sent[],
    )
end

function Base.show(io::IO, v::LiveViewer)
    state = v.running[] ? "running at $(live_viewer_url(v))" : "stopped"
    print(io, "LiveViewer(", state, ", clients=", v.client_count[], ", status=", v.sim_status, ")")
end

@inline function _wake_broadcaster!(v::LiveViewer)
    if !Threads.atomic_cas!(v.wake_pending, false, true)
        try
            isopen(v.wake_channel) && put!(v.wake_channel, nothing)
        catch
        end
    end
    return nothing
end

function _recompute_client_preferences!(v::LiveViewer)
    # Caller must hold v.clients_lock
    n_total = 0
    n_active = 0
    n_grid = 0
    best_fps = 0.0
    max_p = -1 # -1 unset, 0 unlimited, >0 highest requested cap
    for c in v.clients
        c.alive || continue
        n_total += 1
        if !c.paused
            n_active += 1
            best_fps = max(best_fps, c.max_fps)
            c.send_grid && (n_grid += 1)
            if c.max_particles == 0
                max_p = 0
            elseif max_p != 0
                max_p = max(max_p, c.max_particles)
            end
        end
    end
    v.client_count[] = n_total
    v.active_client_count[] = n_active
    v.grid_client_count[] = n_grid
    eff_fps = best_fps > 0.0 ? best_fps : v.default_max_fps
    v.effective_min_interval_ns[] = UInt64(max(1, round(Int64, 1e9 / eff_fps)))
    v.effective_max_particles[] = max_p < 0 ? v.default_max_particles : max_p
    return nothing
end

function _open_browser_url(url::String)
    try
        if Sys.iswindows()
            run(`cmd /c start "" $(url)`; wait = false)
        elseif Sys.isapple()
            run(`open $(url)`; wait = false)
        else
            cmd = Sys.which("xdg-open")
            cmd === nothing || run(`$(cmd) $(url)`; wait = false)
        end
    catch e
        @warn "LiveViewer could not launch browser automatically; open $(url) manually." exception = e
    end
    return nothing
end

function start_live_viewer!(v::LiveViewer)
    v.running[] && return v
    addr = Sockets.getaddrinfo(v.host)
    server = Sockets.listen(addr, v.requested_port)
    _, actual_port = Sockets.getsockname(server)
    v.server = server
    v.actual_port = Int(actual_port)
    v.started_ns = time_ns()
    if !isopen(v.wake_channel)
        v.wake_channel = Channel{Nothing}(1)
    end
    v.wake_pending[] = false
    v.running[] = true
    v.broadcast_task = _spawn_viewer_task(() -> _broadcaster_loop!(v))
    v.accept_task = _spawn_viewer_task(() -> _accept_loop!(v, server))
    url = live_viewer_url(v)
    @info "SPHExampleGPU WebGPU LiveViewer listening at $(url)"
    if v.open_browser && !v.browser_opened
        v.browser_opened = true
        _open_browser_url(url)
    end
    return v
end

function stop_live_viewer!(v::LiveViewer)
    was_running = Threads.atomic_xchg!(v.running, false)
    srv = v.server
    v.server = nothing
    if srv !== nothing
        try
            close(srv)
        catch
        end
    end
    lock(v.clients_lock) do
        for c in v.clients
            c.alive = false
            try
                close(c.sock)
            catch
            end
        end
        empty!(v.clients)
        _recompute_client_preferences!(v)
    end
    try
        close(v.wake_channel)
    catch
    end
    if was_running
        bt = v.broadcast_task
        v.broadcast_task = nothing
        if bt !== nothing && bt !== current_task()
            try
                wait(bt)
            catch
            end
        end
        at = v.accept_task
        v.accept_task = nothing
        if at !== nothing && at !== current_task()
            try
                wait(at)
            catch
            end
        end
    end
    return v
end

# ------------------------------------------------------------------------------
# HTTP + RFC 6455 WebSocket server
# ------------------------------------------------------------------------------
const MIME_TYPES = Dict{String, String}(
    ".html" => "text/html; charset=utf-8",
    ".js"   => "application/javascript; charset=utf-8",
    ".css"  => "text/css; charset=utf-8",
    ".wgsl" => "text/plain; charset=utf-8",
    ".json" => "application/json; charset=utf-8",
    ".svg"  => "image/svg+xml",
    ".png"  => "image/png",
    ".ico"  => "image/x-icon",
)

function _http_response(sock::TCPSocket, status::String, content_type::String, body::AbstractVector{UInt8})
    header = "HTTP/1.1 $(status)\r\n" *
             "Content-Type: $(content_type)\r\n" *
             "Content-Length: $(length(body))\r\n" *
             "Cache-Control: no-cache, no-store, must-revalidate\r\n" *
             "Access-Control-Allow-Origin: *\r\n" *
             "Connection: close\r\n\r\n"
    write(sock, header)
    isempty(body) || write(sock, body)
    return nothing
end

_http_response(sock::TCPSocket, status::String, content_type::String, body::String) =
    _http_response(sock, status, content_type, Vector{UInt8}(codeunits(body)))

function _serve_static(v::LiveViewer, sock::TCPSocket, target::String)
    path_only = first(split(target, '?'))
    if path_only == "/" || isempty(path_only)
        rel = "index.html"
    else
        rel = lstrip(path_only, '/')
    end
    # Reject path traversal
    if occursin("..", rel) || occursin('\\', rel)
        _http_response(sock, "403 Forbidden", "text/plain; charset=utf-8", "Forbidden")
        return nothing
    end
    full = normpath(joinpath(v.web_root, rel))
    if !startswith(full, normpath(v.web_root)) || !isfile(full)
        _http_response(sock, "404 Not Found", "text/plain; charset=utf-8", "Not found: $(path_only)")
        return nothing
    end
    ext = lowercase(splitext(full)[2])
    mime = get(MIME_TYPES, ext, "application/octet-stream")
    data = read(full)
    _http_response(sock, "200 OK", mime, data)
    return nothing
end

function _send_client_raw!(v::LiveViewer, client::LiveClient, bytes::AbstractVector{UInt8})::Bool
    client.alive || return false
    ok = false
    lock(client.write_lock) do
        if client.alive && isopen(client.sock)
            try
                write(client.sock, bytes)
                Threads.atomic_add!(v.bytes_sent, Int64(length(bytes)))
                ok = true
            catch
                client.alive = false
                try
                    close(client.sock)
                catch
                end
            end
        end
    end
    return ok
end

function _send_client_text!(v::LiveViewer, client::LiveClient, json_str::String)::Bool
    return _send_client_raw!(v, client, _encode_ws_text(json_str))
end

function _read_exact!(sock::TCPSocket, buf::Vector{UInt8}, n::Int)::Bool
    got = 0
    while got < n
        isopen(sock) || return false
        b = read(sock, n - got)
        isempty(b) && return false
        copyto!(buf, got + 1, b, 1, length(b))
        got += length(b)
    end
    return true
end

function _read_ws_frame(sock::TCPSocket)
    hdr = Vector{UInt8}(undef, 2)
    _read_exact!(sock, hdr, 2) || return nothing
    opcode = hdr[1] & 0x0f
    masked = (hdr[2] & 0x80) != 0
    len7 = Int(hdr[2] & 0x7f)
    payload_len = if len7 < 126
        len7
    elseif len7 == 126
        b2 = Vector{UInt8}(undef, 2)
        _read_exact!(sock, b2, 2) || return nothing
        (Int(b2[1]) << 8) | Int(b2[2])
    else
        b8 = Vector{UInt8}(undef, 8)
        _read_exact!(sock, b8, 8) || return nothing
        val = UInt64(0)
        for k in 1:8
            val = (val << 8) | UInt64(b8[k])
        end
        Int(val)
    end
    # Protect against malformed huge client frames
    payload_len > 1_048_576 && return nothing
    mask_key = Vector{UInt8}(undef, 4)
    if masked
        _read_exact!(sock, mask_key, 4) || return nothing
    end
    payload = Vector{UInt8}(undef, payload_len)
    if payload_len > 0
        _read_exact!(sock, payload, payload_len) || return nothing
        if masked
            @inbounds for i in 1:payload_len
                payload[i] ⊻= mask_key[((i - 1) & 3) + 1]
            end
        end
    end
    return (opcode, payload)
end

function _handle_client_message!(v::LiveViewer, client::LiveClient, msg::String)
    kind = _json_extract_string(msg, "type")
    if kind == "config"
        paused = _json_extract_bool(msg, "paused")
        send_grid = _json_extract_bool(msg, "sendGrid")
        max_fps = _json_extract_number(msg, "maxFps")
        max_particles = _json_extract_number(msg, "maxParticles")
        lock(v.clients_lock) do
            paused === nothing || (client.paused = paused)
            send_grid === nothing || (client.send_grid = send_grid)
            if max_fps !== nothing && isfinite(max_fps) && max_fps >= 0.5 && max_fps <= 120.0
                client.max_fps = max_fps
            end
            if max_particles !== nothing && isfinite(max_particles) && max_particles >= 0.0
                client.max_particles = round(Int, max_particles)
            end
            _recompute_client_preferences!(v)
        end
    elseif kind == "ping"
        t = _json_extract_number(msg, "t")
        reply = to_json((; type = "pong", t = t === nothing ? 0.0 : t, serverTimeNs = Float64(time_ns())))
        _send_client_text!(v, client, reply)
    end
    return nothing
end

function _handle_websocket!(v::LiveViewer, sock::TCPSocket, headers::Dict{String, String})
    key = get(headers, "sec-websocket-key", "")
    if isempty(key)
        _http_response(sock, "400 Bad Request", "text/plain; charset=utf-8", "Missing Sec-WebSocket-Key")
        return nothing
    end
    accept_val = base64encode(sha1(strip(key) * WS_MAGIC_GUID))
    handshake = "HTTP/1.1 101 Switching Protocols\r\n" *
                "Upgrade: websocket\r\n" *
                "Connection: Upgrade\r\n" *
                "Sec-WebSocket-Accept: $(accept_val)\r\n\r\n"
    try
        Sockets.nagle(sock, false)
    catch
    end
    write(sock, handshake)

    client = lock(v.clients_lock) do
        cid = v.next_client_id
        v.next_client_id += 1
        c = LiveClient(cid, sock, ReentrantLock(), false, false, v.default_max_fps, v.default_max_particles, true, UInt64(0))
        push!(v.clients, c)
        _recompute_client_preferences!(v)
        c
    end

    # Immediately hydrate newly connected client with server hello + cached init/frame/telemetry/end
    try
        hello = to_json((;
            type = "hello",
            serverVersion = "1.0",
            title = v.title,
            status = v.sim_status,
            defaultMaxFps = v.default_max_fps,
            defaultMaxParticles = v.default_max_particles,
        ))
        _send_client_text!(v, client, hello)

        init_json, telem_json, end_json = lock(v.msg_lock) do
            (v.cached_init_json, v.cached_telemetry_json, v.cached_end_json)
        end
        init_json === nothing || _send_client_text!(v, client, init_json)
        telem_json === nothing || _send_client_text!(v, client, telem_json)

        # Send latest cached binary frame if one exists
        lock(v.consumer_lock) do
            slot = v.slots[v.consumer_idx]
            if slot.ws_end >= slot.ws_start && slot.particle_count > 0
                _send_client_raw!(v, client, @view slot.buf[slot.ws_start:slot.ws_end])
            end
        end
        end_json === nothing || _send_client_text!(v, client, end_json)

        # Read loop for incoming client control / ping / close frames
        while v.running[] && client.alive && isopen(sock)
            frame = _read_ws_frame(sock)
            frame === nothing && break
            opcode, payload = frame
            if opcode == 0x01 # Text
                _handle_client_message!(v, client, String(payload))
            elseif opcode == 0x08 # Close
                _send_client_raw!(v, client, _encode_ws_frame(0x08, UInt8[]))
                break
            elseif opcode == 0x09 # Ping -> Pong
                _send_client_raw!(v, client, _encode_ws_frame(0x0a, payload))
            end
        end
    catch
    finally
        client.alive = false
        try
            close(sock)
        catch
        end
        lock(v.clients_lock) do
            filter!(c -> c.id != client.id, v.clients)
            _recompute_client_preferences!(v)
        end
    end
    return nothing
end

function _handle_connection!(v::LiveViewer, sock::TCPSocket)
    is_ws = false
    try
        req_line = readline(sock)
        isempty(req_line) && return nothing
        parts = split(strip(req_line), ' ')
        length(parts) >= 2 || return nothing
        method = parts[1]
        target = String(parts[2])
        headers = Dict{String, String}()
        while true
            line = readline(sock)
            isempty(strip(line)) && break
            idx = findfirst(':', line)
            idx === nothing && continue
            k = lowercase(strip(line[1:idx-1]))
            val = strip(line[idx+1:end])
            headers[k] = val
        end

        upgrade = lowercase(get(headers, "upgrade", ""))
        path_only = first(split(target, '?'))
        if path_only == "/ws" && upgrade == "websocket"
            is_ws = true
            _handle_websocket!(v, sock, headers)
            return nothing
        end

        if method != "GET" && method != "HEAD"
            _http_response(sock, "405 Method Not Allowed", "text/plain; charset=utf-8", "Method Not Allowed")
            return nothing
        end

        if path_only == "/api/status"
            body = to_json((;
                running = v.running[],
                status = v.sim_status,
                url = live_viewer_url(v),
                port = v.actual_port,
                connectedClients = v.client_count[],
                activeClients = v.active_client_count[],
                framesPublished = v.frames_published[],
                framesBroadcast = v.frames_broadcast[],
                framesDropped = v.frames_dropped[],
                telemetrySent = v.telemetry_sent[],
                bytesSent = v.bytes_sent[],
                uptimeSeconds = (time_ns() - v.started_ns) / 1e9,
            ))
            _http_response(sock, "200 OK", "application/json; charset=utf-8", body)
        else
            _serve_static(v, sock, target)
        end
    catch
    finally
        is_ws || try
            close(sock)
        catch
        end
    end
    return nothing
end

function _accept_loop!(v::LiveViewer, server::Sockets.TCPServer)
    while v.running[]
        sock = try
            Sockets.accept(server)
        catch
            break
        end
        if !v.running[]
            try
                close(sock)
            catch
            end
            break
        end
        _spawn_viewer_task(() -> _handle_connection!(v, sock))
    end
    return nothing
end

function _snapshot_clients(v::LiveViewer)::Vector{LiveClient}
    return lock(v.clients_lock) do
        copy(v.clients)
    end
end

function _prune_dead_clients!(v::LiveViewer)
    lock(v.clients_lock) do
        before = length(v.clients)
        filter!(c -> c.alive, v.clients)
        length(v.clients) == before || _recompute_client_preferences!(v)
    end
    return nothing
end

function _broadcaster_loop!(v::LiveViewer)
    while true
        # Drain pending work before blocking on wake_channel
        v.wake_pending[] = false

        # 1. Broadcast ordered lifecycle text messages (sim_init, sim_end)
        text_batch = String[]
        telemetry_msg = nothing
        lock(v.msg_lock) do
            if !isempty(v.pending_text_msgs)
                append!(text_batch, v.pending_text_msgs)
                empty!(v.pending_text_msgs)
            end
            if v.pending_telemetry !== nothing
                telemetry_msg = v.pending_telemetry
                v.pending_telemetry = nothing
            end
        end

        if !isempty(text_batch) || telemetry_msg !== nothing
            clients = _snapshot_clients(v)
            any_dead = false
            for msg in text_batch
                isempty(clients) && break
                encoded = _encode_ws_text(msg)
                for c in clients
                    _send_client_raw!(v, c, encoded) || (any_dead = true)
                end
            end
            if telemetry_msg !== nothing && !isempty(clients)
                encoded = _encode_ws_text(telemetry_msg)
                for c in clients
                    _send_client_raw!(v, c, encoded) || (any_dead = true)
                end
                Threads.atomic_add!(v.telemetry_sent, 1)
            end
            any_dead && _prune_dead_clients!(v)
        end

        # 2. Swap & broadcast latest binary particle frame (always swap so late
        #    joiners see the freshest frame even if no client was connected yet!)
        has_new_frame = false
        lock(v.consumer_lock) do
            lock(v.mailbox_lock)
            try
                if v.ready_seq != v.sent_seq
                    v.consumer_idx, v.ready_idx = v.ready_idx, v.consumer_idx
                    v.sent_seq = v.ready_seq
                    has_new_frame = true
                end
            finally
                unlock(v.mailbox_lock)
            end
            if has_new_frame
                slot = v.slots[v.consumer_idx]
                if slot.ws_end >= slot.ws_start && slot.particle_count > 0
                    clients = _snapshot_clients(v)
                    if !isempty(clients)
                        now_ns = time_ns()
                        any_dead = false
                        sent_any = false
                        slice = @view slot.buf[slot.ws_start:slot.ws_end]
                        must_send = (slot.flags & (FRAME_FLAG_INITIAL | FRAME_FLAG_FINAL)) != 0 || v.sim_status != "running"
                        for c in clients
                            c.paused && !must_send && continue
                            min_ns = UInt64(max(1, round(Int64, 1e9 / c.max_fps)))
                            # Always send initial/final frames; otherwise respect per-client FPS
                            if !must_send && c.last_sent_ns != 0 && (now_ns - c.last_sent_ns) < min_ns
                                continue
                            end
                            if _send_client_raw!(v, c, slice)
                                c.last_sent_ns = now_ns
                                sent_any = true
                            else
                                any_dead = true
                            end
                        end
                        sent_any && Threads.atomic_add!(v.frames_broadcast, 1)
                        any_dead && _prune_dead_clients!(v)
                    end
                end
            end
        end

        # Check if more work arrived while we were sending
        more_work = lock(v.msg_lock) do
            !isempty(v.pending_text_msgs) || v.pending_telemetry !== nothing
        end
        if !more_work
            lock(v.mailbox_lock)
            try
                more_work = (v.ready_seq != v.sent_seq)
            finally
                unlock(v.mailbox_lock)
            end
        end
        more_work && continue

        v.running[] || break
        try
            take!(v.wake_channel)
        catch
            break
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Fast, zero-allocation binary particle packing
# ------------------------------------------------------------------------------
@inline function _write_le!(buf::Vector{UInt8}, offset::Int, val::T) where {T}
    # offset is 1-based byte index into buf
    GC.@preserve buf begin
        ptr = Ptr{T}(pointer(buf, offset))
        unsafe_store!(ptr, htol(val))
    end
    return nothing
end

@inline function _pack_header!(
    buf::Vector{UInt8},
    dimensions::Int,
    frame_index::Int,
    iteration::Int,
    particle_count::Int,
    total_particles::Int,
    stride::Int,
    field_mask::UInt32,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    grid_cell_count::Int,
    cell_edge::Float32,
    bmin::NTuple{3, Float32},
    bmax::NTuple{3, Float32},
    max_speed::Float32,
    flags::UInt32,
)
    base = WS_MAX_HEADER_BYTES + 1
    _write_le!(buf, base + 0,  SPHV_MAGIC)
    _write_le!(buf, base + 4,  SPHV_VERSION)
    _write_le!(buf, base + 6,  UInt16(dimensions))
    _write_le!(buf, base + 8,  UInt32(frame_index))
    _write_le!(buf, base + 12, UInt32(iteration))
    _write_le!(buf, base + 16, UInt32(particle_count))
    _write_le!(buf, base + 20, UInt32(total_particles))
    _write_le!(buf, base + 24, UInt32(stride))
    _write_le!(buf, base + 28, field_mask)
    _write_le!(buf, base + 32, sim_time)
    _write_le!(buf, base + 40, dt)
    _write_le!(buf, base + 48, wall_time)
    _write_le!(buf, base + 56, UInt32(grid_cell_count))
    _write_le!(buf, base + 60, cell_edge)
    _write_le!(buf, base + 64, bmin[1])
    _write_le!(buf, base + 68, bmin[2])
    _write_le!(buf, base + 72, bmin[3])
    _write_le!(buf, base + 76, bmax[1])
    _write_le!(buf, base + 80, bmax[2])
    _write_le!(buf, base + 84, bmax[3])
    _write_le!(buf, base + 88, max_speed)
    _write_le!(buf, base + 92, flags)
    return nothing
end

# Specialized typed inner packing loop: zero allocations, computes bbox and maxSpeed
# in the exact same linear pass over L2/L3-hot downloaded arrays.
function _pack_particles_typed!(
    buf::Vector{UInt8},
    positions::AbstractVector{SVector{D, TP}},
    velocities,
    densities,
    types,
    groups,
    origin::SVector{D, Float64},
    stride::Int,
    out_count::Int,
) where {D, TP}
    has_vel = velocities !== nothing
    has_rho = densities !== nothing
    has_type = types !== nothing
    has_group = groups !== nothing
    ox = origin[1]
    oy = origin[2]
    oz = D == 3 ? origin[3] : 0.0
    shifted = !(ox == 0.0 && oy == 0.0 && oz == 0.0)

    min_x = typemax(Float32); min_y = typemax(Float32); min_z = D == 3 ? typemax(Float32) : 0.0f0
    max_x = -typemax(Float32); max_y = -typemax(Float32); max_z = D == 3 ? -typemax(Float32) : 0.0f0
    max_v2 = 0.0f0

    start_byte = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + 1
    GC.@preserve buf begin
        dst = Ptr{LiveParticleRecord}(pointer(buf, start_byte))
        idx = 1
        @inbounds for out_i in 1:out_count
            p = positions[idx]
            if shifted
                px = Float32(Float64(p[1]) + ox)
                py = Float32(Float64(p[2]) + oy)
                pz = D == 3 ? Float32(Float64(p[3]) + oz) : 0.0f0
            else
                px = Float32(p[1])
                py = Float32(p[2])
                pz = D == 3 ? Float32(p[3]) : 0.0f0
            end
            if px < min_x; min_x = px; end
            if px > max_x; max_x = px; end
            if py < min_y; min_y = py; end
            if py > max_y; max_y = py; end
            if D == 3
                if pz < min_z; min_z = pz; end
                if pz > max_z; max_z = pz; end
            end

            if has_vel
                v = velocities[idx]
                vx = Float32(v[1])
                vy = Float32(v[2])
                vz = D == 3 ? Float32(v[3]) : 0.0f0
                v2 = vx * vx + vy * vy + vz * vz
                if v2 > max_v2; max_v2 = v2; end
            else
                vx = 0.0f0; vy = 0.0f0; vz = 0.0f0
            end
            rho = has_rho ? Float32(densities[idx]) : 1000.0f0
            tcode = has_type ? UInt32(UInt8(types[idx])) : UInt32(1)
            gcode = has_group ? (UInt32(groups[idx]) & UInt32(0xffff)) : UInt32(0)
            meta = (tcode & UInt32(0xff)) | (gcode << 8)
            unsafe_store!(dst, LiveParticleRecord(px, py, pz, rho, vx, vy, vz, meta), out_i)
            idx += stride
        end
    end
    if out_count == 0
        min_x = 0.0f0; min_y = 0.0f0; min_z = 0.0f0
        max_x = 0.0f0; max_y = 0.0f0; max_z = 0.0f0
    end
    return (min_x, min_y, min_z), (max_x, max_y, max_z), sqrt(max_v2)
end

function _pack_grid_cells_typed!(
    buf::Vector{UInt8},
    byte_offset::Int,
    cells::AbstractVector{CartesianIndex{D}},
    cell_edge::Float32,
    max_cells::Int,
)::Int where {D}
    total = length(cells)
    total == 0 && return 0
    stride = total > max_cells ? cld(total, max_cells) : 1
    out_count = cld(total, stride)
    GC.@preserve buf begin
        dst = Ptr{LiveGridCellRecord}(pointer(buf, byte_offset))
        idx = 1
        @inbounds for out_i in 1:out_count
            c = cells[idx]
            cx = Float32(c[1]) * cell_edge
            cy = Float32(c[2]) * cell_edge
            cz = D == 3 ? Float32(c[3]) * cell_edge : 0.0f0
            unsafe_store!(dst, LiveGridCellRecord(cx, cy, cz, 0.0f0), out_i)
            idx += stride
        end
    end
    return out_count
end

function _commit_producer_slot!(v::LiveViewer)
    lock(v.mailbox_lock)
    try
        if v.ready_seq > v.sent_seq
            Threads.atomic_add!(v.frames_dropped, 1)
        end
        v.producer_idx, v.ready_idx = v.ready_idx, v.producer_idx
        v.published_seq += 1
        v.ready_seq = v.published_seq
    finally
        unlock(v.mailbox_lock)
    end
    Threads.atomic_add!(v.frames_published, 1)
    _wake_broadcaster!(v)
    return nothing
end

# ------------------------------------------------------------------------------
# Metadata extraction helpers (startup, live telemetry, final summary)
# ------------------------------------------------------------------------------
function _serialize_damping(damping, D::Int)
    zones = damping === nothing ? () : (damping isa Tuple || damping isa AbstractVector ? Tuple(damping) : (damping,))
    out = Any[]
    for (idx, z) in enumerate(zones)
        if z isa DampingBox
            push!(out, (;
                id = idx, kind = "box",
                minPoint = [Float64(z.minimum_min[k]) for k in 1:D],
                maxPoint = [Float64(z.maximum_max[k]) for k in 1:D],
                innerMin = [Float64(z.minimum_max[k]) for k in 1:D],
                innerMax = [Float64(z.maximum_min[k]) for k in 1:D],
                rate = Float64(z.rate),
            ))
        elseif z isa UniformFlowZone
            push!(out, (;
                id = idx, kind = "uniform_flow",
                minPoint = [Float64(z.lower[k]) for k in 1:D],
                maxPoint = [Float64(z.upper[k]) for k in 1:D],
                direction = [Float64(z.direction[k]) for k in 1:D],
            ))
        elseif z isa DampingZone
            push!(out, (;
                id = idx, kind = "plane",
                origin = [Float64(z.origin[k]) for k in 1:D],
                direction = [Float64(z.direction[k]) for k in 1:D],
                length = Float64(z.length),
                overlimit = Float64(z.overlimit),
                rate = Float64(z.rate),
            ))
        elseif z isa DampingCylinder
            push!(out, (;
                id = idx, kind = "cylinder",
                origin = [Float64(z.axis_origin[k]) for k in 1:3],
                direction = [Float64(z.axis_direction[k]) for k in 1:3],
                radiusMin = Float64(z.radius_min),
                radiusMax = Float64(z.radius_max),
                rate = Float64(z.rate),
            ))
        end
    end
    return out
end

function _serialize_periodicity(p, D::Int)
    p === nothing && return nothing
    if p isa PeriodicBoundary
        return (;
            kind = "axis",
            axis = Int(p.axis),
            min = Float64(p.min),
            max = Float64(p.max),
            shift = [Float64(p.shift[k]) for k in 1:D],
        )
    elseif p isa PeriodicBox
        return (;
            kind = "box",
            axes = [Int(a) for a in p.axes],
            min = [Float64(x) for x in p.min],
            max = [Float64(x) for x in p.max],
        )
    end
    return (; kind = string(typeof(p)))
end

function _serialize_floating_state(bs, markers, D::Int, origin)
    bs === nothing && return nothing
    n = length(bs.center)
    n == 0 && return nothing
    bodies = Vector{Any}(undef, n)
    ox = origin === nothing ? 0.0 : Float64(origin[1])
    oy = origin === nothing ? 0.0 : Float64(origin[2])
    oz = (origin === nothing || D < 3) ? 0.0 : Float64(origin[3])
    for b in 1:n
        c = bs.center[b]
        vel = bs.velocity[b]
        f = bs.load_force[b]
        center3 = [Float64(c[1]) + ox, Float64(c[2]) + oy, D == 3 ? Float64(c[3]) + oz : 0.0]
        vel3 = [Float64(vel[1]), Float64(vel[2]), D == 3 ? Float64(vel[3]) : 0.0]
        force3 = [Float64(f[1]), Float64(f[2]), D == 3 ? Float64(f[3]) : 0.0]
        if D == 2
            bodies[b] = (;
                body = b,
                groupMarker = b <= length(markers) ? Int(markers[b]) : b,
                center = center3,
                velocity = vel3,
                angle = Float64(bs.angle[b]),
                omega = [0.0, 0.0, Float64(bs.omega[b])],
                force = force3,
                torque = [0.0, 0.0, Float64(bs.load_torque[b])],
            )
        else
            om = bs.omega[b]
            tq = bs.load_torque[b]
            q = bs.orientation[b]
            bodies[b] = (;
                body = b,
                groupMarker = b <= length(markers) ? Int(markers[b]) : b,
                center = center3,
                velocity = vel3,
                orientation = [Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4])],
                omega = [Float64(om[1]), Float64(om[2]), Float64(om[3])],
                force = force3,
                torque = [Float64(tq[1]), Float64(tq[2]), Float64(tq[3])],
            )
        end
    end
    return bodies
end

function _device_info_snapshot(gpu_buffers, output_memory; query_vram::Bool = false)
    dev_name = "CUDA Device"
    total_vram = Int64(0)
    free_vram = Int64(0)
    used_pool = Int64(0)
    if CUDA.functional()
        try
            dev = CUDA.device()
            dev_name = CUDA.name(dev)
            total_vram = Int64(CUDA.totalmem(dev))
            used_pool = Int64(CUDA.used_memory())
            if query_vram
                free_vram = Int64(CUDA.free_memory())
            end
        catch
        end
    end
    mem = if gpu_buffers === nothing
        nothing
    else
        b = gpu_memory_bytes(gpu_buffers)
        (;
            particlesBytes = Int64(b.particles),
            supportBytes = Int64(b.support),
            cellsBytes = Int64(b.cells),
            auxiliaryBytes = Int64(b.auxiliary),
            totalBytes = Int64(b.particles + b.support + b.cells + b.auxiliary),
            outputPinnedBytes = output_memory === nothing ? Int64(0) : Int64(output_memory.pinned_bytes),
            outputQueueBytes = output_memory === nothing ? Int64(0) : Int64(output_memory.queue_bytes),
            outputWriterBytes = output_memory === nothing ? Int64(0) : Int64(output_memory.writer_bytes),
        )
    end
    return (; deviceName = dev_name, totalVramBytes = total_vram, freeVramBytes = free_vram, cudaPoolUsedBytes = used_pool, buffers = mem)
end

# ------------------------------------------------------------------------------
# Simulation lifecycle hooks (called by SPHCellList / VR drivers)
# ------------------------------------------------------------------------------
@noinline function begin_simulation!(
    v::LiveViewer,
    @nospecialize(SimGeometry),
    @nospecialize(SimMetaData::SimulationMetaData),
    @nospecialize(SimConstants::SimulationConstants),
    @nospecialize(SimKernel::SPHKernelInstance),
    @nospecialize(SimParticles::StructArray),
    @nospecialize(SimViscosity),
    @nospecialize(SimDensityDiffusion),
    @nospecialize(SimTimeStepping);
    @nospecialize(configuration = nothing),
    @nospecialize(gpu_buffers = nothing),
    @nospecialize(output_memory = nothing),
    @nospecialize(damping = ()),
    @nospecialize(paraview_pressure_range = nothing),
    @nospecialize(initial_floating = nothing),
    floating_markers::Vector{Int} = Int[],
    output_vars::Vector{String} = String[],
)
    v.running[] || start_live_viewer!(v)

    D, T, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    n = length(SimParticles)
    v.sim_dimensions = D
    v.cloned_pressure_boundary = BMode <: ClonedPressureBoundary
    v.sim_cell_edge = Float32(Float64(SimKernel.H) / Float64(SimMetaData.GPUCellSubdivision))
    v.sim_initial_time = Float64(SimMetaData.TotalTime)
    v.sim_end_time = Float64(SimMetaData.SimulationTime)
    v.sim_particle_count = n
    v.sim_start_ns = time_ns()
    v.last_step_iteration = Int(SimMetaData.Iteration)
    v.last_step_wall_ns = v.sim_start_ns
    v.last_frame_ns[] = UInt64(0)
    v.last_telemetry_ns[] = UInt64(0)

    # Pre-allocate triple-buffer slots for zero per-frame allocations during the run
    base_bytes = SPHV_HEADER_BYTES + n * sizeof(LiveParticleRecord)
    for s in v.slots
        _ensure_slot_capacity!(s, base_bytes)
    end

    # Compute initial bounds and type counts in a single pass
    pos = SimParticles.Position
    pt = SimParticles.Type
    bmin = MVector{3, Float64}(Inf, Inf, D == 3 ? Inf : 0.0)
    bmax = MVector{3, Float64}(-Inf, -Inf, D == 3 ? -Inf : 0.0)
    n_fluid = 0; n_fixed = 0; n_moving = 0; n_floating = 0; n_frozen = 0
    @inbounds for i in eachindex(pos)
        p = pos[i]
        x = Float64(p[1]); y = Float64(p[2]); z = D == 3 ? Float64(p[3]) : 0.0
        x < bmin[1] && (bmin[1] = x); x > bmax[1] && (bmax[1] = x)
        y < bmin[2] && (bmin[2] = y); y > bmax[2] && (bmax[2] = y)
        if D == 3
            z < bmin[3] && (bmin[3] = z); z > bmax[3] && (bmax[3] = z)
        end
        ti = pt[i]
        if ti == Fluid
            n_fluid += 1
        elseif ti == Fixed
            n_fixed += 1
        elseif ti == Moving
            n_moving += 1
        elseif ti == Floating
            n_floating += 1
        elseif ti == Frozen
            n_frozen += 1
        end
    end
    if isempty(pos)
        fill!(bmin, 0.0); fill!(bmax, 0.0)
    end

    type_counts = (;
        Fluid = n_fluid,
        Fixed = n_fixed,
        Moving = n_moving,
        Floating = n_floating,
        Frozen = n_frozen,
    )

    geoms = Any[]
    for g in SimGeometry
        push!(geoms, (;
            groupMarker = Int(g.GroupMarker),
            type = Int(UInt8(g.Type)),
            typeName = string(g.Type),
            count = length(g.Particles),
            source = isempty(g.CSVFile) ? "generated" : basename(g.CSVFile),
            hasMotion = g.Motion !== nothing,
            isFloating = g.Floating !== nothing,
        ))
    end

    eff = configuration === nothing ? nothing : get(configuration, :effective, nothing)
    gpu_cfg = (;
        cellSubdivision = Int(SimMetaData.GPUCellSubdivision),
        xCellSubdivision = Int(SimMetaData.GPUXCellSubdivision),
        useGraph = Bool(SimMetaData.GPUUseGraph),
        asyncOutput = Bool(SimMetaData.GPUAsyncOutput),
        partitionedCellList = eff === nothing ? Bool(SimMetaData.GPUPartitionedCellList) : Bool(get(eff, :partitioned_cell_list, SimMetaData.GPUPartitionedCellList)),
        packVelRho = eff === nothing ? Bool(SimMetaData.GPUPackVelRho) : Bool(get(eff, :pack_vel_rho, SimMetaData.GPUPackVelRho)),
        packVelRhoP = eff === nothing ? Bool(SimMetaData.GPUPackVelRhoP) : Bool(get(eff, :pack_vel_rho_p, SimMetaData.GPUPackVelRhoP)),
        packPosition = eff === nothing ? Bool(SimMetaData.GPUPackPosition) : Bool(get(eff, :pack_position, SimMetaData.GPUPackPosition)),
        originShift = eff === nothing ? Bool(SimMetaData.GPUOriginShift) : Bool(get(eff, :origin_shift, SimMetaData.GPUOriginShift)),
        doublePosition = Bool(SimMetaData.GPUDoublePosition),
        sparseGrid = eff === nothing ? Bool(SimMetaData.GPUSparseGrid) : Bool(get(eff, :sparse_grid, SimMetaData.GPUSparseGrid)),
        sphericalRowClip = eff === nothing ? Bool(SimMetaData.GPUSphericalRowClip) : Bool(get(eff, :spherical_row_clip, SimMetaData.GPUSphericalRowClip)),
        fusePredictor = eff === nothing ? Bool(SimMetaData.GPUFusePredictor) : Bool(get(eff, :fuse_predictor, SimMetaData.GPUFusePredictor)),
        fuseCorrector = eff === nothing ? Bool(SimMetaData.GPUFuseCorrector) : Bool(get(eff, :fuse_corrector, SimMetaData.GPUFuseCorrector)),
        symmetricInteractions = eff === nothing ? Bool(SimMetaData.GPUSymmetricInteractions) : Bool(get(eff, :symmetric_interactions, SimMetaData.GPUSymmetricInteractions)),
        radialInteractions = eff === nothing ? Bool(SimMetaData.GPURadialInteractions) : Bool(get(eff, :radial_interactions, SimMetaData.GPURadialInteractions)),
        fastMath = Bool(SimMetaData.GPUInteractionFastMath),
        compactBuffers = Bool(SimMetaData.GPUCompactBuffers),
        fixedGrid = Bool(SimMetaData.GPUFixedGrid),
        lanesPerParticle = eff === nothing ? Int(SimMetaData.GPULanesPerParticle) : Int(get(eff, :lanes_per_particle, SimMetaData.GPULanesPerParticle)),
        interactionThreads = Int(SimMetaData.GPUInteractionThreads),
        maxStepsPerSync = Int(SimMetaData.GPUMaxStepsPerSync),
        clipTimeStepToOutput = Bool(SimMetaData.GPUClipTimeStepToOutput),
        tensileInstabilityControl = Bool(SimMetaData.GPUTensileInstabilityControl),
    )

    out_schedule = SimMetaData.OutputTimes isa AbstractVector ?
        "$(length(SimMetaData.OutputTimes)) custom times" :
        "every $(SimMetaData.OutputTimes) s"

    init_payload = (;
        type = "sim_init",
        simulationName = SimMetaData.SimulationName,
        saveLocation = SimMetaData.SaveLocation,
        dimensions = D,
        floatType = string(T),
        positionFloatType = string(position_float_type(SimMetaData)),
        hostPositionFloatType = string(host_position_float_type(SimMetaData)),
        initialTime = Float64(SimMetaData.TotalTime),
        simulationTime = Float64(SimMetaData.SimulationTime),
        outputSchedule = out_schedule,
        particleCount = n,
        constants = (;
            dx = Float64(SimConstants.dx),
            h = Float64(SimKernel.h),
            H = Float64(SimKernel.H),
            rho0 = Float64(SimConstants.ρ₀),
            c0 = Float64(SimConstants.c₀),
            gamma = Float64(SimConstants.γ),
            g = Float64(SimConstants.g),
            CFL = Float64(SimConstants.CFL),
            m0 = Float64(SimConstants.m₀),
            deltaPhi = Float64(SimConstants.δᵩ),
            backgroundPressure = Float64(SimConstants.BackgroundPressure),
        ),
        models = (;
            kernel = string(typeof(SimKernel.kernel)),
            viscosity = string(SimViscosity),
            densityDiffusion = string(SimDensityDiffusion),
            timeStepping = string(typeof(SimTimeStepping)),
            boundaryMode = string(BMode),
            clonedPressureBoundary = BMode <: ClonedPressureBoundary,
            shiftingMode = string(SMode),
            kernelOutputMode = string(KMode),
            logMode = string(LMode),
            variableResolution = SimMetaData.VariableResolution !== nothing,
        ),
        gpuConfig = gpu_cfg,
        gpuInfo = _device_info_snapshot(gpu_buffers, output_memory),
        geometries = geoms,
        typeCounts = type_counts,
        initialBounds = (; min = collect(bmin), max = collect(bmax)),
        pressureRange = paraview_pressure_range === nothing ? nothing : [Float64(paraview_pressure_range[1]), Float64(paraview_pressure_range[2])],
        outputVariables = output_vars,
        hasFloating = initial_floating !== nothing,
        floatingMarkers = floating_markers,
        exportGridCells = Bool(SimMetaData.ExportGridCells),
        cellEdge = Float64(v.sim_cell_edge),
        periodicity = _serialize_periodicity(SimMetaData.Periodicity, D),
        dampingZones = _serialize_damping(damping, D),
        viewerConfig = (; maxFps = v.default_max_fps, maxParticles = v.default_max_particles),
    )
    init_json = to_json(init_payload)

    lock(v.msg_lock) do
        v.sim_status = "running"
        v.cached_init_json = init_json
        v.cached_telemetry_json = nothing
        v.cached_end_json = nothing
        v.pending_telemetry = nothing
        push!(v.pending_text_msgs, init_json)
    end
    _wake_broadcaster!(v)

    # Publish initial frame (t = initialTime) so clients immediately see geometry
    publish_host_frame!(
        v, SimParticles;
        frame_index = 1,
        iteration = Int(SimMetaData.Iteration),
        sim_time = Float64(SimMetaData.TotalTime),
        dt = Float64(SimMetaData.CurrentTimeStep),
        wall_time = 0.0,
        flags = FRAME_FLAG_INITIAL,
        force = true,
    )
    return nothing
end

@inline function _find_field_idx(fields::AbstractVector{Symbol}, sym::Symbol)::Int
    @inbounds for i in eachindex(fields)
        fields[i] === sym && return i
    end
    return 0
end

# Zero-blocking, zero-allocation hot-path tap called from `_run_collector_task!`
# (or `_run_write_frame!` when `!GPUAsyncOutput`).
@noinline function publish_download_frame!(
    v::LiveViewer,
    @nospecialize(dl),
    frame_index::Int,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    iteration::Int;
    export_scale = nothing,
    force::Bool = false,
)
    v.running[] || return nothing

    # Fast-path exit: literally ONE atomic load when no active browser client!
    if !force
        v.active_client_count[] > 0 || return nothing
        now_ns = time_ns()
        prev_ns = v.last_frame_ns[]
        if prev_ns != 0 && (now_ns - prev_ns) < v.effective_min_interval_ns[]
            Threads.atomic_add!(v.frames_dropped, 1)
            return nothing
        end
        v.last_frame_ns[] = now_ns
    end

    fields = dl.fields::Vector{Symbol}
    buffers = dl.buffers::AbstractVector
    pos_idx = _find_field_idx(fields, :Position)
    pos_idx > 0 || return nothing
    positions = buffers[pos_idx]
    total_n = length(positions)

    vel_idx = _find_field_idx(fields, :Velocity)
    rho_idx = _find_field_idx(fields, :Density)
    typ_idx = _find_field_idx(fields, :Type)
    grp_idx = _find_field_idx(fields, :GroupMarker)

    velocities = vel_idx > 0 ? buffers[vel_idx] : nothing
    densities  = rho_idx > 0 ? buffers[rho_idx] : nothing
    types      = typ_idx > 0 ? buffers[typ_idx] : nothing
    groups     = grp_idx > 0 ? buffers[grp_idx] : nothing

    max_p = v.effective_max_particles[]
    stride = (max_p > 0 && total_n > max_p) ? cld(total_n, max_p) : 1
    out_n = total_n == 0 ? 0 : cld(total_n, stride)

    # Optional occupied grid cells (only computed & packed if a client requested grid!)
    D = v.sim_dimensions
    grid_cells = nothing
    if v.grid_client_count[] > 0 && dl.grid_due
        if D == 2
            scratch = v.grid_scratch_2d
            if dl.grid_gpu_used && gpu_occupied_cells_valid(dl.grid_header, dl.grid_linear)
                grid_cells = decode_occupied_cells!(scratch, dl.grid_linear, Int(dl.grid_header[1]),
                    dl.grid_box_origin, dl.grid_box_dims)
            elseif !isempty(dl.grid_fallback)
                grid_cells = dl.grid_fallback
            elseif export_scale !== nothing
                grid_cells = occupied_cells_host(positions, export_scale, scratch, v.grid_seen_2d; origin = dl.origin)
            end
        elseif D == 3
            scratch = v.grid_scratch_3d
            if dl.grid_gpu_used && gpu_occupied_cells_valid(dl.grid_header, dl.grid_linear)
                grid_cells = decode_occupied_cells!(scratch, dl.grid_linear, Int(dl.grid_header[1]),
                    dl.grid_box_origin, dl.grid_box_dims)
            elseif !isempty(dl.grid_fallback)
                grid_cells = dl.grid_fallback
            elseif export_scale !== nothing
                grid_cells = occupied_cells_host(positions, export_scale, scratch, v.grid_seen_3d; origin = dl.origin)
            end
        end
    end

    est_grid_count = grid_cells === nothing ? 0 : min(length(grid_cells), MAX_GRID_CELLS_LIVE)
    payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + est_grid_count * sizeof(LiveGridCellRecord)
    slot = v.slots[v.producer_idx]
    buf = _ensure_slot_capacity!(slot, payload_bytes)

    bmin, bmax, max_speed = _pack_particles_typed!(
        buf, positions, velocities, densities, types, groups, dl.origin, stride, out_n,
    )

    grid_n = 0
    if grid_cells !== nothing && !isempty(grid_cells)
        grid_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + 1
        grid_n = _pack_grid_cells_typed!(buf, grid_offset, grid_cells, v.sim_cell_edge, MAX_GRID_CELLS_LIVE)
    end
    actual_payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord)

    field_mask = UInt32(0)
    velocities !== nothing && (field_mask |= FIELD_VELOCITY)
    densities  !== nothing && (field_mask |= FIELD_DENSITY)
    types      !== nothing && (field_mask |= FIELD_TYPE)
    groups     !== nothing && (field_mask |= FIELD_GROUP_MARKER)
    grid_n > 0             && (field_mask |= FIELD_GRID_CELLS)
    v.cloned_pressure_boundary && (field_mask |= FIELD_CLONED_WALL_P)

    _pack_header!(
        buf, D, frame_index, iteration, out_n, total_n, stride, field_mask,
        sim_time, dt, wall_time, grid_n, v.sim_cell_edge, bmin, bmax, max_speed, UInt32(0),
    )
    _finalize_ws_binary_frame!(slot, actual_payload_bytes)
    slot.frame_index = frame_index
    slot.sim_time = sim_time
    slot.particle_count = out_n
    slot.grid_cell_count = grid_n
    slot.flags = UInt32(0)

    _commit_producer_slot!(v)
    return nothing
end

# Publish from a host StructArray (`SimParticles`): used for t=0, final state,
# and variable-resolution frames.
@noinline function publish_host_frame!(
    v::LiveViewer,
    @nospecialize(SimParticles::StructArray);
    frame_index::Int,
    iteration::Int,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    flags::UInt32 = UInt32(0),
    grid_cells = nothing,
    force::Bool = false,
)
    v.running[] || return nothing
    if !force
        v.active_client_count[] > 0 || return nothing
        now_ns = time_ns()
        prev_ns = v.last_frame_ns[]
        if prev_ns != 0 && (now_ns - prev_ns) < v.effective_min_interval_ns[]
            Threads.atomic_add!(v.frames_dropped, 1)
            return nothing
        end
        v.last_frame_ns[] = now_ns
    end

    positions = SimParticles.Position
    D = length(eltype(positions))
    total_n = length(positions)
    velocities = hasproperty(SimParticles, :Velocity) ? SimParticles.Velocity : nothing
    densities  = hasproperty(SimParticles, :Density) ? SimParticles.Density : nothing
    types      = hasproperty(SimParticles, :Type) ? SimParticles.Type : nothing
    groups     = hasproperty(SimParticles, :GroupMarker) ? SimParticles.GroupMarker : nothing

    max_p = v.effective_max_particles[]
    stride = (max_p > 0 && total_n > max_p) ? cld(total_n, max_p) : 1
    out_n = total_n == 0 ? 0 : cld(total_n, stride)

    use_grid = grid_cells !== nothing && !isempty(grid_cells) && (force || v.grid_client_count[] > 0)
    est_grid_count = use_grid ? min(length(grid_cells), MAX_GRID_CELLS_LIVE) : 0
    payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + est_grid_count * sizeof(LiveGridCellRecord)
    slot = v.slots[v.producer_idx]
    buf = _ensure_slot_capacity!(slot, payload_bytes)

    zero_origin = zero(SVector{D, Float64})
    bmin, bmax, max_speed = _pack_particles_typed!(
        buf, positions, velocities, densities, types, groups, zero_origin, stride, out_n,
    )

    grid_n = 0
    if use_grid
        grid_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + 1
        grid_n = _pack_grid_cells_typed!(buf, grid_offset, grid_cells, v.sim_cell_edge, MAX_GRID_CELLS_LIVE)
    end
    actual_payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord)

    field_mask = UInt32(0)
    velocities !== nothing && (field_mask |= FIELD_VELOCITY)
    densities  !== nothing && (field_mask |= FIELD_DENSITY)
    types      !== nothing && (field_mask |= FIELD_TYPE)
    groups     !== nothing && (field_mask |= FIELD_GROUP_MARKER)
    grid_n > 0             && (field_mask |= FIELD_GRID_CELLS)
    v.cloned_pressure_boundary && (field_mask |= FIELD_CLONED_WALL_P)

    _pack_header!(
        buf, D, frame_index, iteration, out_n, total_n, stride, field_mask,
        sim_time, dt, wall_time, grid_n, v.sim_cell_edge, bmin, bmax, max_speed, flags,
    )
    _finalize_ws_binary_frame!(slot, actual_payload_bytes)
    slot.frame_index = frame_index
    slot.sim_time = sim_time
    slot.particle_count = out_n
    slot.grid_cell_count = grid_n
    slot.flags = flags

    _commit_producer_slot!(v)
    return nothing
end

@noinline function publish_telemetry!(
    v::LiveViewer;
    frame::Int,
    iteration::Int,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    cell_list_rebuilds::Int = 0,
    grid_dims = (),
    frozen_particles::Int = 0,
    readbacks::Int = 0,
    captured_graphs::Int = 0,
    execution_path::Symbol = :unknown,
    floating_state = nothing,
    floating_markers::Vector{Int} = Int[],
    origin = nothing,
    force::Bool = false,
)
    v.running[] || return nothing
    if !force
        v.client_count[] > 0 || return nothing
        now_ns = time_ns()
        prev_ns = v.last_telemetry_ns[]
        # Throttle telemetry JSON to <= 25 Hz (40 ms)
        if prev_ns != 0 && (now_ns - prev_ns) < UInt64(40_000_000)
            return nothing
        end
        v.last_telemetry_ns[] = now_ns
    end

    now_ns = time_ns()
    delta_steps = max(0, iteration - v.last_step_iteration)
    delta_wall = max(1e-9, (now_ns - v.last_step_wall_ns) / 1e9)
    v.last_step_iteration = iteration
    v.last_step_wall_ns = now_ns

    sim_span = max(0.0, v.sim_end_time - v.sim_initial_time)
    done_span = max(0.0, sim_time - v.sim_initial_time)
    progress = sim_span > 0.0 ? clamp(done_span / sim_span, 0.0, 1.0) : 1.0
    steps_per_sec = wall_time > 0.0 ? iteration / wall_time : 0.0
    inst_steps_per_sec = delta_steps > 0 ? delta_steps / delta_wall : steps_per_sec
    ms_per_step = iteration > 0 && wall_time > 0.0 ? 1e3 * wall_time / iteration : NaN
    mp_per_sec = wall_time > 0.0 && iteration > 0 ? (iteration * v.sim_particle_count / 1e6) / wall_time : NaN
    inst_mp_per_sec = delta_steps > 0 ? (delta_steps * v.sim_particle_count / 1e6) / delta_wall : mp_per_sec
    mean_dt = iteration > 0 ? done_span / iteration : dt
    eta = (progress > 1e-4 && progress < 1.0 && wall_time > 0.0) ? wall_time * (1.0 - progress) / progress : 0.0

    telem = (;
        type = "telemetry",
        frame = frame,
        iteration = iteration,
        time = sim_time,
        dt = dt,
        meanDt = mean_dt,
        progress = progress,
        wallTime = wall_time,
        etaSeconds = eta,
        stepsPerSec = inst_steps_per_sec,
        avgStepsPerSec = steps_per_sec,
        msPerStep = ms_per_step,
        mparticleStepsPerSec = inst_mp_per_sec,
        avgMparticleStepsPerSec = mp_per_sec,
        cellListRebuilds = cell_list_rebuilds,
        gridDims = collect(Int, grid_dims),
        frozenParticles = frozen_particles,
        readbacks = readbacks,
        capturedGraphs = captured_graphs,
        executionPath = string(execution_path),
        droppedFrames = v.frames_dropped[],
        publishedFrames = v.frames_published[],
        floating = _serialize_floating_state(floating_state, floating_markers, v.sim_dimensions, origin),
    )
    telem_json = to_json(telem)
    lock(v.msg_lock) do
        v.cached_telemetry_json = telem_json
        v.pending_telemetry = telem_json
    end
    _wake_broadcaster!(v)
    return nothing
end

@noinline function end_simulation!(
    v::LiveViewer,
    status::String,
    @nospecialize(SimParticles::StructArray),
    @nospecialize(performance),
    @nospecialize(diagnostics),
    @nospecialize(configuration),
    @nospecialize(gpu_buffers),
    @nospecialize(output_memory);
    final_time::Float64 = 0.0,
    final_iteration::Int = 0,
    final_dt::Float64 = 0.0,
    final_frame::Int = 1,
)
    v.running[] || return nothing

    # Always publish final frame (force = true) so browser ends on exact final state
    if status != "failed"
        publish_host_frame!(
            v, SimParticles;
            frame_index = final_frame,
            iteration = final_iteration,
            sim_time = final_time,
            dt = final_dt,
            wall_time = Float64(performance.wall_time_seconds),
            flags = FRAME_FLAG_FINAL,
            force = true,
        )
    end

    exec_info = configuration === nothing ? nothing : get(configuration, :execution, nothing)
    end_payload = (;
        type = "sim_end",
        status = status,
        performance = (;
            steps = Int(performance.steps),
            simulatedTime = Float64(performance.simulated_time),
            wallTimeSeconds = Float64(performance.wall_time_seconds),
            meanTimestep = Float64(performance.mean_timestep),
            millisecondsPerStep = Float64(performance.milliseconds_per_step),
            mparticleStepsPerSecond = Float64(performance.mparticle_steps_per_second),
            outputWriteSeconds = Float64(performance.output_write_seconds),
        ),
        diagnostics = (;
            particleCount = Int(diagnostics.particle_count),
            outputFrames = Int(diagnostics.output_frames),
            cellListRebuilds = Int(diagnostics.cell_list_rebuilds),
            gridDims = collect(Int, diagnostics.grid_dims),
            frozenParticles = Int(diagnostics.frozen_particles),
            stepStateReadbacks = Int(diagnostics.step_state_readbacks),
            capturedGraphs = Int(diagnostics.captured_graphs),
        ),
        execution = exec_info === nothing ? nothing : (;
            path = string(get(exec_info, :path, :unknown)),
            graphBatches = Int(get(exec_info, :graph_batches, 0)),
            directBatches = Int(get(exec_info, :direct_batches, 0)),
        ),
        gpuInfo = _device_info_snapshot(gpu_buffers, output_memory; query_vram = true),
        viewerStats = (;
            framesPublished = v.frames_published[],
            framesBroadcast = v.frames_broadcast[],
            framesDropped = v.frames_dropped[],
        ),
    )
    end_json = to_json(end_payload)
    lock(v.msg_lock) do
        v.sim_status = status
        v.cached_end_json = end_json
        push!(v.pending_text_msgs, end_json)
    end
    _wake_broadcaster!(v)

    if !v.keep_alive
        # Allow a tiny grace period for the broadcaster to flush sim_end to active clients
        if v.client_count[] > 0
            sleep(0.05)
        end
        stop_live_viewer!(v)
    end
    return nothing
end

end # module LiveViewerModule
