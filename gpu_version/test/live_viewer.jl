using Test
using Sockets
using SHA
using Base64
using StaticArrays
using CUDA
using SPHExampleGPU

function _http_get(host::String, port::Int, path::String)
    sock = connect(host, port)
    try
        write(sock, "GET $(path) HTTP/1.1\r\nHost: $(host):$(port)\r\nConnection: close\r\n\r\n")
        raw = read(sock)
        str = String(copy(raw))
        sep = findfirst("\r\n\r\n", str)
        sep === nothing && error("Malformed HTTP response")
        head = str[1:first(sep)-1]
        body = raw[last(sep)+1:end]
        lines = split(head, "\r\n")
        status_line = lines[1]
        headers = Dict{String, String}()
        for l in lines[2:end]
            idx = findfirst(':', l)
            idx === nothing && continue
            headers[lowercase(strip(l[1:idx-1]))] = strip(l[idx+1:end])
        end
        return (status = status_line, headers = headers, body = body)
    finally
        close(sock)
    end
end

function _ws_connect(host::String, port::Int, path::String = "/ws")
    sock = connect(host, port)
    key = base64encode(rand(UInt8, 16))
    req = "GET $(path) HTTP/1.1\r\n" *
          "Host: $(host):$(port)\r\n" *
          "Upgrade: websocket\r\n" *
          "Connection: Upgrade\r\n" *
          "Sec-WebSocket-Key: $(key)\r\n" *
          "Sec-WebSocket-Version: 13\r\n\r\n"
    write(sock, req)
    status = readline(sock)
    headers = Dict{String, String}()
    while true
        line = readline(sock)
        isempty(strip(line)) && break
        idx = findfirst(':', line)
        idx === nothing && continue
        headers[lowercase(strip(line[1:idx-1]))] = strip(line[idx+1:end])
    end
    expected_accept = base64encode(sha1(key * "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
    return (sock = sock, status = status, headers = headers, expected_accept = expected_accept)
end

function _ws_send_masked_text(sock::TCPSocket, text::String)
    payload = Vector{UInt8}(codeunits(text))
    n = length(payload)
    mask = UInt8[0x37, 0xfa, 0x21, 0x3d]
    buf = IOBuffer()
    write(buf, UInt8(0x81)) # FIN + text
    if n < 126
        write(buf, UInt8(0x80 | n))
    elseif n <= 0xffff
        write(buf, UInt8(0x80 | 126))
        write(buf, hton(UInt16(n)))
    else
        write(buf, UInt8(0x80 | 127))
        write(buf, hton(UInt64(n)))
    end
    write(buf, mask)
    masked = similar(payload)
    for i in 1:n
        masked[i] = payload[i] ⊻ mask[((i - 1) & 3) + 1]
    end
    write(buf, masked)
    write(sock, take!(buf))
    return nothing
end

function _read_exact_test(sock::TCPSocket, n::Int)
    out = Vector{UInt8}(undef, n)
    got = 0
    while got < n
        chunk = read(sock, n - got)
        isempty(chunk) && error("Unexpected EOF while reading WebSocket frame")
        copyto!(out, got + 1, chunk, 1, length(chunk))
        got += length(chunk)
    end
    return out
end

function _ws_read_frame(sock::TCPSocket)
    hdr = _read_exact_test(sock, 2)
    opcode = hdr[1] & 0x0f
    len7 = Int(hdr[2] & 0x7f)
    plen = if len7 < 126
        len7
    elseif len7 == 126
        b2 = _read_exact_test(sock, 2)
        (Int(b2[1]) << 8) | Int(b2[2])
    else
        b8 = _read_exact_test(sock, 8)
        v = UInt64(0)
        for k in 1:8
            v = (v << 8) | UInt64(b8[k])
        end
        Int(v)
    end
    payload = plen > 0 ? _read_exact_test(sock, plen) : UInt8[]
    return (opcode = opcode, payload = payload)
end

function _parse_sphv_header(payload::Vector{UInt8})
    @assert length(payload) >= 96
    io = IOBuffer(payload)
    magic = ltoh(read(io, UInt32))
    version = ltoh(read(io, UInt16))
    dims = ltoh(read(io, UInt16))
    frame_index = ltoh(read(io, UInt32))
    iteration = ltoh(read(io, UInt32))
    particle_count = ltoh(read(io, UInt32))
    total_particles = ltoh(read(io, UInt32))
    stride = ltoh(read(io, UInt32))
    field_mask = ltoh(read(io, UInt32))
    sim_time = ltoh(read(io, Float64))
    dt = ltoh(read(io, Float64))
    wall_time = ltoh(read(io, Float64))
    grid_cell_count = ltoh(read(io, UInt32))
    cell_edge = ltoh(read(io, Float32))
    bmin = (ltoh(read(io, Float32)), ltoh(read(io, Float32)), ltoh(read(io, Float32)))
    bmax = (ltoh(read(io, Float32)), ltoh(read(io, Float32)), ltoh(read(io, Float32)))
    max_speed = ltoh(read(io, Float32))
    flags = ltoh(read(io, UInt32))
    return (; magic, version, dims, frame_index, iteration, particle_count, total_particles,
              stride, field_mask, sim_time, dt, wall_time, grid_cell_count, cell_edge,
              bmin, bmax, max_speed, flags)
end

function _make_tiny_box_case(D::Int, save_dir::String; sim_time::Float64 = 0.04, output_times::Float64 = 0.01)
    T = Float32
    dx = T(0.02)
    consts = SimulationConstants{T}(D; dx = dx, c₀ = T(30.0), CFL = T(0.2))
    kernel = SPHKernelInstance{D, T}(WendlandC2(); dx = dx)
    offset = D == 2 ? SVector{2, Float64}(5.0, 2.0) : SVector{3, Float64}(5.0, 2.0, 1.0)

    if D == 2
        wall_pos = [SVector{2, Float64}(i * 0.02, -l * 0.02) + offset for l in 0:1 for i in 0:11]
        fluid_pos = [SVector{2, Float64}(i * 0.02, k * 0.02) + offset for k in 1:4 for i in 2:9]
    else
        wall_pos = [SVector{3, Float64}(i * 0.02, j * 0.02, -l * 0.02) + offset for l in 0:1 for j in 0:5 for i in 0:5]
        fluid_pos = [SVector{3, Float64}(i * 0.02, j * 0.02, k * 0.02) + offset for k in 1:3 for j in 1:4 for i in 1:4]
    end

    g_wall = SPHGeometry{D, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed)
    g_fluid = SPHGeometry{D, T}(fluid_pos; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid)
    geom = [g_wall, g_fluid]

    meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "LiveViewerTest_$(D)D",
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = false,
        GPUOriginShift = true,
        GPUAsyncOutput = true,
        GPUDeterministicSort = true,
    )
    particles = AllocateDataStructures(geom, meta)
    logger = SimulationLogger(save_dir)
    return (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kernel,
              SimLogger = logger, SimParticles = particles,
              SimViscosity = ArtificialViscosity(α = 0.05),
              SimDensityDiffusion = LinearDensityDiffusion(),
              SimTimeStepping = SymplecticTimeStepping())
end

@testset "LiveViewer WebGPU Server & GPU Streaming" begin
    @testset "HTTP static assets, status API & traversal protection" begin
        v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
        try
            @test isopen(v)
            st = live_viewer_stats(v)
            @test st.running
            @test st.port > 0
            @test st.connected_clients == 0
            @test startswith(live_viewer_url(v), "http://127.0.0.1:$(st.port)/")

            r_html = _http_get("127.0.0.1", st.port, "/")
            @test occursin("200 OK", r_html.status)
            @test occursin("text/html", r_html.headers["content-type"])
            @test occursin("SPHExampleGPU", String(r_html.body))

            r_js = _http_get("127.0.0.1", st.port, "/app.js")
            @test occursin("200 OK", r_js.status)
            @test occursin("javascript", r_js.headers["content-type"])
            @test occursin("WebGPURenderer", String(r_js.body))

            r_wgsl = _http_get("127.0.0.1", st.port, "/shaders.wgsl")
            @test occursin("200 OK", r_wgsl.status)
            wgsl_src = String(r_wgsl.body)
            @test occursin("vs_particle", wgsl_src)
            @test occursin("fs_particle", wgsl_src)
            @test !occursin("    meta: u32", wgsl_src)

            r_css = _http_get("127.0.0.1", st.port, "/styles.css")
            @test occursin("200 OK", r_css.status)
            @test occursin("text/css", r_css.headers["content-type"])

            r_api = _http_get("127.0.0.1", st.port, "/api/status")
            @test occursin("200 OK", r_api.status)
            @test occursin("application/json", r_api.headers["content-type"])
            @test occursin("\"running\":true", String(r_api.body))

            r_trav = _http_get("127.0.0.1", st.port, "/../Project.toml")
            @test occursin("403 Forbidden", r_trav.status)

            r_404 = _http_get("127.0.0.1", st.port, "/does_not_exist.xyz")
            @test occursin("404 Not Found", r_404.status)
        finally
            close(v)
        end
        @test !isopen(v)
    end

    @testset "WebSocket RFC 6455 handshake & control messages" begin
        v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
        try
            port = live_viewer_stats(v).port
            ws = _ws_connect("127.0.0.1", port)
            try
                @test occursin("101 Switching Protocols", ws.status)
                @test ws.headers["sec-websocket-accept"] == ws.expected_accept

                f_hello = _ws_read_frame(ws.sock)
                @test f_hello.opcode == 0x01
                hello_str = String(f_hello.payload)
                @test occursin("\"type\":\"hello\"", hello_str)

                # Test masked ping -> pong JSON control message
                _ws_send_masked_text(ws.sock, "{\"type\":\"ping\",\"t\":123.5}")
                f_pong = _ws_read_frame(ws.sock)
                @test f_pong.opcode == 0x01
                @test occursin("\"type\":\"pong\"", String(f_pong.payload))

                # Test client config update (paused = true)
                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":true,\"sendGrid\":true,\"maxFps\":15}")
                sleep(0.08)
                st = live_viewer_stats(v)
                @test st.connected_clients == 1
                @test st.active_clients == 0

                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":false,\"sendGrid\":true,\"maxFps\":60}")
                sleep(0.08)
                @test live_viewer_stats(v).active_clients == 1
            finally
                close(ws.sock)
            end
        finally
            close(v)
        end
    end

    if CUDA.functional()
        @testset "2D GPU RunSimulation live streaming & exact state parity" begin
            dir_ref = mktempdir()
            dir_live = mktempdir()
            kw_ref = _make_tiny_box_case(2, dir_ref; sim_time = 0.04, output_times = 0.01)
            kw_live = _make_tiny_box_case(2, dir_live; sim_time = 0.04, output_times = 0.01)

            res_ref = RunSimulation(; kw_ref...)

            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, max_fps = 60.0)
            received_text = String[]
            received_bin = Vector{UInt8}[]
            try
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                _ws_read_frame(ws.sock) # consume hello
                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":false,\"sendGrid\":true,\"maxFps\":60}")
                sleep(0.05)

                reader = @async begin
                    while isopen(ws.sock)
                        fr = try
                            _ws_read_frame(ws.sock)
                        catch
                            break
                        end
                        if fr.opcode == 0x01
                            push!(received_text, String(fr.payload))
                        elseif fr.opcode == 0x02
                            push!(received_bin, fr.payload)
                        elseif fr.opcode == 0x08
                            break
                        end
                    end
                end

                res_live = RunSimulation(; kw_live..., SimLiveViewer = v)

                # Wait briefly for final frames & sim_end to arrive over localhost
                t0 = time()
                while !any(s -> occursin("\"type\":\"sim_end\"", s), received_text) && (time() - t0) < 3.0
                    sleep(0.02)
                end
                close(ws.sock)
                wait(reader)

                # Exact solver parity: LiveViewer must not alter simulation physics or counts
                @test res_live.performance.steps == res_ref.performance.steps
                @test res_live.diagnostics.cell_list_rebuilds == res_ref.diagnostics.cell_list_rebuilds
                @test res_live.diagnostics.particle_count == res_ref.diagnostics.particle_count
                ord_ref = sortperm(kw_ref.SimParticles.ID)
                ord_live = sortperm(kw_live.SimParticles.ID)
                @test kw_live.SimParticles.Position[ord_live] == kw_ref.SimParticles.Position[ord_ref]
                @test kw_live.SimParticles.Velocity[ord_live] == kw_ref.SimParticles.Velocity[ord_ref]
                @test kw_live.SimParticles.Density[ord_live] == kw_ref.SimParticles.Density[ord_ref]

                # Verify protocol messages received
                @test any(s -> occursin("\"type\":\"sim_init\"", s) && occursin("LiveViewerTest_2D", s), received_text)
                @test any(s -> occursin("\"type\":\"sim_end\"", s) && occursin("\"status\":\"completed\"", s), received_text)
                @test length(received_bin) >= 2

                # Inspect final binary SPHV frame
                final_hdr = _parse_sphv_header(last(received_bin))
                @test final_hdr.magic == 0x53504856
                @test final_hdr.version == 1
                @test final_hdr.dims == 2
                @test final_hdr.particle_count == length(kw_live.SimParticles)
                @test final_hdr.total_particles == length(kw_live.SimParticles)
                @test final_hdr.stride == 1
                @test (final_hdr.flags & UInt32(1)) != 0 # FRAME_FLAG_FINAL
                # Origin shift (+5, +2) must be unshifted back into world coordinates!
                @test final_hdr.bmin[1] >= 4.9f0
                @test final_hdr.bmin[2] >= 1.9f0
                @test length(last(received_bin)) == 96 + Int(final_hdr.particle_count) * 32 + Int(final_hdr.grid_cell_count) * 16
            finally
                close(v)
            end
        end

        @testset "3D GPU RunSimulation with GPUPackVelRho & late-joining browser client" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(3, dir; sim_time = 0.03, output_times = 0.01)
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                # Run with ZERO clients connected (verifies zero-client fast path + final caching)
                res = RunSimulation(; kw..., SimLiveViewer = v)
                @test res.termination_reason == :completed
                sleep(0.05)

                # Connect a late-joining client AFTER completion and confirm full hydration
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                try
                    got_init = false
                    got_bin = false
                    got_end = false
                    bin_payload = UInt8[]
                    for _ in 1:6
                        fr = _ws_read_frame(ws.sock)
                        if fr.opcode == 0x01
                            txt = String(fr.payload)
                            occursin("\"type\":\"sim_init\"", txt) && (got_init = true)
                            occursin("\"type\":\"sim_end\"", txt) && (got_end = true)
                        elseif fr.opcode == 0x02
                            got_bin = true
                            bin_payload = fr.payload
                        end
                        got_init && got_bin && got_end && break
                    end
                    @test got_init
                    @test got_bin
                    @test got_end
                    hdr = _parse_sphv_header(bin_payload)
                    @test hdr.magic == 0x53504856
                    @test hdr.dims == 3
                    @test hdr.particle_count == length(kw.SimParticles)
                    @test hdr.bmin[1] >= 4.9f0 && hdr.bmin[2] >= 1.9f0 && hdr.bmin[3] >= 0.9f0
                finally
                    close(ws.sock)
                end
            finally
                close(v)
            end
        end
    end
end
