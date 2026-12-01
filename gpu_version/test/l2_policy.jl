using Test
using SPHExampleGPU
using SPHExampleGPU.GPUL2Policy
using SPHExampleGPU.GPUCellGrid: Pos4, Pos4PosView, AccRate, AccRateAccView
using CUDA
using StaticArrays

function _l2_policy_test_kernel!(y, x)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    if i <= length(y)
        @inbounds y[i] = x[i] + 1.0f0
    end
    return nothing
end

@testset "L2 Cache Persistence / Access Policy Windows" begin
    @testset "L2AccessPolicy validation and capabilities" begin
        p0 = L2AccessPolicy()
        @test p0.target === :none
        @test !GPUL2Policy.is_l2_policy_active(p0)
        @test !GPUL2Policy.is_l2_policy_active(nothing)

        for tgt in (:pairs, :vel_rho, :cell_start, :outputs_streaming)
            p = L2AccessPolicy(target = tgt, hit_ratio = 0.5, miss_streaming = true, set_aside_fraction = 0.5)
            @test p.target === tgt
            @test GPUL2Policy.is_l2_policy_active(p)
        end

        @test_throws ArgumentError L2AccessPolicy(target = :invalid)
        @test_throws ArgumentError L2AccessPolicy(target = :pairs, hit_ratio = -0.1)
        @test_throws ArgumentError L2AccessPolicy(target = :pairs, hit_ratio = 1.5)
        @test_throws ArgumentError L2AccessPolicy(target = :pairs, set_aside_fraction = -0.1)
        @test_throws ArgumentError L2AccessPolicy(target = :pairs, set_aside_fraction = 1.2)

        caps = l2_persistence_capabilities()
        @test caps.l2_bytes > 0
        if CUDA.capability(CUDA.device()) >= v"8.0"
            @test caps.supported
            @test caps.max_persist_bytes > 0
            @test caps.max_window_bytes > 0
        end
    end

    @testset "Window resolution across packed views and fluid prefix" begin
        pos4_raw = CuVector{Pos4{3, Float32}}(undef, 100)
        pos_view = Pos4PosView(pos4_raw)
        vr = CuVector{SPHExampleGPU.GPUCellGrid.VelRho{3, Float32}}(undef, 100)
        cs = CUDA.zeros(Int32, 64)
        ar_raw = CuVector{AccRate{3, Float32}}(undef, 100)
        acc_view = AccRateAccView(ar_raw)

        active_pairs = GPUL2Policy.ActiveL2Policy(L2AccessPolicy(target = :pairs), 512, 1024 * 1024)
        w_pairs = GPUL2Policy.resolve_l2_window(active_pairs, pos_view, nothing, vr, cs, acc_view, nothing)
        @test w_pairs !== nothing
        @test w_pairs.base_ptr == Ptr{Cvoid}(UInt(pointer(pos4_raw)))
        @test w_pairs.num_bytes == UInt64(sizeof(pos4_raw))
        @test isapprox(w_pairs.hitRatio, 512f0 / Float32(sizeof(pos4_raw)); rtol = 1f-5)
        @test w_pairs.hitProp == CUDA.CUDACore.CU_ACCESS_PROPERTY_PERSISTING
        @test w_pairs.missProp == CUDA.CUDACore.CU_ACCESS_PROPERTY_NORMAL

        active_fluid = GPUL2Policy.ActiveL2Policy(
            L2AccessPolicy(target = :pairs, fluid_prefix_only = true, miss_streaming = true), 1024, 1024 * 1024)
        w_fluid = GPUL2Policy.resolve_l2_window(active_fluid, pos_view, nothing, vr, cs, acc_view, nothing; n_fluid = 40)
        @test w_fluid !== nothing
        @test w_fluid.num_bytes == UInt64(40 * sizeof(Pos4{3, Float32}))
        @test w_fluid.hitRatio == 1.0f0
        @test w_fluid.missProp == CUDA.CUDACore.CU_ACCESS_PROPERTY_STREAMING

        active_stream = GPUL2Policy.ActiveL2Policy(L2AccessPolicy(target = :outputs_streaming), 0, 1024 * 1024)
        w_out = GPUL2Policy.resolve_l2_window(active_stream, pos_view, nothing, vr, cs, acc_view, nothing)
        @test w_out !== nothing
        @test w_out.base_ptr == Ptr{Cvoid}(UInt(pointer(ar_raw)))
        @test w_out.num_bytes == UInt64(sizeof(ar_raw))
        @test w_out.hitProp == CUDA.CUDACore.CU_ACCESS_PROPERTY_STREAMING
        @test w_out.missProp == CUDA.CUDACore.CU_ACCESS_PROPERTY_NORMAL
        @test GPUL2Policy.resolve_l2_window(active_stream, pos_view, nothing, vr, cs, acc_view, nothing; mdbc = true) === nothing
    end

    if l2_persistence_capabilities().supported
        @testset "CUDA Graph kernel-node accessPolicyWindow attachment and cleanup" begin
            CC = CUDA.CUDACore
            before = Ref{Csize_t}(0)
            CC.cuCtxGetLimit(before, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)

            active, saved = GPUL2Policy.activate_l2_set_aside!(L2AccessPolicy(target = :pairs, set_aside_fraction = 0.5))
            @test active !== nothing
            @test saved == before[]
            try
                cur = Ref{Csize_t}(0)
                CC.cuCtxGetLimit(cur, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
                # CUDA rounds requested persisting L2 size up to hardware L2 way granularity.
                @test cur[] >= Csize_t(active.set_aside_bytes)
                @test cur[] <= Csize_t(l2_persistence_capabilities().max_persist_bytes)

                x = CUDA.ones(Float32, 256)
                y = CUDA.zeros(Float32, 256)
                @cuda threads=128 blocks=2 _l2_policy_test_kernel!(y, x)
                CUDA.synchronize()

                win = GPUL2Policy.resolve_l2_window(active, x, nothing, nothing, nothing, y, nothing)
                @test win !== nothing
                s = CUDA.stream()
                graph = CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
                    GPUL2Policy.with_l2_window(s, win) do
                        @cuda threads=128 blocks=2 _l2_policy_test_kernel!(y, x)
                    end
                    @cuda threads=128 blocks=2 _l2_policy_test_kernel!(y, x)
                end

                n_nodes = Ref{Csize_t}(0)
                CC.cuGraphGetNodes(graph, C_NULL, n_nodes)
                nodes = Vector{CC.CUgraphNode}(undef, n_nodes[])
                CC.cuGraphGetNodes(graph, nodes, n_nodes)
                @test length(nodes) == 2

                out1 = Ref(GPUL2Policy.pack_access_policy(GPUL2Policy.RESET_ACCESS_WINDOW))
                out2 = Ref(GPUL2Policy.pack_access_policy(GPUL2Policy.RESET_ACCESS_WINDOW))
                CC.cuGraphKernelNodeGetAttribute(nodes[1], CC.CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW, out1)
                CC.cuGraphKernelNodeGetAttribute(nodes[2], CC.CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW, out2)
                w1 = out1[].accessPolicyWindow
                w2 = out2[].accessPolicyWindow
                # Identify pinned vs cleared node regardless of node array order
                pinned_nodes = filter(w -> w.num_bytes == UInt64(sizeof(x)), (w1, w2))
                cleared_nodes = filter(w -> w.num_bytes == UInt64(0), (w1, w2))
                @test length(pinned_nodes) == 1
                @test length(cleared_nodes) == 1
                @test pinned_nodes[1].base_ptr == Ptr{Cvoid}(UInt(pointer(x)))
                @test pinned_nodes[1].hitProp == CC.CU_ACCESS_PROPERTY_PERSISTING

                exec = CUDA.instantiate(graph)
                CUDA.launch(exec)
                CUDA.synchronize()
                @test Array(y)[1] == 2.0f0
            finally
                GPUL2Policy.restore_l2_set_aside!(saved)
            end

            after = Ref{Csize_t}(0)
            CC.cuCtxGetLimit(after, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
            @test after[] == before[]
        end

        @testset "End-to-end RunSimulation parity and limit restoration" begin
            CC = CUDA.CUDACore
            before = Ref{Csize_t}(0)
            CC.cuCtxGetLimit(before, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)

            dx = 0.02f0
            wall_pts = SVector{3, Float32}[]
            fluid_pts = SVector{3, Float32}[]
            for ix in 0:10, iy in 0:6, iz in 0:6
                if iz == 0 || ix == 0 || ix == 10 || iy == 0 || iy == 6
                    push!(wall_pts, SVector{3, Float32}(ix * dx, iy * dx, iz * dx))
                elseif ix <= 4 && iz <= 4
                    push!(fluid_pts, SVector{3, Float32}(ix * dx, iy * dx, iz * dx))
                end
            end

            function _run_mini(policy)
                save = mktempdir()
                logger = SimulationLogger(save)
                try
                    geom = [
                        SPHGeometry{3, Float32}(wall_pts; Density = 1000, GroupMarker = 1, Type = Fixed),
                        SPHGeometry{3, Float32}(fluid_pts; Density = 1000, GroupMarker = 2, Type = Fluid),
                    ]
                    consts = SimulationConstants{Float32}(dx = dx, c₀ = 25.0f0, α = 0.1f0, m₀ = 1000.0f0 * dx^3, CFL = 0.2f0)
                    meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "L2Mini", SaveLocation = save,
                        SimulationTime = 0.002f0, OutputTimes = 0.002f0,
                        VisualizeInParaview = false, OpenLogFile = false,
                        GPUUseGraph = true, GPUAsyncOutput = false,
                        GPUDoublePosition = false, GPUOriginShift = true,
                        GPUPackVelRho = true, GPUPartitionedCellList = true,
                    )
                    particles = AllocateDataStructures(geom, meta)
                    res = redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                            SimKernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(sqrt(3) * dx)),
                            SimLogger = logger, SimParticles = particles,
                            SimViscosity = ArtificialViscosity(),
                            SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(),
                            SimL2Policy = policy,
                        )
                    end
                    ord = sortperm(particles.ID)
                    return (; iters = meta.Iteration,
                              rebuilds = res.diagnostics.cell_list_rebuilds,
                              failures = res.configuration.execution.graph_capture_failures,
                              pos = copy(particles.Position[ord]),
                              rho = copy(particles.Density[ord]))
                finally
                    try close(logger.LoggerIo) catch end
                    try rm(save; recursive = true, force = true) catch end
                end
            end

            ref = _run_mini(nothing)
            @test ref.iters > 0
            @test ref.failures == 0

            for pol in (
                L2AccessPolicy(target = :pairs),
                L2AccessPolicy(target = :vel_rho, miss_streaming = true),
                L2AccessPolicy(target = :cell_start, set_aside_fraction = 0.5),
                L2AccessPolicy(target = :outputs_streaming),
            )
                got = _run_mini(pol)
                after = Ref{Csize_t}(0)
                CC.cuCtxGetLimit(after, CC.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
                @test after[] == before[]
                @test got.iters == ref.iters
                @test got.rebuilds == ref.rebuilds
                @test got.failures == 0
                @test got.pos == ref.pos
                @test got.rho == ref.rho
            end
        end
    end
end
