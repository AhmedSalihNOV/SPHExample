module ConsistentShiftingTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra
using Statistics
using StructArrays: StructArray

@testset "ConsistentShifting type parameters and validation" begin
    @test ConsistentShifting <: ShiftingMode
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_fraction(ConsistentShifting) == 0.5
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_strength(ConsistentShifting) == 2.0
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_repulsion(ConsistentShifting) == 0.2
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_free_surface(ConsistentShifting) == true
    cs_custom = ConsistentShifting(0.25; strength = 1.5, repulsion = 0.0, free_surface = false)
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_fraction(typeof(cs_custom)) == 0.25
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_strength(typeof(cs_custom)) == 1.5
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_repulsion(typeof(cs_custom)) == 0.0
    @test SPHExampleGPU.SimulationMetaDataConfiguration.shifting_free_surface(typeof(cs_custom)) == false
    @test_throws ArgumentError ConsistentShifting(-0.1)
    @test_throws ArgumentError ConsistentShifting(0.5; strength = -1.0)
    @test_throws ArgumentError ConsistentShifting(0.5; repulsion = -0.1)

    # Closed-form symmetric 2x2 and 3x3 minimum eigenvalue parity against LinearAlgebra.eigmin.
    for (a11, a12, a22) in ((1.0, 0.0, 0.5), (0.8, 0.25, 0.6), (0.95, -0.1, 0.92))
        M = Symmetric([a11 a12; a12 a22])
        @test SPHExampleGPU.GPUKernels._sym_min_eigenvalue(SVector{3, Float64}(a11, a12, a22)) ≈ eigmin(M) atol = 1e-12
    end
    for (b11, b12, b13, b22, b23, b33) in (
            (1.0, 0.0, 0.0, 0.8, 0.0, 0.4),
            (0.9, 0.15, -0.08, 0.75, 0.12, 0.55),
            (1.02, -0.05, 0.03, 0.99, -0.04, 0.97))
        M = Symmetric([b11 b12 b13; b12 b22 b23; b13 b23 b33])
        @test SPHExampleGPU.GPUKernels._sym_min_eigenvalue(SVector{6, Float64}(b11, b12, b13, b22, b23, b33)) ≈ eigmin(M) atol = 1e-12
    end

    meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "ConsistentMeta",
        SaveLocation = tempdir(),
        GPUTensileInstabilityControl = true,
        GPURadialInteractions = true,
        GPUSymmetricInteractions = true,
        GPULanesPerParticle = 1,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
    )
    c = SimulationConstants{Float32}(2; dx = 0.02, c₀ = 20.0, g = 0.0)
    k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
    cfg = effective_configuration(meta, k, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
    @test !cfg.effective.symmetric_interactions
    @test !cfg.effective.fuse_predictor
    @test cfg.effective.fuse_corrector
    @test cfg.effective.tensile_instability_control
    meta_sym = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "ConsistentMetaSym",
        SaveLocation = tempdir(),
        TimeSteppingMode = SymplecticTimeStepping(),
        GPUTensileInstabilityControl = true,
        GPURadialInteractions = true,
        GPULanesPerParticle = 1,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
    )
    cfg_sym = effective_configuration(meta_sym, k, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
    @test cfg_sym.effective.fuse_predictor
    @test cfg_sym.effective.fuse_corrector
    meta_k4 = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "ConsistentMetaK4",
        SaveLocation = tempdir(),
        TimeSteppingMode = SymplecticTimeStepping(),
        GPULanesPerParticle = 4,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
    )
    cfg_k4 = effective_configuration(meta_k4, k, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
    @test !cfg_k4.effective.fuse_predictor
    @test !cfg_k4.effective.fuse_corrector
end

if CUDA.functional()
    @testset "ConsistentShifting exact ALE pair-flux parity (2D/3D, Float32/Float64, partitioned/unpartitioned)" begin
        for D in (2, 3), T in (Float32, Float64), partitioned in (false, true)
            c = SimulationConstants{T}(D; dx = T(0.05), ρ₀ = T(1000.0), c₀ = T(20.0), g = zero(T))
            k = SPHKernelInstance{D, T}(WendlandC2(); h = T(1.5 * 0.05))
            p1 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.50 : 0.50, D))
            p2 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.54 : 0.50, D))
            p3 = SVector{D, Float64}(ntuple(d -> d == 1 ? 0.46 : 0.50, D))
            v1 = SVector{D, T}(ntuple(d -> d == 1 ? T(0.8) : T(-0.2), D))
            v2 = SVector{D, T}(ntuple(d -> d == 1 ? T(-0.3) : T(0.5), D))
            v3 = zero(SVector{D, T})
            geom = [
                SPHGeometry{D, T}(Particles = particle_struct_array([p1, p2], c.ρ₀; Velocity = [v1, v2], Density = T[992, 1009]), GroupMarker = 1, Type = Fluid),
                SPHGeometry{D, T}(Particles = particle_struct_array([p3], c.ρ₀; Velocity = [v3], Density = T[1004]), GroupMarker = 2, Type = Fixed),
            ]
            CSNoFS = typeof(ConsistentShifting(0.5; strength = 2.0, repulsion = 0.2, free_surface = false))
            meta = SimulationMetaData{D, T, CSNoFS, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "ALEPair",
                SaveLocation = tempdir(),
                GPUPartitionedCellList = partitioned,
                GPUBoundaryForces = false,
                GPUInteractionFastMath = false,
                GPUDoublePosition = true,
            )
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host, meta)
            cl = CellListWorkspace{D, Float64}(length(gpu); reach = 1, x_reach = 1, partitioned = partitioned)
            sup = GPUSupportArrays{D, T}(gpu, meta; kernel = k, partitioned_images = false)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)

            typ = Array(gpu.Type)
            sv_host = [typ[i] == Fluid ? SVector{D, T}(ntuple(d -> T(0.15 * i - 0.05 * d), D)) : zero(SVector{D, T}) for i in eachindex(typ)]
            copyto!(sup.ShiftVelocity, sv_host)

            function eval_pair(sv_arg)
                fill!(gpu.Acceleration, zero(SVector{D, T}))
                fill!(sup.dρdtI, zero(T))
                fill!(sup.∇Cᵢ, zero(SVector{D, T}))
                launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient,
                    sup.∇Cᵢ, sup.∇◌rᵢ, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl),
                    HostStep(T(0.001), zero(T)),
                    ZeroDensityDiffusion(), ZeroViscosity(), k, c, Val(false), Val(CSNoFS);
                    lanes = Val(1), boundary_forces = Val(false), fastmath = false,
                    pos_cells = sup.PosCells,
                    wall_cell_start = partitioned ? SPHExampleGPU.GPUCellGrid.wall_cell_start(cl) : nothing,
                    wall_row_mask = partitioned ? SPHExampleGPU.GPUCellGrid.wall_row_mask(cl) : nothing,
                    n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
                    n_fluid = partitioned ? cl.n_fluid : nothing,
                    tensile_instability_control = Val(true),
                    shift_velocity = sv_arg,
                )
                return Array(sup.dρdtI), Array(gpu.Acceleration), Array(sup.∇Cᵢ)
            end

            dr_base, acc_base, gc_base = eval_pair(nothing)
            dr_ale, acc_ale, gc_ale = eval_pair(sup.ShiftVelocity)

            pos = Array(gpu.Position)
            vel = Array(gpu.Velocity)
            rho = Array(gpu.Density)
            inv_W_dx = inv(Wᵢⱼ(k, c.dx * k.h⁻¹))
            tol = T === Float32 ? 1e-4 : 1e-11
            for i in eachindex(pos)
                @test gc_ale[i] ≈ gc_base[i] rtol = tol atol = tol
                if typ[i] == Fluid
                    d_dr = zero(T)
                    d_acc = zero(SVector{D, T})
                    gc_ref = zero(SVector{D, T})
                    for j in eachindex(pos)
                        i == j && continue
                        xij = SVector{D, T}(pos[i] - pos[j])
                        d2 = dot(xij, xij)
                        0 < d2 <= k.H² || continue
                        q = sqrt(d2) * k.h⁻¹
                        gW = ∇Wᵢⱼ(k, q, xij)
                        Vj = c.m₀ / rho[j]
                        wr = Wᵢⱼ(k, q) * inv_W_dx
                        gc_ref += ((one(T) + T(0.2) * wr^4) * Vj) * gW
                        d_dr += (rho[i] * dot(sv_host[i] - sv_host[j], gW) + dot(rho[j] * sv_host[j] + rho[i] * sv_host[i], gW)) * Vj
                        d_acc += (c.m₀ / rho[i]) * (vel[j] - vel[i]) * dot(sv_host[j], gW)
                    end
                    @test gc_ale[i] ≈ gc_ref rtol = tol atol = tol
                    @test (dr_ale[i] - dr_base[i]) ≈ d_dr rtol = tol atol = tol
                    @test (acc_ale[i] - acc_base[i]) ≈ d_acc rtol = tol atol = tol
                else
                    # Wall targets keep standard Lagrangian continuity and forces.
                    @test dr_ale[i] == dr_base[i]
                    @test acc_ale[i] == acc_base[i]
                end
            end
        end
    end

    @testset "ConsistentShifting eliminates density pumping on periodic Taylor-Green vortex (Symplectic & SingleNeighbor)" begin
        N = 40; dx = 1.0 / N; ρ0 = 1000.0; c0 = 10.0; ν = 0.01; T_end = 0.5
        pos = SVector{2, Float64}[]; vel = SVector{2, Float32}[]; rho = Float32[]
        for j in 0:N-1, i in 0:N-1
            x = (i + 0.5) * dx; y = (j + 0.5) * dx
            u = sin(2π * x) * cos(2π * y); v = -cos(2π * x) * sin(2π * y)
            p = 0.25 * ρ0 * (cos(4π * x) + cos(4π * y))
            push!(pos, SVector(x, y)); push!(vel, SVector{2, Float32}(u, v))
            push!(rho, Float32(ρ0 * (1.0 + 7.0 * p / (ρ0 * c0^2))^(1 / 7)))
        end
        c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = ρ0, g = 0.0, c₀ = c0, δᵩ = 0.1, CFL = 0.2)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(2.0 * dx))
        geom = [SPHGeometry{2, Float32}(Particles = particle_struct_array(pos, c.ρ₀; Velocity = vel, Density = rho), GroupMarker = 1, Type = Fluid)]

        function run_case(::Type{S}, scheme; use_graph::Bool = true, use_images::Bool = true) where {S <: ShiftingMode}
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, S, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "CSRun", SaveLocation = save, SimulationTime = T_end, OutputTimes = T_end,
                    Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)), GPUDoublePosition = true,
                    GPUTensileInstabilityControl = (S <: ConsistentShifting),
                    GPUPeriodicImages = use_images, GPUUseGraph = use_graph,
                    VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
                )
                host = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(save)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = ν),
                            SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(), SimTimeStepping = scheme)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                pts = res.final_state.particles
                p_vals = [Float64(EquationOfStateGamma7(r, c.c₀, c.ρ₀)) for r in pts.Density]
                p_ex = [0.25 * ρ0 * (cos(4π * p[1]) + cos(4π * p[2])) * exp(-16π^2 * ν * T_end) for p in pts.Position]
                return (; res, mean_rho = mean(Float64, pts.Density), p_rmse = sqrt(mean((p_vals .- p_ex) .^ 2)))
            end
        end

        planar = run_case(PlanarShifting, SymplecticTimeStepping())
        ale_sym = run_case(ConsistentShifting, SymplecticTimeStepping(); use_graph = true, use_images = true)
        ale_nograph = run_case(ConsistentShifting, SymplecticTimeStepping(); use_graph = false, use_images = true)
        ale_sn = run_case(ConsistentShifting, SingleNeighborTimeStepping(); use_graph = true, use_images = true)

        @test ale_sym.res.final_state.complete && ale_sym.res.diagnostics.frozen_particles == 0
        @test ale_nograph.res.final_state.complete && ale_sn.res.final_state.complete
        # Consistent ALE shifting collapses density pumping and pressure RMSE by >3x vs PlanarShifting.
        @test abs(ale_sym.mean_rho - ρ0) < 0.25 * abs(planar.mean_rho - ρ0)
        @test ale_sym.p_rmse < 0.35 * planar.p_rmse
        @test ale_nograph.mean_rho == ale_sym.mean_rho
        @test abs(ale_sn.mean_rho - ρ0) < 0.35 * abs(planar.mean_rho - ρ0)

        # DualSPHysicsSymplectic must reject ConsistentShifting explicitly.
        mktempdir() do save
            meta_dual = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CSDualReject", SaveLocation = save, SimulationTime = 0.01, OutputTimes = 0.01,
                VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
            )
            host_dual = AllocateDataStructures(geom, meta_dual)
            logger_dual = SimulationLogger(save)
            try
                @test_throws ArgumentError RunSimulation(SimGeometry = geom, SimMetaData = meta_dual, SimConstants = c, SimKernel = k,
                    SimLogger = logger_dual, SimParticles = host_dual, SimViscosity = Laminar(ν₀ = ν),
                    SimDensityDiffusion = ZeroDensityDiffusion(), SimTimeStepping = DualSPHysicsSymplectic())
            finally
                isopen(logger_dual.LoggerIo) && close(logger_dual.LoggerIo)
            end
        end
    end

    @testset "ConsistentShifting free-surface normal projection (Sun et al. 2019 Eq. 20–21)" begin
        # 2D slab of fluid above a 4-layer solid floor plus one isolated splash particle in air.
        dx = 0.02
        c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, c₀ = 20.0, g = 9.81, δᵩ = 0.1)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
        wall_pos = SVector{2, Float64}[]
        fluid_pos = SVector{2, Float64}[]
        for j in -4:-1, i in 0:24
            push!(wall_pos, SVector(i * dx, j * dx))
        end
        for j in 0:12, i in 0:24
            # Slight horizontal perturbation at the top free surface to produce non-zero tangential ∇C.
            xoff = (j == 12 && i == 12) ? 0.25 * dx : 0.0
            push!(fluid_pos, SVector(i * dx + xoff, j * dx))
        end
        # Isolated splash particle high above the free surface (no neighbors within H).
        splash_pos = SVector(12 * dx, 25 * dx)
        push!(fluid_pos, splash_pos)

        geom = [
            SPHGeometry{2, Float32}(Particles = particle_struct_array(fluid_pos, c.ρ₀), GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(Particles = particle_struct_array(wall_pos, c.ρ₀), GroupMarker = 2, Type = Fixed),
        ]
        CSNoFS = typeof(ConsistentShifting(0.5; strength = 2.0, repulsion = 0.2, free_surface = false))
        for partitioned in (false, true)
            meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CSFreeSurface", SaveLocation = tempdir(),
                GPUPartitionedCellList = partitioned, GPUBoundaryForces = false, GPUDoublePosition = true,
            )
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host, meta)
            cl = CellListWorkspace{2, Float64}(length(gpu); reach = 1, x_reach = 1, partitioned = partitioned)
            sup = GPUSupportArrays{2, Float32}(gpu, meta; kernel = k, partitioned_images = false)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)

            function eval_gc(::Type{S}) where {S}
                fill!(sup.∇Cᵢ, zero(SVector{2, Float32}))
                launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient,
                    sup.∇Cᵢ, sup.∇◌rᵢ, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl),
                    HostStep(Float32(0.0005), 0.0),
                    ZeroDensityDiffusion(), ZeroViscosity(), k, c, Val(false), Val(S);
                    lanes = Val(1), boundary_forces = Val(false), pos_cells = sup.PosCells,
                    wall_cell_start = partitioned ? SPHExampleGPU.GPUCellGrid.wall_cell_start(cl) : nothing,
                    wall_row_mask = partitioned ? SPHExampleGPU.GPUCellGrid.wall_row_mask(cl) : nothing,
                    n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
                    n_fluid = partitioned ? cl.n_fluid : nothing,
                    shift_velocity = sup.ShiftVelocity,
                )
                return Array(sup.∇Cᵢ)
            end

            gc_fs = eval_gc(ConsistentShifting)
            gc_raw = eval_gc(CSNoFS)
            pos = Array(gpu.Position)
            typ = Array(gpu.Type)

            # Find representative particles: deep interior (>H from floor), wall-adjacent, flat top free-surface, perturbed free-surface, splash.
            idx_int = findfirst(i -> typ[i] == Fluid && abs(pos[i][1] - 12 * dx) < 1e-6 && abs(pos[i][2] - 6 * dx) < 1e-6, eachindex(pos))
            idx_wall_adj = findfirst(i -> typ[i] == Fluid && abs(pos[i][1] - 12 * dx) < 1e-6 && abs(pos[i][2] - 2 * dx) < 1e-6, eachindex(pos))
            idx_top = findfirst(i -> typ[i] == Fluid && abs(pos[i][1] - 10 * dx) < 1e-6 && abs(pos[i][2] - 12 * dx) < 1e-6, eachindex(pos))
            idx_pert = findfirst(i -> typ[i] == Fluid && abs(pos[i][1] - 12.25 * dx) < 1e-6 && abs(pos[i][2] - 12 * dx) < 1e-6, eachindex(pos))
            idx_splash = findfirst(i -> typ[i] == Fluid && abs(pos[i][2] - 25 * dx) < 1e-6, eachindex(pos))

            # Deep interior particle is unmodified (within Float32 FMA roundoff); wall-adjacent interior particle cannot shift into wall.
            @test gc_fs[idx_int] ≈ gc_raw[idx_int] atol = 1e-5
            @test gc_fs[idx_wall_adj] ≈ gc_raw[idx_wall_adj] atol = 1e-5
            @test gc_fs[idx_wall_adj][2] <= 1e-5
            # Raw ∇C on top free surface has a large spurious normal component (y < 0); projection eliminates it.
            @test abs(gc_raw[idx_top][2]) > 5.0
            @test abs(gc_fs[idx_top][2]) < 1e-3 * abs(gc_raw[idx_top][2])
            # Perturbed free-surface particle retains tangential shifting along x while killing spurious normal y.
            @test abs(gc_fs[idx_pert][1]) > 0.5 * abs(gc_raw[idx_pert][1])
            @test abs(gc_fs[idx_pert][2]) < 0.05 * abs(gc_raw[idx_pert][2])
            # Isolated splash particle has zero shifting.
            @test gc_fs[idx_splash] == zero(SVector{2, Float32})
        end

        # End-to-end 2D free-surface dam-break smoke run with ConsistentShifting (default free_surface=true) + TIC.
        mktempdir() do save
            dx_db = 0.02
            c_db = SimulationConstants{Float32}(2; dx = dx_db, ρ₀ = 1000.0, c₀ = 20.0, g = 9.81, δᵩ = 0.1, CFL = 0.2)
            k_db = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx_db))
            w_pts = SVector{2, Float64}[]
            f_pts = SVector{2, Float64}[]
            for j in -3:-1, i in -3:33; push!(w_pts, SVector(i * dx_db, j * dx_db)); end
            for j in 0:20, i in -3:-1; push!(w_pts, SVector(i * dx_db, j * dx_db)); end
            for j in 0:20, i in 31:33; push!(w_pts, SVector(i * dx_db, j * dx_db)); end
            for j in 0:14, i in 0:14; push!(f_pts, SVector(i * dx_db, j * dx_db)); end
            geom_db = [
                SPHGeometry{2, Float32}(Particles = particle_struct_array(f_pts, c_db.ρ₀), GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(Particles = particle_struct_array(w_pts, c_db.ρ₀), GroupMarker = 2, Type = Fixed),
            ]
            meta_db = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CSDamBreak", SaveLocation = save, SimulationTime = 0.15, OutputTimes = 0.15,
                GPUTensileInstabilityControl = true, GPUDoublePosition = true, GPUUseGraph = true,
                VisualizeInParaview = false, OpenLogFile = false, ExportSingleVTKHDF = false,
            )
            host_db = AllocateDataStructures(geom_db, meta_db)
            logger_db = SimulationLogger(save)
            res_db = try
                redirect_stdout(devnull) do
                    RunSimulation(SimGeometry = geom_db, SimMetaData = meta_db, SimConstants = c_db, SimKernel = k_db,
                        SimLogger = logger_db, SimParticles = host_db, SimViscosity = ArtificialViscosity(α = 0.02),
                        SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping())
                end
            finally
                isopen(logger_db.LoggerIo) && close(logger_db.LoggerIo)
            end
            pts = res_db.final_state.particles
            fluid_mask = pts.Type .== Fluid
            @test res_db.final_state.complete
            @test res_db.diagnostics.frozen_particles == 0
            @test all(isfinite, pts.Density)
            @test 950.0 < mean(Float64, pts.Density[fluid_mask]) < 1050.0
        end

        # 3D free-surface normal projection check (interior exact, free-surface normal eliminated, splash zeroed).
        dx3 = 0.04
        c3 = SimulationConstants{Float32}(3; dx = dx3, ρ₀ = 1000.0, c₀ = 20.0, g = 9.81, δᵩ = 0.1)
        k3 = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(1.5 * dx3))
        w3 = SVector{3, Float64}[]; f3 = SVector{3, Float64}[]
        for kz in -3:-1, j in 0:10, i in 0:10; push!(w3, SVector(i * dx3, j * dx3, kz * dx3)); end
        for kz in 0:8, j in 0:10, i in 0:10
            xoff = (kz == 8 && i == 5 && j == 5) ? 0.25 * dx3 : 0.0
            push!(f3, SVector(i * dx3 + xoff, j * dx3, kz * dx3))
        end
        push!(f3, SVector(5 * dx3, 5 * dx3, 20 * dx3))
        geom3 = [
            SPHGeometry{3, Float32}(Particles = particle_struct_array(f3, c3.ρ₀), GroupMarker = 1, Type = Fluid),
            SPHGeometry{3, Float32}(Particles = particle_struct_array(w3, c3.ρ₀), GroupMarker = 2, Type = Fixed),
        ]
        meta3 = SimulationMetaData{3, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "CS3DFS", SaveLocation = tempdir(),
            GPUPartitionedCellList = true, GPUBoundaryForces = false, GPUDoublePosition = true,
        )
        host3 = AllocateDataStructures(geom3, meta3)
        gpu3 = upload_particles(host3, meta3)
        cl3 = CellListWorkspace{3, Float64}(length(gpu3); reach = 1, x_reach = 1, partitioned = true)
        sup3 = GPUSupportArrays{3, Float32}(gpu3, meta3; kernel = k3, partitioned_images = false)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu3, cl3, k3.H⁻¹; support = sup3, constants = c3, kernel = k3)
        function eval3d(::Type{S}) where {S}
            fill!(sup3.∇Cᵢ, zero(SVector{3, Float32}))
            launch_interactions!(
                sup3.dρdtI, gpu3.Acceleration, gpu3.Kernel, gpu3.KernelGradient,
                sup3.∇Cᵢ, sup3.∇◌rᵢ, gpu3.Position, gpu3.Density, gpu3.Velocity, gpu3.Type,
                cl3.CellStart, gpu3.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl3),
                HostStep(Float32(0.0005), 0.0),
                ZeroDensityDiffusion(), ZeroViscosity(), k3, c3, Val(false), Val(S);
                lanes = Val(1), boundary_forces = Val(false), pos_cells = sup3.PosCells,
                wall_cell_start = SPHExampleGPU.GPUCellGrid.wall_cell_start(cl3),
                wall_row_mask = SPHExampleGPU.GPUCellGrid.wall_row_mask(cl3),
                n_fluid_dev = cl3.n_fluid_dev, n_fluid = cl3.n_fluid,
                shift_velocity = sup3.ShiftVelocity,
            )
            return Array(sup3.∇Cᵢ)
        end
        gc3_fs = eval3d(ConsistentShifting); gc3_raw = eval3d(CSNoFS)
        pos3 = Array(gpu3.Position); typ3 = Array(gpu3.Type)
        i3_int = findfirst(i -> typ3[i] == Fluid && norm(pos3[i] - SVector(5 * dx3, 5 * dx3, 4 * dx3)) < 1e-6, eachindex(pos3))
        i3_top = findfirst(i -> typ3[i] == Fluid && norm(pos3[i] - SVector(4 * dx3, 5 * dx3, 8 * dx3)) < 1e-6, eachindex(pos3))
        i3_prt = findfirst(i -> typ3[i] == Fluid && norm(pos3[i] - SVector(5.25 * dx3, 5 * dx3, 8 * dx3)) < 1e-6, eachindex(pos3))
        i3_spl = findfirst(i -> typ3[i] == Fluid && pos3[i][3] > 15 * dx3, eachindex(pos3))
        @test gc3_fs[i3_int] ≈ gc3_raw[i3_int] atol = 1e-5
        @test abs(gc3_raw[i3_top][3]) > 3.0
        @test abs(gc3_fs[i3_top][3]) < 1e-3 * abs(gc3_raw[i3_top][3])
        @test abs(gc3_fs[i3_prt][1]) > 0.5 * abs(gc3_raw[i3_prt][1])
        @test abs(gc3_fs[i3_prt][3]) < 0.05 * abs(gc3_raw[i3_prt][3])
        @test gc3_fs[i3_spl] == zero(SVector{3, Float32})
    end

    @testset "ConsistentShifting + TIC unified dispatch and fused predictor/corrector parity" begin
        c = SimulationConstants{Float32}(2; dx = 0.02, ρ₀ = 1000.0, g = 9.81, c₀ = 35.0, δᵩ = 0.1, CFL = 0.3)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
        walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]
        for j in -2:14, i in -2:22
            p = SVector((i + 0.5) * 0.02, (j + 0.5) * 0.02)
            if i < 0 || i >= 20 || j < 0
                push!(walls, p)
            elseif i < 12 && j < 10
                push!(fluid, p)
            end
        end
        wg = [2 * SVector(clamp(p[1], 0.0, 20 * 0.02), max(p[2], 0.0)) - p for p in walls]
        Tank = SPHGeometry{2, Float32}(Particles = StructArray((; Position = walls,
            Density = fill(c.ρ₀, length(walls)), GhostPoints = wg,
            GhostNormals = SVector{2, Float32}.(wg .- walls))), GroupMarker = 1, Type = Fixed)
        Water = SPHGeometry{2, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid)
        geom = [Tank, Water]

        function run_cs_case(bmode, scheme; fp::Bool, fc::Bool)
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, bmode, NoLog}(
                    SimulationName = "CSOptB", SaveLocation = save, SimulationTime = 0.015,
                    OutputTimes = 0.015, OutputVariables = String[], GPUDoublePosition = false,
                    GPURadialInteractions = true, GPUTensileInstabilityControl = true,
                    GPULanesPerParticle = 1, GPUFusePredictor = fp, GPUFuseCorrector = fc,
                    GPUBoundaryForces = false, ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    res = redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = ArtificialViscosity(),
                            SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = scheme)
                    end
                    return host, meta.Iteration, res.configuration.effective
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
            end
        end

        for (bmode, scheme) in ((NoMDBC, SymplecticTimeStepping()),
                                (NoMDBC, SingleNeighborTimeStepping()),
                                (UpdatedMDBC, SymplecticTimeStepping()))
            hu, su, cu = run_cs_case(bmode, scheme; fp = false, fc = false)
            hf, sf, cf = run_cs_case(bmode, scheme; fp = true,  fc = true)
            @test !cu.fuse_predictor && !cu.fuse_corrector
            @test cf.fuse_corrector && cf.tensile_instability_control
            @test (scheme isa SymplecticTimeStepping) == cf.fuse_predictor
            @test su == sf
            i1 = sortperm(hu.ID); i2 = sortperm(hf.ID)
            @test maximum(i -> norm(hu.Position[i1[i]] - hf.Position[i2[i]]), eachindex(i1)) < 1e-4
            @test maximum(i -> abs(hu.Density[i1[i]] - hf.Density[i2[i]]), eachindex(i1)) < 2e-1
        end
    end
end

end
