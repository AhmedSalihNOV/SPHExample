using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra

@testset "Taylor 7th-root density diffusion models" begin
    @testset "Scalar polynomial accuracy and guarded fallback" begin
        for T in (Float32, Float64)
            for u in T[-0.05, -0.02, -0.01, -1e-4, 0.0, 1e-4, 0.01, 0.02, 0.05]
                exact = (1.0 + Float64(u))^(1.0 / 7.0) - 1.0
                approx = taylor_root7_minus_one(u)
                tol = abs(u) <= 0.01 ? (T === Float32 ? 2e-7 : 1e-9) : (T === Float32 ? 5e-7 : 3e-7)
                @test abs(Float64(approx) - exact) <= tol
            end
            # Fallback outside |u| <= 0.05
            ρ₀ = T(1000.0)
            invCb = T(1.0 / 150000.0)
            for u_big in T[-0.25, -0.08, 0.08, 0.35]
                P = u_big / invCb
                ref = InverseHydrostaticEquationOfState(ρ₀, P, invCb)
                val = TaylorInverseHydrostaticEquationOfState(ρ₀, P, invCb)
                @test val == ref
            end
        end
    end

    @testset "Effective configuration reporting" begin
        consts = SimulationConstants{Float32}(3; dx = 0.02, c₀ = 33.14, α = 0.1, CFL = 0.2)
        kern = SPHKernelInstance{3, Float32}(WendlandC2(); dx = consts.dx)
        meta = SimulationMetaData{3, Float32}(SimulationName = "TaylorCfg", SaveLocation = tempdir())
        c_ti = effective_configuration(meta, kern, TaylorFourtakasDensityDiffusion(), ArtificialViscosity(); particle_count = 1000)
        @test c_ti.effective.density_diffusion_model === TaylorFourtakasDensityDiffusion
        @test c_ti.effective.density_diffusion_operator === :taylor_fourtakas_inner
        c_tf = effective_configuration(meta, kern, TaylorFourtakasDensityDiffusion(; full = true), ArtificialViscosity(); particle_count = 1000)
        @test c_tf.effective.density_diffusion_operator === :taylor_fourtakas_full
        c_tc = effective_configuration(meta, kern, TaylorComplexDensityDiffusion(), ArtificialViscosity(); particle_count = 1000)
        @test c_tc.effective.density_diffusion_model === TaylorComplexDensityDiffusion
        @test c_tc.effective.density_diffusion_operator === :taylor_complex
    end

    @testset "Pair-level parity (including gamma != 7 fallback)" begin
        for T in (Float32, Float64)
            consts = SimulationConstants{T}(3; dx = 0.02, c₀ = 33.14, α = 0.1, CFL = 0.2)
            kern = SPHKernelInstance{3, T}(WendlandC2(); dx = consts.dx)
            x = SVector{3, T}(0.015, -0.01, 0.02)
            grad = ∇Wᵢⱼ(kern, norm(x) * kern.h⁻¹, x)
            d2 = dot(x, x)
            ρi = T(1002.5); ρj = T(999.2)
            types = [Fluid, Fluid]
            parts = (; Density = T[ρi, ρj])

            f_ref = compute_density_diffusion(FourtakasDensityDiffusion(), kern, consts, parts,
                x, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2, types)
            f_tay = compute_density_diffusion(TaylorFourtakasDensityDiffusion(), kern, consts, parts,
                x, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2, types)
            @test isapprox(f_tay[1], f_ref[1]; rtol = T === Float32 ? 2e-5 : 1e-9, atol = T === Float32 ? 1e-4 : 1e-9)
            @test isapprox(f_tay[2], f_ref[2]; rtol = T === Float32 ? 2e-5 : 1e-9, atol = T === Float32 ? 1e-4 : 1e-9)

            c_ref = compute_density_diffusion(ComplexDensityDiffusion(), kern, consts, parts,
                x, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2, types)
            c_tay = compute_density_diffusion(TaylorComplexDensityDiffusion(), kern, consts, parts,
                x, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2, types)
            @test isapprox(c_tay[1], c_ref[1]; rtol = T === Float32 ? 2e-5 : 1e-9, atol = T === Float32 ? 1e-4 : 1e-9)
            @test c_tay[2] == -c_tay[1]

            # Non-7 gamma must fall back to exact power in TaylorFourtakasDensityDiffusion
            consts_g5 = SimulationConstants{T}(3; dx = 0.02, c₀ = 33.14, α = 0.1, γ = 5, CFL = 0.2)
            g5_ref = compute_density_diffusion(FourtakasDensityDiffusion(), kern, consts_g5, parts,
                x, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2, types)
            g5_tay = compute_density_diffusion(TaylorFourtakasDensityDiffusion(), kern, consts_g5, parts,
                x, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2, types)
            @test g5_tay[1] == g5_ref[1]
            @test g5_tay[2] == g5_ref[2]
        end
    end

    if CUDA.functional()
        @testset "End-to-end 3D GPU RunSimulation parity" begin
            T = Float32
            consts = SimulationConstants{T}(3; dx = 0.02, c₀ = 33.14, α = 0.1, m₀ = 1000 * 0.02^3, CFL = 0.2)
            kern = SPHKernelInstance{3, T}(WendlandC2(); h = T(sqrt(3 * 0.02^2)))
            wall_pos = SVector{3, Float64}[SVector(x, y, z) for x in 0.0:0.02:0.12 for y in 0.0:0.02:0.12 for z in (-0.02, 0.0)]
            fluid_pos = SVector{3, Float64}[SVector(x, y, z) for x in 0.02:0.02:0.10 for y in 0.02:0.02:0.10 for z in 0.02:0.02:0.10]
            fluid_rho = hydrostatic_density(fluid_pos, consts)
            geom = [
                SPHGeometry{3, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]
            function run3d(diff_model; bf = false, r = 2)
                dir = mktempdir()
                meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "TaylorE2E", SaveLocation = dir,
                    SimulationTime = 0.015, OutputTimes = 0.015,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPUDoublePosition = false, GPUOriginShift = true,
                    GPUBoundaryForces = bf, GPUCellSubdivision = r, GPUXCellSubdivision = 4,
                    GPUSphericalRowClip = (r >= 2),
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = kern, SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = diff_model,
                    SimTimeStepping = SymplecticTimeStepping(),
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                return res
            end

            for (ref_m, tay_m, expected_op) in (
                (FourtakasDensityDiffusion(; full = false), TaylorFourtakasDensityDiffusion(; full = false), :taylor_fourtakas_inner),
                (FourtakasDensityDiffusion(; full = true),  TaylorFourtakasDensityDiffusion(; full = true),  :taylor_fourtakas_full),
                (ComplexDensityDiffusion(),                 TaylorComplexDensityDiffusion(),                 :taylor_complex),
            )
                rr = run3d(ref_m)
                rt = run3d(tay_m)
                @test rt.configuration.effective.density_diffusion_operator === expected_op
                @test rt.configuration.execution.graph_batches > 0
                @test rt.configuration.execution.graph_capture_failures == 0
                @test rt.performance.steps == rr.performance.steps
                pr = rr.final_state.particles; pt = rt.final_state.particles
                ir = sortperm(pr.ID); it = sortperm(pt.ID)
                @test pr.ID[ir] == pt.ID[it]
                @test maximum(k -> norm(pr.Position[ir[k]] - pt.Position[it[k]]), eachindex(ir)) < 1e-5
                @test maximum(k -> abs(pr.Density[ir[k]] - pt.Density[it[k]]), eachindex(ir)) < 2e-2
            end
        end
    end
end
