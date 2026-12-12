using Test
using SPHExampleGPU

@testset "dimension-aware simulation constants" begin
    for T in (Float32, Float64)
        legacy = SimulationConstants{T}()
        planar = @inferred SimulationConstants{T}(2)
        spatial = @inferred SimulationConstants{T}(3)
        @test planar === legacy
        @test planar.m₀ === T(1000 * 0.02^2)
        @test spatial.m₀ === T(1000 * 0.02^3)
        @test SimulationConstants{T}(Int32(3)) === spatial

        for D in (2, 3), (density, spacing) in ((1050, 0.03), (T(1017), T(0.04)))
            constants = @inferred SimulationConstants{T}(D; ρ₀ = density, dx = spacing,
                g = 0, c₀ = 30, γ = 5)
            @test constants isa SimulationConstants{T}
            @test constants.m₀ === T(density * spacing^D)
            @test constants.ρ₀ === T(density)
            @test constants.dx === T(spacing)
            @test constants.g === zero(T)
            @test constants.γ⁻¹ ≈ inv(constants.γ)
            @test constants.Cb ≈ constants.c₀^2 * constants.ρ₀ / constants.γ
            @test constants.Cb⁻¹ ≈ inv(constants.Cb)
            if D == 2
                @test constants === SimulationConstants{T}(; ρ₀ = density, dx = spacing,
                    g = 0, c₀ = 30, γ = 5)
            end

            explicit = SimulationConstants{T}(D; ρ₀ = density, dx = spacing, m₀ = 0.125,
                Cb = 120000, γ⁻¹ = 0.25)
            @test explicit.m₀ === T(0.125)
            @test explicit.Cb === T(120000)
            @test explicit.Cb⁻¹ ≈ inv(explicit.Cb)
            @test explicit.γ⁻¹ === T(0.25)
        end

        @test_throws MethodError SimulationConstants{T}(α = 0.02)
        @test_throws MethodError SimulationConstants{T}(ν₀ = 1e-6)
        @test_throws MethodError SimulationConstants{T}(BlinConstant = 0.0066)
        @test_throws MethodError SimulationConstants{T}(SmagorinskyConstant = 0.12)

        for D in (-1, 0, 1, 4)
            @test_throws ArgumentError SimulationConstants{T}(D)
            @test_throws ArgumentError SimulationConstants{T}(D; m₀ = 0.125)
        end
    end
end

@testset "viscosity model parameters" begin
    @test ArtificialViscosity() === ArtificialViscosity(0.01; boundary_factor = 1)
    @test ArtificialViscosity(0.02).α === 0.02
    @test ArtificialViscosity(α = 0.03).α === 0.03
    @test ArtificialViscosity(alpha = 0.04; boundary_factor = 0) === ArtificialViscosity(0.04; boundary_factor = 0)
    @test ArtificialViscosity(0).α === 0.0
    @test_throws ArgumentError ArtificialViscosity(-0.01)
    @test_throws ArgumentError ArtificialViscosity(NaN)
    @test_throws ArgumentError ArtificialViscosity(0.01; boundary_factor = -1)
    @test_throws ArgumentError ArtificialViscosity(α = 0.01, alpha = 0.02)

    @test Laminar() === Laminar(1e-6)
    @test Laminar(0.01).ν₀ === 0.01
    @test Laminar(ν₀ = 0.02).ν₀ === 0.02
    @test Laminar(ν = 0.03).ν₀ === 0.03
    @test Laminar(nu = 0.04).ν₀ === 0.04
    @test Laminar(0).ν₀ === 0.0
    @test_throws ArgumentError Laminar(-1e-6)
    @test_throws ArgumentError Laminar(Inf)
    @test_throws ArgumentError Laminar(ν₀ = 1e-6, nu = 1e-6)
    @test_throws ArgumentError Laminar(ν = 1e-6, nu = 1e-6)

    @test MonaghanGingold() === MonaghanGingold(1e-6)
    @test MonaghanGingold(0.01).ν₀ === 0.01
    @test MonaghanGingold(ν₀ = 0.02).ν₀ === 0.02
    @test MonaghanGingold(ν = 0.03).ν₀ === 0.03
    @test MonaghanGingold(nu = 0.04).ν₀ === 0.04
    @test MonaghanGingold(0).ν₀ === 0.0
    @test_throws ArgumentError MonaghanGingold(-1e-6)
    @test_throws ArgumentError MonaghanGingold(Inf)
    @test_throws ArgumentError MonaghanGingold(ν₀ = 1e-6, nu = 1e-6)

    for D in (2, 3)
        dx = 0.05
        c = SimulationConstants{Float64}(D; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 100.0)
        k = SPHKernelInstance{D, Float64}(WendlandC2(); h = 2.0 * dx)
        nu = 0.01
        m_mg = MonaghanGingold(nu)
        r = ceil(Int, k.H / dx) + 1
        acc_mg = zero(SPHExampleGPU.SVector{D, Float64})
        for idx in CartesianIndices(ntuple(_ -> -r:r, Val(D)))
            all(iszero, Tuple(idx)) && continue
            xj = SPHExampleGPU.SVector{D, Float64}(ntuple(d -> idx[d] * dx, Val(D)))
            xij = -xj
            d2 = sum(abs2, xij)
            (0 < d2 < k.H²) || continue
            gW = ∇Wᵢⱼ(k, sqrt(d2) * k.h⁻¹, xij)
            vj = SPHExampleGPU.SVector{D, Float64}(ntuple(d -> d == 1 ? 0.5 * xj[2]^2 : 0.0, Val(D)))
            vij = -vj
            p_mg, q_mg = compute_viscosity(m_mg, k, c, nothing, xij, vij, gW, d2, c.ρ₀, c.ρ₀, inv(c.ρ₀), inv(c.ρ₀), 1, 2)
            @test p_mg == -q_mg
            acc_mg += p_mg
        end
        @test isapprox(acc_mg[1], nu; rtol = 0.05)
        @test all(d -> isapprox(acc_mg[d], 0.0; atol = 1e-12), 2:D)
    end

    @test LaminarSPS() === LaminarSPS(1e-6, 0.12, 0.0066)
    @test LaminarSPS(5e-5).ν₀ === 5e-5
    @test LaminarSPS(nu = 5e-5, SmagorinskyConstant = 0.15, BlinConstant = 0.005) === LaminarSPS(5e-5, 0.15, 0.005)
    @test_throws ArgumentError LaminarSPS(-1e-6)
    @test_throws ArgumentError LaminarSPS(ν₀ = 1e-6, nu = 1e-6)
    @test_throws ArgumentError LaminarSPS(1e-6; SmagorinskyConstant = -0.1)
    @test_throws ArgumentError LaminarSPS(1e-6; BlinConstant = -0.1)

    for T in (Float32, Float64)
        constants = SimulationConstants{T}(2; dx = T(0.02), c₀ = T(35), m₀ = T(1000 * 0.02^2))
        kernel = SPHKernelInstance{2,T}(WendlandC2(); dx = constants.dx)
        x = SVector{2,T}(T(0.01), zero(T))
        v = SVector{2,T}(T(-1), T(0.5))
        grad = SVector{2,T}(T(-50), zero(T))
        d2 = sum(abs2, x)
        ρi, ρj = T(1005), T(995)

        f1, _ = compute_viscosity(ArtificialViscosity(0.02), kernel, constants, nothing, x, v, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2)
        f2, _ = compute_viscosity(ArtificialViscosity(0.04), kernel, constants, nothing, x, v, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2)
        @test f1 isa SVector{2,T}
        @test f2 ≈ 2 * f1

        l1, _ = compute_viscosity(Laminar(1e-4), kernel, constants, nothing, x, v, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2)
        l2, _ = compute_viscosity(Laminar(3e-4), kernel, constants, nothing, x, v, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2)
        @test l1 isa SVector{2,T}
        @test l2 ≈ 3 * l1

        s1, _ = compute_viscosity(LaminarSPS(1e-4), kernel, constants, nothing, x, v, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2)
        s2, _ = compute_viscosity(LaminarSPS(3e-4), kernel, constants, nothing, x, v, grad, d2, ρi, ρj, inv(ρi), inv(ρj), 1, 2)
        @test s1 isa SVector{2,T}
        @test s2 - s1 ≈ l2 - l1
    end
end
