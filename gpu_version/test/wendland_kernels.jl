using Test
using StaticArrays
using LinearAlgebra
using SPHExampleGPU
using SPHExampleGPU.SPHKernels:
    has_radial_gradient,
    radial_gradient_factor,
    kernel_value_and_radial_factor,
    kernel_value_and_gradient

function _simpson(f, a, b, n=2000)
    h = (b - a) / n
    s = f(a) + f(b)
    for i in 1:n-1
        s += (isodd(i) ? 4.0 : 2.0) * f(a + i * h)
    end
    return s * h / 3.0
end

@testset "Wendland kernels (Wissing et al. 2026)" begin
    kernels = (
        WendlandC0(),
        WendlandC2(),
        WendlandC4(),
        WendlandC6(),
        WendlandCM05(),
        WendlandCM04(),
    )

    h = 0.05

    for k in kernels
        @testset "$(typeof(k))" begin
            k2 = SPHKernelInstance{2, Float64}(k; h = h)
            k3 = SPHKernelInstance{3, Float64}(k; h = h)
            k2_f32 = SPHKernelInstance{2, Float32}(k; h = Float32(h))
            k3_f32 = SPHKernelInstance{3, Float32}(k; h = Float32(h))

            @test k isa AbstractWendlandKernel
            @test has_radial_gradient(k2)
            @test has_radial_gradient(k3)

            # 2D and 3D normalization: int_0^{2h} W(r) dV == 1
            int2 = _simpson(r -> Wᵢⱼ(k2, r / h) * 2π * r, 0.0, 2h, 2000)
            int3 = _simpson(r -> Wᵢⱼ(k3, r / h) * 4π * r^2, 0.0, 2h, 2000)
            @test isapprox(int2, 1.0; atol = 1e-6)
            @test isapprox(int3, 1.0; atol = 1e-6)

            # Finite-difference gradient check
            eps = 1e-6 * h
            for q in (0.1, 0.5, 1.0, 1.5, 1.9)
                r = q * h
                x2 = SVector{2, Float64}(0.6 * r, 0.8 * r)
                g_an = ∇Wᵢⱼ(k2, q, x2)
                # Finite difference along radial direction
                dWdr_fd = (Wᵢⱼ(k2, (r + eps) / h) - Wᵢⱼ(k2, (r - eps) / h)) / (2 * eps)
                g_fd = dWdr_fd * (x2 / r)
                tol = k isa WendlandC0 ? 1e-3 : 1e-5
                @test isapprox(g_an, g_fd; rtol = tol, atol = 1e-6)

                # Fused value + gradient consistency
                val, grad = kernel_value_and_gradient(k2, q, x2)
                @test isapprox(val, Wᵢⱼ(k2, q); rtol = 1e-12)
                @test isapprox(grad, g_an; rtol = 1e-12)

                # Float32 finite check
                val32, fac32 = kernel_value_and_radial_factor(k2_f32, Float32(q), Float32(r))
                @test isfinite(val32) && isfinite(fac32)
                val32_3, fac32_3 = kernel_value_and_radial_factor(k3_f32, Float32(q), Float32(r))
                @test isfinite(val32_3) && isfinite(fac32_3)
            end

            # Boundary behavior at q = 0 and q = 2 (no NaN / Inf)
            for inst in (k2, k3, k2_f32, k3_f32)
                T = typeof(inst.h)
                D = inst === k2 || inst === k2_f32 ? 2 : 3
                z = zero(SVector{D, T})
                @test isfinite(Wᵢⱼ(inst, zero(T))) && Wᵢⱼ(inst, zero(T)) > zero(T)
                @test isfinite(Wᵢⱼ(inst, T(2))) && abs(Wᵢⱼ(inst, T(2))) < T(1e-6)
                @test all(isfinite, ∇Wᵢⱼ(inst, zero(T), z))
                @test all(isfinite, ∇Wᵢⱼ(inst, T(2), z))
                @test tensile_correction(inst, T(1), T(1000), T(1), T(1000), T(0.5), T(0.01)) == zero(T)
            end
        end
    end
end
