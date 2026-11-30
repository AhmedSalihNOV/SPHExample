using Test
using SPHExampleGPU
using CUDA
using LinearAlgebra
using StaticArrays

@testset "Combined kernel value and gradient" begin
    kernels = SPHExampleGPU.SPHKernels
    for T in (Float32, Float64), D in (2, 3), shape in (WendlandC2(), CubicSpline{T}())
        @testset "$T, $(D)D, $(typeof(shape))" begin
            kernel = SPHKernelInstance{D,T}(shape; h = T(0.037))
            qs = T[0, eps(T), 0.4, prevfloat(one(T)), 1, nextfloat(one(T)), prevfloat(T(2)), 2, T(2.5)]
            displacements = [SVector{D,T}(ntuple(i -> i == 1 ? q * kernel.h : zero(T), D)) for q in qs]
            evaluate = kernels.kernel_value_and_gradient
            host = evaluate.(Ref(kernel), qs, displacements)
            results = CUDA.functional() ?
                (host, Array(evaluate.(Ref(kernel), CuArray(qs), CuArray(displacements)))) : (host,)
            for result in results, (q, x, (value, gradient)) in zip(qs, displacements, result)
                @test isapprox(value, Wᵢⱼ(kernel, q); rtol = 8eps(T), atol = 0)
                @test isapprox(gradient[1], ∇Wᵢⱼ(kernel, q, x)[1]; rtol = 8eps(T), atol = 0)
                @test all(iszero, gradient[2:end])
                d = norm(x)
                v_d, g_d = evaluate(kernel, q, x, d)
                @test isapprox(v_d, value; rtol = 8eps(T), atol = 0)
                @test isapprox(g_d, gradient; rtol = 8eps(T), atol = 0)
                @test isapprox(∇Wᵢⱼ(kernel, q, x, d), ∇Wᵢⱼ(kernel, q, x); rtol = 8eps(T), atol = 0)
            end
            if shape isa WendlandC2
                @test isapprox(kernel.αD_grad, kernel.αD * T(5//8) * (kernel.h⁻¹ * kernel.h⁻¹); rtol = 4eps(T), atol = 0)
                @test isapprox(kernel.αD_grad_fused, kernel.αD * T(-5) * (kernel.h⁻¹ * kernel.h⁻¹); rtol = 4eps(T), atol = 0)
            end
        end
    end
end
