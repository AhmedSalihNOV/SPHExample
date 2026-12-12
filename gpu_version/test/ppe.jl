using Test
using CUDA
using StaticArrays
using SPHExampleGPU
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!

@testset "GPU Matrix-Free PPE (ISPH)" begin
    @test CUDA.functional()

    dx = 0.05f0
    h = 1.5f0 * dx
    kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
    consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)

    # 2D closed box: interior fluid in [0, 1]^2 surrounded by 3 layers of boundary walls
    pos = SVector{2, Float32}[]
    vel = SVector{2, Float32}[]
    ptype = Int32[]
    for j in -3:23, i in -3:23
        x = i * dx
        y = j * dx
        is_fluid = (0 <= i <= 20) && (0 <= j <= 20)
        push!(pos, SVector{2, Float32}(x, y))
        # Smooth divergent interior velocity vanishing on walls
        s = is_fluid ? Float32(sin(pi * x) * sin(pi * y)) : 0.0f0
        push!(vel, SVector{2, Float32}(s, s))
        push!(ptype, is_fluid ? Int32(Fluid) : Int32(Fixed))
    end

    n = length(pos)
    d_pos = CuArray(pos)
    d_vel = CuArray(vel)
    d_ptype = CuArray(ptype)
    d_pos_s = similar(d_pos)
    d_vel_s = similar(d_vel)
    d_ptype_s = similar(d_ptype)
    d_acc = CUDA.zeros(SVector{2, Float32}, n)
    d_p = CUDA.zeros(Float32, n)

    grid_ws = CellListWorkspace{2, Float32}(n)
    update_cell_list!(grid_ws, d_pos, kernel.H⁻¹, (d_pos, d_vel, d_ptype), (d_pos_s, d_vel_s, d_ptype_s))
    d_pos, d_vel, d_ptype = d_pos_s, d_vel_s, d_ptype_s

    ws = PPEWorkspace{Float32}(n)
    dt = 0.005f0

    iters, rel_res = solve_ppe!(
        d_p, ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
        kernel, consts, dt; rtol = 1e-4, maxiter = 300,
    )
    @test iters > 0
    @test rel_res <= 1e-4

    # Initial divergence norm (from ws.b = -(rho0/dt) * div(v*))
    div_before = sqrt(Float64(sum(abs2, ws.b)))

    # Project velocity: v^{n+1} = v* + dt * a_p
    launch_ppe_project!(d_acc, d_p, d_pos, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, consts.ρ₀)
    @. d_vel = d_vel + dt * d_acc

    # Recompute RHS with projected velocity to measure post-projection divergence
    launch_ppe_rhs!(ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, consts.ρ₀, dt)
    div_after = sqrt(Float64(sum(abs2, ws.b)))

    @info "GPU PPE projection test" iters rel_res div_before div_after reduction = div_before / div_after
    @test div_after < 0.25 * div_before
end
