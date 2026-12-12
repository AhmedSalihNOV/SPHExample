# Included in SPHCellList. Matrix-free GPU ISPH (Pressure Poisson Equation) driver.

mutable struct ISPHRuntimeState{D, T}
    ppe::GPUPPE.PPEWorkspace{T}
    pressure::CuVector{T}
    pressure_scratch::CuVector{T}
    acc_proj::CuVector{SVector{D, T}}
    shift::CuVector{SVector{D, T}}
    time::Float64
    dt::Float64
    initialized::Bool
end

function allocate_isph_state(
    @nospecialize(gpu::GPUParticles{D, T}),
    @nospecialize(viscosity);
    @nospecialize(initial_pressure = nothing),
) where {D, T}
    n = length(gpu)
    ppe = GPUPPE.PPEWorkspace{T}(n; sps = viscosity isa LaminarSPS)
    pressure = if initial_pressure === nothing
        CUDA.zeros(T, n)
    else
        length(initial_pressure) == n || throw(DimensionMismatch(
            "Initial ISPH pressure length ($(length(initial_pressure))) must match particle count ($n).",
        ))
        eltype(initial_pressure) === T ? CuVector{T}(initial_pressure) : CuVector{T}(T.(initial_pressure))
    end
    pressure_scratch = CUDA.zeros(T, n)
    acc_proj = CUDA.zeros(SVector{D, T}, n)
    shift = CUDA.zeros(SVector{D, T}, n)
    return ISPHRuntimeState{D, T}(ppe, pressure, pressure_scratch, acc_proj, shift, 0.0, 0.0, false)
end

function _reorder_isph_pressure!(isph_state::ISPHRuntimeState, perm::CuVector{Int32})
    n = Int32(length(isph_state.pressure))
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
        perm, (isph_state.pressure,), (isph_state.pressure_scratch,), n,
    )
    isph_state.pressure, isph_state.pressure_scratch = isph_state.pressure_scratch, isph_state.pressure
    return nothing
end

@noinline function isph_simulation_loop!(
    viscosity,
    kernel::SPHKernelInstance{<:Any, D, T},
    meta::SimulationMetaData{D, T},
    constants,
    gpu::GPUParticles{D, T},
    cl::CellListWorkspace,
    sup::GPUSupportArrays,
    motion,
    rotation,
    floating,
    external_forces,
    damping,
    state,
    isph_state::ISPHRuntimeState{D, T};
    open_boundary = nothing,
    logger = nothing,
    sample_deadline::Float64 = Inf,
) where {D, T}
    scheme = meta.TimeSteppingMode::ISPHTimeStepping
    HourGlass = meta.HourGlass
    threads = Int(meta.GPUInteractionThreads)
    TP = eltype(eltype(gpu.Position))
    per = cl.periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, cl.periodicity)
    floats = floating !== nothing && floating.active
    has_ext = external_forces !== nothing && !isempty(external_forces)
    has_damp = damping !== nothing && !isempty(damping)
    has_open = open_boundary !== nothing
    open_cfg = has_open ? open_boundary.configuration : nothing
    boundary_forces = meta.GPUBoundaryForces

    if cl.nrebuilds == 0
        @timeit HourGlass "00 ISPH Init CellList" begin
            rebuild_cell_list!(
                gpu, cl, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                logger, time = meta.TotalTime, iteration = meta.Iteration,
                inactive_particles = has_open, sort_inactive = !has_open,
            )
            _reorder_isph_pressure!(isph_state, cl.Perm)
            if has_open
                GPUPPE.launch_isph_open_boundary_values!(
                    gpu.Velocity, isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                    cl.CellStart, cl.grid_dev, kernel, constants, open_cfg; threads,
                )
            end
        end
    end

    if !isph_state.initialized
        isph_state.time = Float64(meta.TotalTime)
        isph_state.dt = GPUPPE.compute_isph_dt(
            isph_state.ppe, gpu.Velocity, gpu.Acceleration, gpu.Type,
            kernel, constants, viscosity, scheme; threads,
        )
        isph_state.initialized = true
    end

    frame_deadline = Float64(next_output_time(meta))
    stop_deadline = min(frame_deadline, sample_deadline)
    shift_coeff = T(scheme.shifting_strength * Float64(kernel.h)^2)
    max_shift = T(scheme.max_shift_fraction * Float64(constants.dx))
    do_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
    use_adami = scheme.boundary_pressure_bc === :adami
    last_emitted = has_open ? Int(Array(open_boundary.counters)[1]) : 0

    while isph_state.time < stop_deadline
        dt_base = GPUPPE.compute_isph_dt(
            isph_state.ppe, gpu.Velocity, gpu.Acceleration, gpu.Type,
            kernel, constants, viscosity, scheme; threads,
        )
        rem = stop_deadline - isph_state.time
        dt = (meta.GPUClipTimeStepToOutput || sample_deadline < frame_deadline) ? min(dt_base, rem) : dt_base
        if dt <= 0.0
            break
        end
        dt_T = T(dt)
        t_cur = isph_state.time
        step = HostStep(dt_T, t_cur)

        # 1. Viscous + gravity + external-force predictor (also accumulates fluid-on-wall viscous forces)
        @timeit HourGlass "01 ISPH Predictor" begin
            GPUPPE.launch_isph_viscous!(
                gpu.Acceleration, isph_state.ppe, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, constants, viscosity;
                boundary_forces, GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                periodicity = per, threads,
            )
            if has_ext
                launch_external_forces!(
                    external_forces, gpu.Acceleration, gpu.Position, gpu.Velocity,
                    gpu.Type, gpu.GroupMarker, step, constants.g,
                )
            end
            GPUPPE.launch_isph_predictor_update!(
                gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Type, dt_T;
                GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                periodicity = per, threads,
            )
            # Advance prescribed moving/rotating bodies to t + dt
            if rotation !== nothing
                launch_rotation!(
                    rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, step;
                    fraction = 1.0,
                )
            end
            if motion.active
                # motion_kernel! integrates by step_dt/2; pass 2*dt at t + 0.5*dt for full step
                launch_motion!(
                    gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker,
                    motion, HostStep(T(2.0 * dt), t_cur + 0.5 * dt),
                )
            end
        end

        # 2. Rebuild cell list at intermediate positions x* (and reorder ISPH pressure!)
        @timeit HourGlass "02 ISPH CellList" begin
            rebuild_cell_list!(
                gpu, cl, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                logger, time = t_cur + dt, iteration = meta.Iteration + 1,
                inactive_particles = has_open, sort_inactive = !has_open,
            )
            _reorder_isph_pressure!(isph_state, cl.Perm)
        end

        # 3. Matrix-free GPU PPE solve (warm-started from reordered pressure)
        @timeit HourGlass "03 ISPH PPE Solve" begin
            GPUPPE.solve_ppe!(
                isph_state.pressure, isph_state.ppe, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, constants, dt_T;
                rtol = scheme.rtol,
                maxiter = scheme.maxiter,
                gauge = scheme.gauge,
                free_surface = scheme.free_surface,
                free_surface_threshold = scheme.free_surface_threshold,
                density_invariant = scheme.density_invariant,
                density_relaxation = scheme.density_relaxation,
                Density = gpu.Density,
                update_density = scheme.density_invariant || scheme.free_surface,
                GroupMarker = gpu.GroupMarker,
                open_boundary = open_cfg,
                periodicity = per,
                threads,
            )
            # Extrapolate inlet buffer pressure (Neumann + hydrostatic) before wall extrapolation
            if has_open
                GPUPPE.launch_isph_open_inlet_pressure!(
                    isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                    cl.CellStart, cl.grid_dev, kernel, constants, open_cfg;
                    clamp_negative = scheme.free_surface,
                    threads,
                )
            end
            # Extrapolate wall pressure for Adami BC (or smooth boundary Pressure visualization)
            GPUPPE.launch_adami_wall_pressure!(
                isph_state.pressure, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev,
                kernel, constants;
                clamp_negative = scheme.free_surface && use_adami,
                periodicity = per,
                threads,
            )
        end

        # 4. Pressure-gradient velocity/position projection + pairwise boundary/floating forces
        @timeit HourGlass "04 ISPH Project & Shift" begin
            GPUPPE.launch_ppe_project!(
                isph_state.acc_proj, isph_state.pressure, gpu.Position, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀);
                AccTotal = gpu.Acceleration,
                pressure_gradient = scheme.pressure_gradient,
                boundary_pressure_bc = scheme.boundary_pressure_bc,
                boundary_forces,
                accumulate_total = true,
                GroupMarker = gpu.GroupMarker,
                open_boundary = open_cfg,
                periodicity = per,
                threads,
            )
            GPUPPE.launch_isph_corrector_update!(
                gpu.Position, gpu.Velocity, isph_state.acc_proj, gpu.Type, dt_T;
                GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                periodicity = per, threads,
            )
            if has_damp
                launch_damping!(damping, gpu.Position, gpu.Velocity, gpu.Type, step)
            end
            if floats
                launch_floating_forces!(
                    floating, gpu.Acceleration, gpu.Position, gpu.Type, gpu.GroupMarker,
                    floating.center, constants.m₀, step,
                )
                prepare_rigid_stage!(floating, step)
                launch_floating_update!(floating, step, constants.g, false)
                launch_floating_update!(floating, step, constants.g, true)
                solve_rigid_stage!(floating, gpu, cl, kernel, step, true)
                launch_floating_particles!(
                    floating, gpu.Position, gpu.Velocity, gpu.Position,
                    gpu.Type, gpu.GroupMarker, step, true;
                    particle_ids = gpu.ID,
                )
            end
            if do_shift
                # Reuse `isph_state.acc_proj` as the Taylor velocity-remap scratch buffer
                # (its lifetime ended in `launch_isph_corrector_update!` above).
                GPUPPE.launch_isph_shift!(
                    isph_state.shift, isph_state.acc_proj, isph_state.ppe,
                    gpu.Position, gpu.Velocity, gpu.Type,
                    cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀),
                    shift_coeff, max_shift;
                    free_surface = scheme.free_surface,
                    GroupMarker = gpu.GroupMarker,
                    open_boundary = open_cfg,
                    periodicity = per,
                    threads,
                )
            end
            if has_open
                # Inject reserve particles, convert inlet/outlet markers, and retire escaped fluid.
                launch_open_boundary_events!(open_boundary, gpu, sup, cl, kernel, constants, step)
                emitted_now = Int(Array(open_boundary.counters)[1])
                if emitted_now != last_emitted
                    rebuild_cell_list!(
                        gpu, cl, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                        logger, time = t_cur + dt, iteration = meta.Iteration + 1,
                        inactive_particles = true, sort_inactive = false,
                    )
                    _reorder_isph_pressure!(isph_state, cl.Perm)
                    GPUPPE.launch_isph_open_inlet_pressure!(
                        isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                        cl.CellStart, cl.grid_dev, kernel, constants, open_cfg;
                        clamp_negative = scheme.free_surface,
                        threads,
                    )
                    last_emitted = emitted_now
                end
                # Enforce prescribed inlet velocity, extrapolate outlet velocity, and sync Dirichlet p_out.
                GPUPPE.launch_isph_open_boundary_values!(
                    gpu.Velocity, isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                    cl.CellStart, cl.grid_dev, kernel, constants, open_cfg; threads,
                )
            end
        end

        isph_state.time = t_cur + dt
        isph_state.dt = dt
        meta.TotalTime = isph_state.time
        meta.CurrentTimeStep = dt_T
        meta.Iteration += 1
        state.direct_batches += 1
        if meta.GPUClipTimeStepToOutput && abs(stop_deadline - isph_state.time) <= 1e-12 * max(1.0, abs(stop_deadline))
            isph_state.time = stop_deadline
            meta.TotalTime = stop_deadline
            break
        end
    end

    return nothing
end
