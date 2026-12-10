# DualSPHysics 5.4 examples/main/20_Damping: planar, angled, box, and cylindrical damping on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/Damping.jl plane_mdbc
#     julia --project=gpu_version gpu_version/example/Damping.jl plane
#     julia --project=gpu_version gpu_version/example/Damping.jl angle
#     julia --project=gpu_version gpu_version/example/Damping.jl box
#     julia --project=gpu_version gpu_version/example/Damping.jl cylinder
include(joinpath(@__DIR__, "Damping", "DampingSetup.jl"))

let
    length(ARGS) <= 1 ||
        throw(ArgumentError("usage: Damping.jl [plane_mdbc|plane|angle|box|cylinder]"))
    variant = isempty(ARGS) ? :plane_mdbc : Symbol(ARGS[1])
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"
    run_damping_case20(; variant = variant, open_live_viewer = open_live_viewer)
end
