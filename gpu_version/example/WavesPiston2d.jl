# DualSPHysics 5.4 examples/main/09_WavesPiston: 2D second-order piston waves with beach or damping zone on the GPU.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WavesPiston2d.jl beach regular
#     julia --project=gpu_version gpu_version/example/WavesPiston2d.jl damping irregular
#
# For customized runs, include `gpu_version/example/WavesPiston/WavesPistonSetup.jl` instead.
include(joinpath(@__DIR__, "WavesPiston", "WavesPistonSetup.jl"))

let
    length(ARGS) <= 2 ||
        throw(ArgumentError("usage: WavesPiston2d.jl [beach|damping] [regular|irregular]"))
    termination = isempty(ARGS) ? :damping : Symbol(ARGS[1])
    waves = length(ARGS) < 2 ? :regular : Symbol(ARGS[2])
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"
    run_waves_piston(;
        termination = termination,
        waves = waves,
        open_live_viewer = open_live_viewer,
    )
end
