# DualSPHysics 5.4 Motion04: 3D prescribed kinematic motion example.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/Motion/Motion04.jl [output_dir] [duration] [dimensions]
include(joinpath(@__DIR__, "MotionExamples.jl"))
using .MotionExamples

if abspath(PROGRAM_FILE) == @__FILE__
    run_motion_example(
        4;
        save_location = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "..", "output", "Motion", "Motion04"),
        simulation_time = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : nothing,
        dimensions = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3,
    )
end
