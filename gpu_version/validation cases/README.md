# Validation cases

Self-contained GPU validation scripts for SPHERIC benchmarks. Each script is
directly runnable from the repository root with `julia --project=gpu_version`,
following the same flat layout as [example/DucklingMDBC.jl](../example/DucklingMDBC.jl).

| Benchmark | Script(s) | Description |
| --- | --- | --- |
| [SPHERIC Test 04](spheric_test_04/README.md) | [RippledBed.jl](spheric_test_04/RippledBed.jl) | 2D oscillatory flow over a rippled bed (periodic channel, sinusoidal body force) |
| [SPHERIC Test 06](spheric_test_06/README.md) | [MovingSquare.jl](spheric_test_06/MovingSquare.jl) | 2D moving square in a closed tank at Re = 50, 100, or 150 |
| [SPHERIC Test 13](spheric_test_13/README.md) | [PerforatedBreakwater.jl](spheric_test_13/PerforatedBreakwater.jl) | 2D regular wave interaction with perforated wall-caisson breakwaters |
| [SPHERIC Test 14](spheric_test_14/README.md) | [FreeHeave3D.jl](spheric_test_14/FreeHeave3D.jl), [FreeHeave2D.jl](spheric_test_14/FreeHeave2D.jl) | 3D and 2D planar free heave of rounded floats |
