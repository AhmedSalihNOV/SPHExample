# L2 Cache Persistence / Access Policy Window Experiment

Evaluation of CUDA L2 cache persistence (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE` and
`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, CUDA Best Practices Guide §10.2.2)
on `SPHExampleGPU` interaction and mDBC gather kernels, including CUDA Graph
capture across both primary and concurrent wall streams.

## Implementation

`gpu_version/src/GPUL2Policy.jl` adds an opt-in `L2AccessPolicy` configuration
passed to `RunSimulation(...; SimL2Policy = policy)`. When `SimL2Policy = nothing`
(the default), every dispatch compiles to a no-op with zero driver calls and
zero runtime overhead.

When enabled on compute capability `>= 8.0` devices:
- Persisting targets (`:pairs`, `:vel_rho`, `:cell_start`) reserve
  `set_aside_fraction * DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` via
  `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, ...)` for the duration of
  the run, and restore the previous limit after `cuCtxResetPersistingL2Cache()`
  in a `finally` block.
- Each interaction launch (and mDBC launch when `apply_mdbc = true`) wraps its
  kernel enqueue with `cuStreamSetAttribute(..., CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, ...)`
  and resets the window (`num_bytes = 0`) immediately afterward. Inside
  `CUDA.capture`, CUDA automatically copies the window onto the captured
  `CU_GRAPH_NODE_TYPE_KERNEL` nodes (on both `CUDA.stream()` and the secondary
  `wall_dispatch.stream`), so graph replay incurs zero host overhead.
- `:outputs_streaming` marks the write-only output array (`AccRate` or
  `Acceleration`) as `CU_ACCESS_PROPERTY_STREAMING` with
  `missProp = CU_ACCESS_PROPERTY_NORMAL`, `hitRatio = 1.0`, and `0` bytes of
  persisting set-aside.

## Reproducing

```bash
# Quick verification (graph capture, bit-exact 0.0 parity, context limit restore)
julia --project=gpu_version gpu_version/benchmark/l2_persistence.jl --verify

# Full 5-round paired alternating A/B sweep (55k, 171k, and 517k 3D cases)
julia --project=gpu_version gpu_version/benchmark/l2_persistence.jl --rounds 5

# Desktop large-L2 GPU (e.g. RTX 5080, 64 MiB L2) with 517k, 1M, and 2M 3D cases
julia --project=gpu_version gpu_version/benchmark/l2_persistence.jl --rounds 5 --cases dambreak517k_r1,dambreak517k_r2,dambreak1m_r1,dambreak1m_r2,dambreak2m_r1,dambreak2m_r2
```

## RTX A1000 Laptop GPU Results (`sm_86`, 1.50 MiB L2, 1.03 MiB Max Persisting L2)

Tested on `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, 16 SMs, 1.50 MiB L2, 1.03 MiB
max persisting L2, 128 MiB max access policy window), `Float32`, `GPUOriginShift = true`,
`GPUPackVelRho = true`, `GPUPartitionedCellList = true`, CUDA graphs enabled.
Every variant ran 5 paired warmed alternating A/B rounds against default L2
policy (`SimL2Policy = nothing`), with identical step, rebuild, readback, and
captured-graph counts, zero graph capture failures, and bit-exact (`0.0`)
position and density parity.

### Buffer Working Sets vs. L2 Capacity

| Case | Particles (Fluid / Wall) | Grid | `Pairs` | `VelRho` | `AccRate` | `CellStart` | Total Gather (`Pairs+VelRho+CellStart`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `Duckling3D_MDBC_dp0.01` | 54,817 (33,409 / 21,408) | `R=1, Rx=4` | 0.63 MiB | 0.84 MiB | 0.84 MiB | 0.30 MiB | 1.77 MiB (1.18× L2) |
| `Duckling3D_MDBC_dp0.01` | 54,817 (33,409 / 21,408) | `R=2, Rx=4+SphClip` | 0.63 MiB | 0.84 MiB | 0.84 MiB | 1.15 MiB | 2.62 MiB (1.75× L2) |
| `DamBreak3D_dp0.0085` | 171,496 (128,310 / 43,186) | `R=1, Rx=4` | 1.96 MiB | 2.62 MiB | 2.62 MiB | 0.81 MiB | 5.39 MiB (3.59× L2) |
| `DamBreak3D_dp0.0085` | 171,496 (128,310 / 43,186) | `R=2, Rx=4+SphClip` | 1.96 MiB | 2.62 MiB | 2.62 MiB | 3.17 MiB | 7.75 MiB (5.17× L2) |
| `DamBreak3D_517k` (`dx=0.006`) | 517,128 (355,740 / 161,388) | `R=1, Rx=4` | 5.92 MiB | 7.89 MiB | 7.89 MiB | 1.87 MiB | 15.68 MiB (10.5× L2) |
| `DamBreak3D_517k` (`dx=0.006`) | 517,128 (355,740 / 161,388) | `R=2, Rx=4+SphClip` | 5.92 MiB | 7.89 MiB | 7.89 MiB | 7.58 MiB | 21.39 MiB (14.3× L2) |

### Full Set-Aside (`set_aside_fraction = 1.0`, 1.03 MiB) Paired Median `B / A` (< 1.0 is faster)

| Policy | Duckling 55k `R=1` | Duckling 55k `R=2` | DamBreak 171k `R=1` | DamBreak 171k `R=2` | DamBreak 171k `PosCells` | DamBreak 517k `R=1` | DamBreak 517k `R=2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pairs (auto, NORM)` | 1.0067 | 1.0298 | 1.0126 | 1.0426 | 1.0287 | 1.0100 | 1.0333 |
| `pairs (hr=1.0, NORM)` | 1.0064 | 1.0273 | 1.0058 | 1.0228 | 1.0093 | 1.0042 | 1.0316 |
| `pairs (auto, STREAM)` | 1.0112 | 1.0306 | 1.0161 | 1.0505 | 1.0408 | 1.0290 | 1.0728 |
| `pairs (hr=0.25, NORM)` | 0.9991 | 1.0087 | 1.0144 | 1.0451 | 1.0306 | 1.0176 | 1.0562 |
| `vel_rho (auto, NORM)` | 1.0031 | 1.0184 | 1.0146 | 1.0464 | 1.0331 | 1.0178 | 1.0485 |
| `vel_rho (hr=1.0, NORM)` | 0.9987 | 1.0238 | 1.0053 | 1.0178 | 1.0133 | 1.0035 | 1.0224 |
| `vel_rho (auto, STREAM)` | 1.0065 | 1.0211 | 1.0179 | 1.0586 | 1.0374 | 1.0284 | 1.0785 |
| `cell_start (auto, NORM)` | 1.0058 | 1.0186 | 1.0043 | 1.0205 | 1.0073 | 1.0046 | 1.0144 |
| `cell_start (auto, STREAM)` | 1.0070 | 1.0202 | 1.0032 | 1.0230 | 1.0074 | 1.0049 | 1.0274 |
| `outputs_streaming (AccRate)` | 1.0074 | 1.0010 | 1.0003 | 1.0001 | 1.0000 | 1.0001 | 1.0010 |

Baseline median loop times (`SimL2Policy = nothing`):
- `Duckling3D_MDBC_dp0.01` (235 steps): `0.2136 s` (`R=1`), `0.1935 s` (`R=2`)
- `DamBreak3D_dp0.0085` (227 steps): `1.097 s` (`R=1`), `0.863 s` (`R=2`), `1.165 s` (`PosCells R=1`)
- `DamBreak3D_517k` (128 steps): `1.856 s` (`R=1`), `1.457 s` (`R=2`)

### Set-Aside Fraction Monotonicity Sweep (`DamBreak3D_dp0.0085`, `R=2, Rx=4+SphClip`)

| Target | `set_aside = 1.00` (1.03 MiB) | `set_aside = 0.50` (0.52 MiB) | `set_aside = 0.25` (0.26 MiB) | `0.00` (default) |
|---|---:|---:|---:|---:|
| `pairs` (`auto`) | 1.0426 | 1.0105 | 1.0041 | **1.0000** |
| `vel_rho` (`auto`) | 1.0464 | 1.0099 | 1.0040 | **1.0000** |
| `cell_start` (`auto`) | 1.0205 | 1.0042 | 1.0012 | **1.0000** |

Restricting the window to `fluid_prefix_only = true` (`1:n_fluid`) produced
nearly identical regressions (`1.0106` for `pairs`, `1.0126` for `vel_rho` at
`set_aside = 0.50`).

## Findings & Recommendation

- **Keep disabled by default (`SimL2Policy = nothing`).** Every persisting L2
  configuration regressed monotonically with set-aside size on `sm_86` (up to
  **-7.85%** on `DamBreak3D_517k R=2` and **-5.86%** on `DamBreak3D_dp0.0085 R=2`),
  even on `Duckling3D_MDBC_dp0.01` where the total gather footprint (1.77–2.62 MiB)
  is 1.2–1.75× L2 and each individual array fits completely inside the 1.03 MiB
  persisting set-aside.
- **Why:** `SPHExampleGPU` sorts particles in spatial cell order and sweeps
  linearly across `1:n_fluid` as a moving 3D spatial wavefront. Concurrent SMs
  access a compact local slab of `Pairs`, `VelRho`, and `CellStart` together and
  do not revisit finished slabs within the same gather. Default LRU/SRRIP L2
  replacement dynamically keeps the active wavefront of all three arrays hot and
  evicts finished slabs behind the wavefront; reserving persisting L2 pins stale
  slabs behind the wavefront and starves the remaining co-accessed arrays in the
  shrunken normal pool.
- **Write-only `AccRate` streaming (`outputs_streaming`, 0 B set-aside)** is
  essentially neutral (`1.0000x–1.0010x`) because each particle emits a single
  coalesced 128-bit `STG.E.128` store at the very end of the gather kernel.
- **Desktop large-L2 GPUs (e.g. RTX 5080, 64 MiB L2):** `GPUL2Policy` and
  `benchmark/l2_persistence.jl` remain available as an opt-in hook so 517k–2M+
  cases can be verified directly on high-L2 hardware if desired.
