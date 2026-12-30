# Storage contracts and measurement rules

Use this reference with `paper_lower_bounds.md`. It follows the nine-component declaration templates in Appendix A of the latest paper.

## Contract types

### Individual module contract

```text
C = (O_N, X_N, Omega_N, S_X, S_Y, T_e, S_C, E, M_peak)
```

### Full time-step contract

```text
C_step = (A_N, X_N, Omega_N, S_state, S_output, T_step, S_C, E_step, M_peak)
```

The symbols are grouped below. Components shared by both levels use the same declaration.

| Symbol | Component | Required declaration |
|---|---|---|
| `O_N` / `A_N` | Numerical semantics | Specify the single-stage mapping or complete time-integration procedure, boundary rules, precision requirements, time-step control, nonlinear or chemical iterations, limiters, and rollback behavior when applicable. |
| `X_N` | Valid input domain | State ranges and physical constraints such as positive density, pressure, and temperature, normalized non-negative species fractions, positivity fixes, numerical fallbacks, and thermodynamic inversion fallbacks. |
| `Omega_N` | Grid topology and accounting baseline | State the grid type, geometry, ghost layers, reference size `N`, face count `N_f`, halo or seam counting, and the FP32 byte basis `b = 4 B`. |
| `S_X` / `S_state` | Inputs and full-domain state | List storage location, shape, dtype, byte count, lifetime, read-only status, stage state, auxiliary state, update order, and historical state requirements. |
| `S_Y` / `S_output` | Independent outputs | List every output, shape, dtype, byte count, and the condition that outputs are fully written to storage independent of the input. |
| `T_e` / `T_step` | Execution window | Define the start and end of the observation window. At the end, outputs are complete and the input storage has not been released. For a full step, list the order and overlap of substeps and retained states. |
| `S_C` | Resident support data | List geometry, topology, thermochemical tables, constant parameters, and dynamic workspaces with dtype, byte count, and lifetime. Distinguish explicit port data from full-lifecycle resident support. |
| `E` / `E_step` | Permitted optimizations | Declare fusion, tiling, reordering, local recomputation, workspace reuse, and overwrite rules. State the external outputs that must remain global. |
| `M_peak` | Peak accounting | Define the measured peak as the maximum global memory occupancy during execution. Count grid-scaled geometry and topology in support data. Count a physical allocation once. Exclude cell-local or face-local values from the theoretical lower bound. |

## Boundary of the observation window

For a module, start when all inputs and resident support data are in place. End after all outputs are fully materialized while inputs remain resident.

For a full step, include every stage needed for `U^n -> U^(n+1)` and retain all fields required by the declared numerical procedure. The paper's TVD-RK3 example retains the initial state while later stages read it.

## Storage rules

1. Use the actual byte size of every dtype.
2. Normalize only after the byte count is complete.
3. Count aliased names as one physical allocation.
4. Count global fields that must coexist at the same instant.
5. Exclude local values that are produced and consumed within a cell or face when their storage is independent of `N`.
6. Treat separate module outputs as global arrays in isolated module tests.
7. Treat module intermediates as internal data in a full-step contract. Reuse or on-chip fusion is permitted only after the last consumer has finished and the dependency contract allows it.
8. Keep input storage read-only in the isolated module protocol.
9. Allocate independent outputs for isolated module tests.
10. Report runtime pools, alignment, fragmentation, and compiler workspaces as measured implementation overhead.

## Contract table for a JANC module

Use this form when auditing a module

| Field | Example entry |
|---|---|
| Numerical mapping | `q_g -> (q_L, q_R)` |
| Reference size | `N = n_x n_y n_z` interior cells |
| Grid support | `n_g = 3`, `N_g`, `N_f`, `r_g`, and `r_f` |
| Inputs | names, shapes, dtype, bytes, and read-only status |
| Outputs | names, shapes, dtype, bytes, and independent-buffer status |
| Supporting data | tables, geometry, topology, constants, and lifetime |
| Local variables | values consumed within one cell or face |
| Permitted reuse | fusion, recomputation, tiling, or overwrite conditions |
| Observation window | start and end events |
| Measured peak | source, baseline, and units |

## Capacity protocol from the paper

1. Calibrate free memory on one GPU after device background usage is removed.
2. Choose the grid family. The paper uses `N = (8k)^3`.
3. Test candidates with exponential doubling followed by binary search.
4. Start each candidate in a freshly restarted isolated process.
5. Construct synthetic input fields that satisfy positive density, pressure, and temperature and normalized species fractions.
6. Verify physical admissibility and the declared interface rules.
7. Repeat successful candidates and report the largest consistently passing grid as `N_max`.
8. Record the first confirmed OOM endpoint when it is available. If a search cap is reached, label the result as censored.
9. Keep capacity search separate from Roofline profiling.

A compile failure, invalid grid, CPU failure, crash, or timeout is not evidence of GPU OOM.

## Timing protocol from the paper

- Preload input data on the GPU.
- Complete warm-up runs before timing.
- Synchronize the device around each timed measurement.
- Execute multiple consecutive calls or time steps per run.
- Report the median per-step time and then the median of medians across independent runs.
- Exclude compilation, data generation, transfer, profiling, and validation from steady-state execution time.
- Use `v = N_max / t_step(N_max)` for the full-load single-GPU throughput.

## Roofline protocol from the paper

Profile separately on a fixed representative grid, `112 x 64 x 256` in the JANC study.

For each compatible measurement, record the GPU, precision, clock policy, grid, logical operation or full step, kernel inventory, timing basis, HBM read and write bytes, floating-point work, and calibration source.

Use

```text
B_HBM     = B_read + B_write
W_FLOP    = add + mul + 2 FMA
I         = W_FLOP / B_HBM
P_active  = W_FLOP / t_GPU
P_wall    = W_FLOP / t_exec
```

Use active GPU kernel time for individual modules and fused kernels. Use synchronized wall-clock time for a complete time step.

## Evidence labels

Use separate labels for

- measured result
- theoretical lower bound
- static or compiler estimate
- OOM bracket
- search-cap upper bound
- unavailable measurement
- inference supported by source inspection

Do not convert an estimate into a measured peak. Do not use a missing hardware counter as proof of a bottleneck.

