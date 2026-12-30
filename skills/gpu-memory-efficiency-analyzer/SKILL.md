---
name: gpu-memory-efficiency-analyzer
description: Analyze GPU memory capacity and efficiency for CFD and scientific-computing solvers using the framework in the latest JANC memory-efficiency paper. Use this skill to derive module-level or full-time-step theoretical memory lower bounds, measure single-GPU capacity and throughput, perform fixed-grid Roofline analysis, diagnose implementation redundancy, evaluate operator-fusion boundaries, and estimate GPU-hour cost.
---

# GPU memory-efficiency analysis

Use the latest paper as the authority for definitions, equations, benchmark names, and reported conclusions.

Authoritative source

- `manuscript/elsarticle_submission/main_5p_2col.tex`

Do not import terminology, numerical results, or procedures from older manuscripts when they conflict with this file. The bundled references summarize the paper and should be opened only when the task needs their detail.

## Analysis workflow

Follow these stages in order. Keep module-level and full-step results separate throughout the analysis.

### 1. Establish the evaluated object

1. Identify whether the request concerns an individual module, a complete time step, or both.
2. Trace the actual source-level call path and identify the data interface, storage dtype, grid definition, ghost-cell layers, face definition, and supporting data.
3. Record the numerical version and implementation path. In the JANC paper, the logical modules are M1-M13 and the full-step cases are J1-J7. Logical modules are benchmark units and do not imply one GPU kernel per module.
4. State all assumptions that affect storage, including read-only inputs, independent outputs, in-place overwrites, workspace reuse, local recomputation, kernel fusion, and any data that remain resident for the complete observation window.

Use `references/paper_lower_bounds.md` for the equations and the JANC module table. Use `references/memory_contract_rules.md` for the declaration templates and measurement boundaries.

### 2. Declare the storage contract

Create a module-level contract

```text
C = (O_N, X_N, Omega_N, S_X, S_Y, T_e, S_C, E, M_peak)
```

Create a full-step contract

```text
C_step = (A_N, X_N, Omega_N, S_state, S_output, T_step, S_C, E_step, M_peak)
```

Declare the nine components before calculating a lower bound. Count physical global storage once even when several variable names reference the same allocation. Exclude local values that are created and consumed within one cell or face and whose storage does not scale with the problem size. Treat runtime pools, alignment, fragmentation, and other implementation overhead as measured memory rather than theoretical lower-bound storage.

### 3. Derive the theoretical lower bound

Use the paper's reference basis

```text
b = 4 B
K = M / (N b)
K_lower = (B_X + B_Y + B_C + B_W) / (N b)
```

Count every global input, output, persistent support field, and additional working field that must coexist during the declared observation window. Convert FP64, FP16, integers, and other fields by their actual byte sizes before dividing by `N b`.

For a 3D Cartesian grid with interior dimensions `(n_x, n_y, n_z)`, use

```text
N   = n_x n_y n_z
N_g = (n_x + 2 n_g)(n_y + 2 n_g)(n_z + 2 n_g)
N_f = (n_x + 1)n_y n_z + n_x(n_y + 1)n_z + n_x n_y(n_z + 1)
r_g = N_g / N
r_f = N_f / N
```

For the JANC 3D baseline, `D = 13`, `n_g = 3`, and the stored auxiliary state is `A = (gamma, T)`. The paper's representative module bounds include

- reconstruction `q_g -> (q_L, q_R)`, `K_lower = 13 r_g + 26 r_f`
- face flux `(q_L, q_R) -> F`, `K_lower = 39 r_f`
- flux divergence `F -> R_conv`, `K_lower = 13 + 13 r_f`
- GS5 chemistry `(U, A) -> Delta U_chem`, `K_lower = 28`
- NASA7 thermophysics, `K_lower = 14`
- NASA7 plus Halley7 temperature inversion, `K_lower = 12`
- TVD-RK3 full step, `K_lower = 2(D + D_a)` when the two complete state sets must coexist

Never replace a full-step lower bound with the sum of isolated module bounds. Intermediate fields are external I/O in an isolated module test. They become internal data that can be reused or kept on chip during a full step.

### 4. Measure single-GPU capacity and memory efficiency

Calibrate free memory on the target GPU after background usage is removed. Define

```text
M_LB(N)     = K_lower N b
N_LB,max    = M_GPU,avail / (K_lower b)
alpha       = K_lower N_max b / M_GPU,avail
            = N_max / N_LB,max
```

Measure `N_max` as the largest grid that completes the declared contract and passes physical validation. For the paper protocol, use the cubic family `N = (8k)^3`, exponential doubling, and binary search. Evaluate each candidate in a freshly restarted process to avoid memory-pool and fragmentation carry-over. Record the largest grid that passes repeated verification and the first confirmed out-of-memory endpoint when available.

For timing, preload inputs on the GPU, warm up the execution path, synchronize the device, measure multiple consecutive calls or steps, and report the median per-step time followed by the median of medians across independent runs. Compute `v = N_max / t_step(N_max)` for the full-load throughput.

The bundled `scripts/capacity_search.py` can automate this protocol when an adapter exposes the target solver. Treat its JSON output as measurement evidence, not as a substitute for the storage contract.

### 5. Run fixed-grid Roofline profiling

Run Roofline profiling separately from capacity search on the paper's representative grid `112 x 64 x 256` whenever the target fits the interface and memory budget.

Measure

```text
B_HBM       = DRAM reads + DRAM writes
W_FLOP      = adds + multiplies + 2 FMA operations
I           = W_FLOP / B_HBM
P_active    = W_FLOP / t_GPU
P_wall      = W_FLOP / t_exec
BW_active   = B_HBM / t_GPU
```

Use active GPU kernel time for isolated modules and single fused kernels. Use synchronized wall-clock time for complete time steps so launch and scheduling latency remains visible. Calibrate the compute and bandwidth ceilings on the same GPU, precision, clock policy, and workload. The paper's V100 reference reports an achievable FP32 FMA ceiling of `13.25 TFLOP/s`, HBM2 bandwidth of `792.0-829.9 GB/s`, and a ridge point near `16.0 FLOP/B`.

Use `references/roofline_and_microarch.md` for the reporting template and supported diagnostic scope. Treat missing counters as missing evidence. Do not infer hardware bottlenecks from a timing change alone.

### 6. Diagnose and prioritize optimization

Use both `alpha` and Roofline position.

- Low `alpha` with low arithmetic intensity indicates global temporary storage or excessive off-chip traffic. Inspect module interfaces, intermediate arrays, and opportunities for local production and consumption.
- Low `alpha` with compute-side Roofline position indicates that storage can still be reduced, but the expected speed gain requires verification because recomputation and register pressure may dominate.
- High `alpha` with a compute-side point calls for caution before deeper fusion. Check kernel size, instruction-fetch stalls, synchronization, and any extra buffering required by cross-cell dependencies.

Use `references/fusion_optimization_playbook.md` for the paper-supported sequence

```text
V0 -> V0-MUSCL / V0-GS5 -> V1a -> V1b -> V2 -> V3a or V3b
```

The paper defines `GS5*` as a compact chemistry kernel that preserves the GS5 algorithm and iteration order while using a structure-of-arrays layout, one temperature input, and a scalar time step. The paper defines `Reuse` as cross-RK-substep workspace and stage-state reuse enabled by simplified interfaces and XLA.

Stop fusion at the data-dependency boundary when the stencil branch must read neighboring cells and the chemistry, RK update, and temperature inversion branch is cell-local. The paper identifies V3a, the decoupled two-kernel scheme, as the best balance. V3b is a single mega-kernel control that removes the last convective residual array but requires double buffering to avoid cross-cell read-write races and suffers an instruction-cache penalty.

Do not claim a speedup, capacity gain, or causal bottleneck without a paired measurement on the same GPU, grid, precision, input, compilation path, and correctness contract.

### 7. Verify numerical correctness

Use the paper's four validation families

1. 0D constant-volume adiabatic ignition
2. 1D smooth entropy-wave advection
3. high-Mach pure-nitrogen symmetric shock tube
4. 1D self-sustaining ZND detonation

Also check cross-version equivalence and 3D isotropy where a fused implementation changes indexing or operation order. The paper reports bitwise identity for V3a and V3b relative to V2, and for J5-V3a relative to J5-V2. Relative to pure JAX baselines, normalized `L2` differences of fused variants are reported at `10^-6-10^-5`, consistent with FP32 operation-order differences.

### 8. Estimate multi-GPU requirements and cost

For a target of `N_target` cells, use

```text
P_min       = N_target / N_max
            = K_lower N_target b / (alpha M_GPU,avail)
N_loc       = N_target / P
eta_weak(P) = t_step(N_loc) / t_step_multi
C           = P T_wall
            = N_target n_t / (v eta_weak(P))
```

Apply the throughput approximation `v(N_loc) ~= v` only after checking scale invariance. The paper's supplementary sweep finds a stable plateau from `N >= 192^3` for the tested JANC variants. Include communication, halo, and load headroom when converting `P_min` into a deployment count.

## Reporting requirements

Every report should state

- source paths and implementation version
- evaluation level and storage contract
- grid shape, reference cell count, dtype, and byte basis
- theoretical lower bound and its components
- calibrated available GPU memory
- `N_max`, OOM endpoint or search censoring status, and `alpha`
- timing method, throughput, and fixed-grid Roofline measurements when collected
- measured component breakdown with a clear basis
- correctness and cross-version equivalence evidence
- optimization recommendation, expected effect, and uncertainty

Keep measured values, theoretical values, estimates, and unavailable evidence in separate fields. Use the bundled plotting script to generate English summaries with `--lang en` when a visual report is useful.

