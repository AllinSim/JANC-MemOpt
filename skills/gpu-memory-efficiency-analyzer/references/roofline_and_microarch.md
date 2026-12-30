# Paper reference: Roofline and microarchitectural evidence

This reference follows the hardware and profiling protocol in the latest paper. It limits causal claims to evidence available from the paired measurements.

## Reference platform

The paper uses one NVIDIA Tesla V100-SXM2-16GB

- Volta architecture, compute capability 7.0, `sm_70`
- 5,120 CUDA cores
- 16 GiB HBM2
- nominal HBM2 bandwidth of 900 GB/s
- nominal FP32 peak of 15.7 TFLOP/s
- calibrated free memory of about 15.755 GiB after approximately 251.1 MiB of device background usage
- measured FP32 FMA ceiling of 13.25 TFLOP/s
- measured HBM2 copy and streaming bandwidth of 792.0-829.9 GB/s

The software environment in the paper is Python 3.10.12, NVIDIA driver 550.163.01, and `jax`, `jaxlib`, and `jax-cuda12-plugin` version 0.6.2 using the PJRT CUDA backend. All solver calculations use FP32.

These values are a benchmark reference. Replace them with calibrated values for another GPU or software environment.

## Two compilation paths

The paper compares

- pure JAX/XLA, which compiles each grid size and reports planned parameter, output, temporary-workspace, and aliased-buffer bytes
- native CUDA FFI, which supplies CUBIN kernels through an FFI bridge

The native CUDA builds disable fast-math and fused multiply-add optimizations for numerical consistency with the baseline.

## Fixed-grid protocol

Run Roofline profiling separately from the capacity search on

```text
112 x 64 x 256
```

Keep the GPU, precision, input fields, warm-up policy, compilation path, and numerical version fixed within a comparison.

For each logical operation or complete step, record

- grid and reference cell count
- precision and counter precision
- kernel names and launch inventory
- timing basis
- HBM read bytes
- HBM write bytes
- floating-point operation count
- hardware ceiling source
- raw artifacts and calibration basis

## Definitions

```text
B_HBM     = B_read + B_write
W_FLOP    = add + mul + 2 FMA
I         = W_FLOP / B_HBM
P_active  = W_FLOP / t_GPU
BW_active = B_HBM / t_GPU
P_wall    = W_FLOP / t_exec
BW_wall   = B_HBM / t_exec
```

Use active GPU kernel time `t_GPU` for isolated modules and single fused kernels. Use synchronized wall-clock time `t_exec` for full steps, where launch and scheduling latency are part of the end-to-end result.

The paper uses an FP32/HBM2 ridge point near

```text
I* = 16.0 FLOP/B
```

The exact ridge depends on the calibrated compute and bandwidth ceilings. Report the ceiling source and any ridge-point range.

## Interpretation

- A point below the bandwidth roof with `I < I*` is consistent with a bandwidth-limited path.
- A point to the compute side with low measured compute utilization requires further evidence before attributing the loss to a specific microarchitectural cause.
- A reduction in HBM traffic with a timing increase indicates a possible fusion trade-off. Check recomputation, register pressure, synchronization, instruction fetch, and kernel size.
- A high memory-efficiency result does not prove a compute bottleneck. It only shows that the capacity gap is small under the declared contract.

## Paper results used for diagnosis

The pure JAX V0, V0-MUSCL, and J5-V0 paths move about 180-190 GB per step and reach only about (8 	imes 10^6) cells/s. Their points lie close to the memory-bandwidth slope.

V2 and J5-V2 reduce traffic to roughly 3 GB per step. MUSCL reaches about (48.7 	imes 10^6) cells/s and WENO5-JS reaches about (18.7 	imes 10^6) cells/s. The reduced traffic moves the points beyond the ridge and exposes the higher arithmetic cost of WENO5-JS.

V1a to V1b provides a useful control. More advection fusion reduces traffic, but measured speed can dip because register pressure or local recomputation increases.

## V3a versus V3b evidence

The paper's fusion-boundary analysis uses

- memory efficiency and maximum capacity
- steady-state throughput
- HBM traffic
- warp-stall breakdown
- instruction footprint evidence

The reported V3b effects are

- temporary storage rises from about 13.0 to 14.0 slots per cell because of double buffering
- throughput falls by about 16 percent to (42.2 	imes 10^6) cells/s
- instruction-fetch waiting increases
- the kernel becomes large enough to overflow the on-chip instruction cache
- the extra HBM reduction cannot compensate after V3a has passed the main bandwidth bottleneck

The paper's stall figure names instruction-fetch wait `no_instruction`, constant-cache miss `imc_miss`, intra-block synchronization `barrier`, fixed-latency wait `wait`, off-chip memory latency `long_scoreboard`, and other stalls. Use these names only when the corresponding measurement is available.

## Evidence discipline

1. Attribute a bottleneck to the strongest evidence that was actually measured.
2. Distinguish active-kernel rates from end-to-end full-step rates.
3. Keep HBM bytes, FLOP counts, time bases, and precision definitions explicit.
4. Use paired runs with identical inputs and compilation settings.
5. Report unavailable counters as unavailable.
6. Do not generalize V100 instruction-cache or register behavior to another architecture without new measurements.
7. Do not treat nominal vendor peaks as measured ceilings.

## Recommended report fields

```text
gpu
precision
grid
case
kernel_inventory
timing_basis
t_gpu_or_t_exec
hbm_read_bytes
hbm_write_bytes
flops
arithmetic_intensity
active_performance
wall_performance
bandwidth_ceiling
compute_ceiling
ridge_point
diagnosis
evidence_paths
```

The bundled `scripts/roofline_profile.py` can generate JSON and CSV reports when its adapter supplies the required evidence. Use `scripts/plot_memory_efficiency.py --lang en` for English figures.

