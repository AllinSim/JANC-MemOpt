# Paper reference: optimization and fusion lineage

This reference follows Sections 4.3 and 4.4 of the authoritative manuscript and uses the version names defined there.

## Baseline

V0 is the pure JAX/XLA reacting TVD-RK3 baseline with

- periodic ghost boundaries, M3
- conserved-to-primitive conversion, M4
- MUSCL reconstruction, M2
- HLLC face flux, M6
- point-implicit GS5 chemistry, M1
- flux divergence, M13
- Halley7 temperature inversion, M9
- nested NASA7 thermophysics calls, M10

The logical call path within one RK substep is

```text
M3 -> M4 -> M2 -> M6 -> M13
(U, A) -----------------> M1
convective increment + chemical increment -> RK stage update -> M9
```

The initial `U^n` is retained for the weighted updates in the second and third RK stages. The JAX/XLA baseline materializes many padded fields, primitive fields, face states, face fluxes, and chemistry intermediates as global arrays.

## Optimization sequence

| Version | Paper-supported change | Main effect |
|---|---|---|
| V0-MUSCL | Correct only the MUSCL reconstruction slice indexing | Small capacity improvement |
| V0-GS5 | Localize point-implicit GS5 in a native cell-local CUDA kernel | Removes full-domain GS5 reaction and Jacobian intermediates |
| V1a | Fuse M4, M2, and M6 into a face-flux kernel | Keeps primitive conversion, reconstruction, thermophysical properties, wave speeds, and interface states on chip. Writes face fluxes |
| V1b | Extend V1a with M3 and M13 | Uses periodic indexing for neighbor reads, removes padded ghost fields and global face-flux arrays, and writes the convective increment |
| V2 | Replace the remaining pure JAX stages with native Halley7 and compact GS5* kernels and enable Reuse | Reduces temporary workspace to about 27.0 FP32 slots per cell and reaches about 47.7 percent full-step memory efficiency |
| V3a | Merge GS5*, RK weighted update, and Halley7 into one pointwise kernel after the convective kernel | Decoupled two-kernel scheme. Leaves the convective increment as the only global transitional field |
| V3b | Merge the convective branch and pointwise branch into one mega-kernel | Removes the final convective increment array but requires double buffering and incurs an instruction-cache penalty |

The WENO5-JS path uses the same lineage

```text
J5-V0 -> J5-V2 -> J5-V3a
```

## Definition of GS5*

GS5* is the compact chemistry kernel introduced in V2. It preserves

- the GS5 algorithm
- the number and order of the five Gauss-Seidel iterations
- the numerical meaning of the chemical increment

It changes the implementation representation

- use a structure-of-arrays layout
- accept one temperature input
- use a scalar time step
- construct reaction rates, the local `8 x 8` Jacobian, and iteration variables cell-locally
- avoid layout-transposition buffers, a full-domain time-step array, and a full-domain `gamma` field carried between stages

GS5* is an implementation compaction. Do not describe it as a new chemistry algorithm.

## Definition of Reuse

Reuse is the cross-RK-substep workspace and stage-state reuse achieved by simplified interfaces and XLA. It concerns storage shared by RK stages and stage states after the interfaces no longer force redundant global arrays.

Reuse is different from the local temporaries used inside GS5*. GS5* removes chemistry-specific full-domain intermediates. Reuse reduces the number of stage and cross-substep workspaces that remain live across the full time step.

When reporting V2, identify these effects separately

1. GS5* removes the chemistry-side layout, time-step, and `gamma` arrays.
2. Reuse allows XLA to reuse compatible workspace and stage-state storage across RK substeps.
3. Native Halley7 keeps inversion intermediates on chip.

## V1a face-flux fusion

V1a combines M4, M2, and M6. The kernel reads the padded conserved and auxiliary fields and forms primitive variables, MUSCL states, NASA7 properties, wave speeds, and HLLC fluxes in one execution.

Global arrays removed from the advection path include

- padded primitive field `q_g`
- MUSCL slope and limiter intermediates
- three-direction left and right face states `q_L` and `q_R`
- interface thermophysical properties and wave-speed temporaries

The three-direction face fluxes remain as the output of V1a.

## V1b full advection fusion

V1b adds M3 and M13.

- Read periodic neighbors directly through index addressing.
- Avoid global padded fields `(U_g, A_g)`.
- Accumulate face-flux differences while the face values are on chip.
- Write only the cell-centered convective increment `Delta U_conv`.

V1b may introduce local recomputation or register pressure. Compare its timing with V1a on the same fixed grid before declaring a speed gain.

## V2 four-kernel-per-substep scheme

V2 keeps four sequential kernels per RK substep for

1. convective residual
2. chemical source term
3. RK weighted update
4. temperature inversion

V2 is a complete-workflow fused reference that removes the remaining pure JAX stages through native kernels and Reuse. The paper reports

- XLA temporary workspace near 27.0 slots per cell
- cumulative temporary reduction of about 91.4 percent from V0
- memory efficiency near 47.7 percent
- maximum capacity near (72.0 	imes 10^6) cells
- MUSCL and WENO5-JS versions with the same measured capacity after intermediates are kept on chip

## V3a dependency-boundary fusion

V3a uses two sequential kernels per RK substep.

### Kernel 1: stencil branch

Compute the complete convective discretization. Neighboring cells are read from the old state. The kernel writes the cell-centered convective increment.

### Kernel 2: pointwise branch

Merge

```text
GS5* -> TVD-RK3 weighted update -> Halley7
```

The pointwise kernel reads the convective increment and current cell-local state. It consumes the chemical increment and updated state in registers, then writes the required stage state and temperature.

The kernel boundary is a global synchronization point because the first kernel has completed before the second is launched. This guarantees that all neighbor reads from the old state are complete before later stages overwrite the intermediate state.

The paper reports

- about 13.0 temporary FP32 slots per cell
- about 62.8 percent device-level memory efficiency
- about (94.8 	imes 10^6) cells on one 16 GB V100
- approximately (50.1 	imes 10^6) cells/s as the headline optimized throughput

The fifth-order J5-V3a version reaches the same memory capacity because the wider stencil remains inside the first kernel and does not add a global intermediate field.

## V3b mega-kernel control

V3b merges the stencil and pointwise branches into one kernel per RK substep. It removes the final global convective increment array, but cells that finish early cannot safely overwrite their state while neighboring cells still need the old values for stencil reads.

The implementation therefore allocates an additional 14-component state buffer

- 13 conserved variables
- 1 temperature

This double buffering raises the temporary footprint from 13.0 to 14.0 slots per cell. The paper reports a throughput of about (42.2 	imes 10^6) cells/s, roughly 16 percent below V3a.

The paper attributes the slowdown to an oversized instruction footprint and instruction-cache overflow. The larger kernel increases instruction-fetch waiting after V3a has already moved beyond the main memory-bandwidth bottleneck.

## Fusion decision rules

1. Fuse adjacent stages when their intermediate data are consumed within the same cell or face and can remain on chip.
2. Preserve a kernel boundary when one branch reads neighboring cells and a later branch overwrites state.
3. Treat a kernel boundary as the synchronization point for a full-grid dependency.
4. Account for local recomputation, register pressure, and instruction-cache size when comparing candidates.
5. Measure capacity and speed with the same numerical contract and verify output equivalence.
6. Stop when further fusion causes extra buffering or instruction-fetch cost that outweighs the saved HBM traffic.

## Paper-reported optimization outcomes

The paper's primary MUSCL path changes from V0 to V3a

- memory efficiency from about 7.4 percent to 62.8 percent
- capacity from roughly 11.2 million to 94.8 million cells
- HBM traffic from about 180-190 GB per step to a few GB per step
- throughput from about (8 	imes 10^6) to about (50.1 	imes 10^6) cells/s

The WENO5-JS path reaches the same capacity level at J5-V2 and J5-V3a. Its wider stencil increases arithmetic work after the bandwidth bottleneck is removed.

