# Paper reference: memory lower bounds

This reference summarizes the authoritative English manuscript at `manuscript/elsarticle_submission/main_5p_2col.tex`. Use it to derive storage lower bounds and to keep module names and interfaces consistent with the paper.

## Measurement basis

Let `N` be the number of interior cells, degrees of freedom, or particles represented by the evaluated object. Use the byte length of an FP32 scalar as the common basis

```text
b = 4 B
K = M / (N b)
```

Count every field by its actual byte size before normalizing. FP64 contributes two FP32-equivalent slots, FP16 contributes one half slot, and integer fields contribute their actual bytes.

The lower-bound model assumes

1. The physical data and required support data reside in GPU memory for the evaluated object.
2. Host staging, disk staging, dynamic compression, runtime pools, alignment, and fragmentation are outside the theoretical lower bound.
3. A physical allocation referenced through multiple names is counted once.
4. Global data that must coexist are counted together.
5. Local values created and discarded within one cell or face are excluded when their storage is independent of `N`.

## Unified lower bound

For byte sizes `B_X`, `B_Y`, `B_C`, and `B_W` for inputs, outputs, resident support data, and additional working data

```text
K_lower = (B_X + B_Y + B_C + B_W) / (N b)
```

The evaluated object determines the scope of every term.

### Individual module

An individual module is one isolated computational stage with a defined input and output interface. Its lower bound is

```text
K_mod = (B_X + B_Y + B_C + B_W) / (N b)
```

The isolated module contract keeps all inputs resident and read-only and writes all outputs into independent global buffers. Intermediate arrays between modules are external I/O at this level.

### Full time step

A full time step is the complete ordered procedure that advances `U^n -> U^(n+1)`, or one equivalent outer iteration. Intermediate arrays passed between stages are internal to this scope. They may be overwritten after their last consumer or eliminated by kernel fusion when the dependency rules allow it.

The full-step lower bound is therefore not the sum of the individual module lower bounds.

## Cartesian-grid ratios

For a single-block 3D Cartesian grid

```text
N   = n_x n_y n_z
N_g = (n_x + 2 n_g)(n_y + 2 n_g)(n_z + 2 n_g)
N_f = (n_x + 1)n_y n_z
    + n_x(n_y + 1)n_z
    + n_x n_y(n_z + 1)

r_g = N_g / N
r_f = N_f / N
```

As a cubic grid is refined at fixed aspect ratio, `r_g -> 1` and `r_f -> 3`.

## Representative derivations

For `D` independent variables stored per cell

### Reconstruction

The mapping is `q_g -> (q_L, q_R)`. The input occupies `D N_g b` and the two face-state outputs occupy `2 D N_f b`.

```text
K_mod,recon = D r_g + 2 D r_f
```

Slopes, limiter coefficients, and WENO weights are face-local values when they are consumed within the current face computation.

### Face flux

The mapping is `(q_L, q_R) -> F`. The input occupies `2 D N_f b` and the output occupies `D N_f b`.

```text
K_mod,flux = 3 D r_f
```

Wave speeds and intermediate Riemann states are local to a face when they do not cross the declared interface.

### TVD-RK3 full step

With `D` conserved variables and `D_a` auxiliary variables carried across stages, two full state sets must coexist for the general explicit TVD-RK3 update

```text
K_step,TVD-RK3 = 2(D + D_a)
```

The same lower bound applies when the implementation uses in-place updates but the third stage still reads the initial state `U^n`.

## JANC baseline

The paper's illustrative solver is JANC, a 3D inviscid multicomponent reactive Euler solver with a 9-species, 19-step Jachimowski mechanism and NASA7 thermophysics.

- Conserved state: `U = (rho, rho u, rho v, rho w, rho E, rho Y_1, ..., rho Y_8)`
- Explicitly advanced conserved variables: `D = 13`
- Auxiliary state: `A = (gamma, T)`
- Ghost-cell padding: `n_g = 3`
- Reference precision: FP32
- Baseline time integrator: TVD-RK3
- Baseline spatial scheme: MUSCL
- Baseline face flux: HLLC
- Baseline boundaries for the benchmark: periodic

## JANC module interfaces

| Module | Mapping | Input slots | Output slots | Lower bound |
|---|---|---:|---:|---:|
| M3 physical boundaries and halo padding | `(U,A) -> (U_g,A_g)` | `15N` | `15N_g` | `15(1+r_g)` |
| M4 conserved-to-primitive conversion | `(U_g,A_g) -> q_g` | `15N_g` | `13N_g` | `28r_g` |
| M2 MUSCL, M11 first-order, M12 WENO5-JS reconstruction | `q_g -> (q_L,q_R)` | `13N_g` | `26N_f` | `13r_g+26r_f` |
| M5 HLL, M6 HLLC, M7 HLLC+, M8 AUSMPW+ | `(q_L,q_R) -> F` | `26N_f` | `13N_f` | `39r_f` |
| M13 flux divergence | `F -> R_conv` | `13N_f` | `13N` | `13+13r_f` |
| M1 point-implicit GS5 chemistry | `(U,A) -> Delta U_chem` | `15N` | `13N` | `28` |
| M10 NASA7 thermophysics | `(T,Y_1:8) -> (c_p,gamma,h,R,partial_T c_p)` | `9N` | `5N` | `14` |
| M9 NASA7 plus Halley7 inversion | `(e,Y_1:8,T_in) -> (gamma,T_out)` | `10N` | `2N` | `12` |

The paper groups the modules by data access.

- Stencil branch: M3 -> M4 -> M2/M11/M12 -> M5-M8 -> M13
- Cell-local branch: M1, M9, and nested M10 calls
- Stage update: combines convective and chemical increments with TVD-RK3 weights

M10 is a shared nested routine. It is invoked during initialization, face-flux evaluation, and Halley7 inversion.

## Reported module-level diagnosis

The paper reports the following single-GPU efficiencies on a Tesla V100-SXM2-16GB with FP32 data

- M1 GS5: about 9.2 percent
- M2 MUSCL: about 47.8 percent
- M11 first-order and M12 WENO5-JS: about 88.5 percent
- M4, M5-M8, M9, M10, and M13: about 72-94 percent

The V0 causes are implementation-specific

- M1 expands cell-local reaction rates, derivatives, local Jacobians, and iteration fields into full-domain arrays under the pure JAX formulation.
- M2 uses explicit directional slicing and slope limiters that degrade XLA fusion and materialize difference and limiter arrays.

Use these causes as paper-supported JANC findings. Do not generalize them to every CFD code without source evidence.

## Full-step baseline cases

The pure JAX/XLA cases J1-J7 share M3, M4, M6, M13, and M9. They vary spatial reconstruction, chemistry, and time integration.

Reported results include

- Non-reacting first-order J1: `alpha = 20.1%`
- Non-reacting MUSCL J2: `alpha = 11.1%`
- Non-reacting WENO5-JS J3: `alpha = 21.7%`
- Reacting MUSCL TVD-RK3 J4: `alpha = 7.4%`
- Reacting WENO5-JS TVD-RK3 J5: `alpha = 8.3%`
- Reacting MUSCL Euler J6 and reacting WENO5-JS Euler J7: the same efficiency and maximum capacity as their corresponding TVD-RK3 cases in the paper

The pure JAX temporary workspace reaches about 179.8 slots per cell for J2, 315.4 for J4, and 279.5 for J5. Even the non-reacting J1 and J3 cases retain about 89.7-94.5 temporary slots per cell because padded fields, primitive variables, interface states, and face fluxes are materialized between separate stages.

## Efficiency and capacity

For a calibrated free-memory budget `M_GPU,avail`

```text
M_LB(N)  = K_lower N b
N_LB,max = M_GPU,avail / (K_lower b)
alpha    = K_lower N_max b / M_GPU,avail
         = N_max / N_LB,max
```

The measured peak coefficient is

```text
K_peak(N) = M_peak(N) / (N b)
```

The paper uses `alpha` at the maximum verified grid as the primary efficiency metric because compiler plans and memory pools can change with grid size.

## Cost model

```text
P_min       = N_target / N_max
            = K_lower N_target b / (alpha M_GPU,avail)
v           = N_max / t_step(N_max)
eta_weak(P) = t_step(N_target/P) / t_step_multi
C           = N_target n_t / (v eta_weak(P))
```

Use the saturated single-GPU throughput in the cost model only after a scale-invariance check. The supplementary paper sweep shows a stable throughput plateau from `192^3` for the tested variants.

