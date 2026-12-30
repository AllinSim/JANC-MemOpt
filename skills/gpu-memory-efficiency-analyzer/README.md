
# GPU Memory Efficiency Analyzer

## 中文版

### 用途与权威来源

GPU Memory Efficiency Analyzer 用于分析 CFD 和科学计算 GPU 求解器的显存容量效率，覆盖理论显存下界、单 GPU 最大网格、显存效率、Roofline、算子融合边界和 GPU-hour 成本。

定义、公式、模块名称、版本名称和论文结果以最新论文为准：

~~~text
manuscript/elsarticle_submission/main_5p_2col.tex
~~~

旧报告、旧脚本或旧记录与论文冲突时，以论文为准。

### 论文术语

- 逻辑模块：M1--M13
- 完整时间步：J1--J7
- MUSCL 路径：V0、V0-MUSCL、V0-GS5、V1a、V1b、V2、V3a、V3b
- WENO5-JS 对照：J5-V0、J5-V2、J5-V3a
- GS5*：保持 GS5 算法和迭代顺序，使用 SoA 布局、单一温度输入和标量时间步的紧凑化化学核
- Reuse：通过简化接口和 XLA 实现跨 RK 子步的工作区及阶段状态复用

逻辑模块是分析单元，不代表必须对应一个独立 GPU kernel。

### 目录结构

~~~text
gpu-memory-efficiency-analyzer/
├── SKILL.md
├── README.md
├── references/
│   ├── paper_lower_bounds.md
│   ├── memory_contract_rules.md
│   ├── fusion_optimization_playbook.md
│   └── roofline_and_microarch.md
└── scripts/
    ├── capacity_search.py
    ├── roofline_profile.py
    └── plot_memory_efficiency.py
~~~

### 推荐流程

1. 区分单模块和完整时间步。
2. 追踪源码调用关系，记录接口、dtype、网格、ghost layers、面数量和辅助场。
3. 建立存储契约，区分物理 I/O、工作区、持久化支持数据、临时数组和运行时开销。
4. 推导理论下界。不要把独立模块下界简单相加作为完整时间步下界。
5. 测量可用显存、最大通过网格、OOM 端点、单步时间和吞吐率。
6. 在论文代表性网格 112 x 64 x 256 上独立进行 Roofline 测量。
7. 结合显存效率和 Roofline 位置诊断数组物化、接口冗余、局部重算、寄存器压力和指令缓存问题。
8. 运行四类数值验证并检查跨版本等价性和三维方向一致性。
9. 确认吞吐率达到稳定平台后，再估算多 GPU 数量和 GPU-hour 成本。

### 核心公式

~~~text
b = 4 B
K = M / (N b)
K_lower = (B_X + B_Y + B_C + B_W) / (N b)

M_LB(N) = K_lower N b
N_LB,max = M_GPU,avail / (K_lower b)
alpha = K_lower N_max b / M_GPU,avail
      = N_max / N_LB,max
~~~

三维 Cartesian 网格：

~~~text
N   = n_x n_y n_z
N_g = (n_x + 2 n_g)(n_y + 2 n_g)(n_z + 2 n_g)
N_f = (n_x + 1)n_y n_z + n_x(n_y + 1)n_z + n_x n_y(n_z + 1)
r_g = N_g / N
r_f = N_f / N
~~~

JANC 基准使用 D = 13、n_g = 3、A = (gamma, T)。代表性下界为 reconstruction 的 13 r_g + 26 r_f、face flux 的 39 r_f、flux divergence 的 13 + 13 r_f、GS5 chemistry 的 28、NASA7 的 14、NASA7 plus Halley7 的 12，以及两个完整状态集合共存时 TVD-RK3 的 2(D + D_a)。

这些是理论接口下界，不是具体实现的实测峰值。

### 脚本

Capacity search：

~~~text
python scripts/capacity_search.py ADAPTER --label V3a --kind algorithm --scope data --precision fp32 --output results/v3a_capacity.json
~~~

Roofline profile：

~~~text
python scripts/roofline_profile.py ADAPTER --case V3a --output results/v3a_roofline.json --artifact-dir results/v3a_roofline_artifacts
~~~

Plot and summarize：

~~~text
python scripts/plot_memory_efficiency.py results/v0_capacity.json results/v3a_capacity.json --roofline results/v3a_roofline.json --output-dir results/figures --lang en
~~~

容量搜索应尽量在新进程中运行。JSON 结果是测量证据，不能替代存储契约和理论下界。完整时间步使用同步壁钟时间，单模块或单融合 kernel 使用 active GPU time。缺失计数器应标为 unavailable。

### JANC 论文基准

- 9 species
- 19-step Jachimowski H2/O2/N2 mechanism
- 13 conserved variables
- NASA7 thermodynamics
- 3 ghost-cell layers
- FP32
- 3D periodic Cartesian grids
- NVIDIA Tesla V100-SXM2-16GB
- calibrated available memory approximately 15.755 GiB
- Python 3.10.12
- JAX, jaxlib and jax-cuda12-plugin 0.6.2
- NVIDIA driver 550.163.01

论文中的 V100 Roofline reference 为 13.25 TFLOP/s achievable FP32 FMA ceiling、792.0--829.9 GB/s HBM2 bandwidth 和约 16.0 FLOP/B ridge point。

### 论文代表性结果

- M1 GS5：约 9.2% memory efficiency
- M2 MUSCL：约 47.8% memory efficiency
- pure JAX/XLA full-step V0：约 7.4%
- V2：约 47.7%，约 72.0 million cells
- V3a：62.8%，约 94.8 million cells on one 16 GB V100
- V3a steady-state throughput：约 47.9 million cells/s
- V2 fixed-grid MUSCL throughput：约 48.7 million cells/s
- V3a 和 J5-V3a 在 stencil-to-cell-local dependency boundary 停止融合
- V3b 是需要 double buffering 的 single mega-kernel control，并受到 instruction-cache pressure 影响

论文报告优化后的 MUSCL 路径相对基线提升超过六倍。在 10^8 cells、10^4 steps 的成本研究中，GPU 数量约减少 8.5 倍。

### 数值验证

1. 0D constant-volume adiabatic ignition
2. 1D smooth entropy-wave advection
3. high-Mach pure-nitrogen symmetric shock tube
4. 1D self-sustaining ZND detonation

还应检查 V3a/V3b 相对于 V2、J5-V3a 相对于 J5-V2、x/y/z isotropy 和 normalized L2 differences。论文报告这些优化版本之间为 bitwise identical，相对 pure JAX baseline 的 normalized L2 difference 为 10^-6--10^-5。

### 校验和打包

~~~text
python C:\Users\Kanty\.agents\skills\skill-creator-0.1.0\scripts\quick_validate.py gpu-memory-efficiency-analyzer
python C:\Users\Kanty\.agents\skills\skill-creator-0.1.0\scripts\package_skill.py gpu-memory-efficiency-analyzer gpu-memory-efficiency-analyzer-package
~~~

### 证据规则

每份报告都要区分 theoretical lower bound、measured memory and timing、derived estimate 和 unavailable evidence。不要只根据一次计时变化断言硬件瓶颈。容量、吞吐、效率、加速比和因果结论应尽量使用相同 GPU、网格、精度、输入、编译路径和正确性契约下的配对测量。

---

## English Version

### Purpose and authority

GPU Memory Efficiency Analyzer evaluates GPU memory-capacity efficiency for CFD and scientific-computing solvers. It covers theoretical memory lower bounds, maximum verified grid size, single-GPU efficiency, Roofline analysis, fusion boundaries, and GPU-hour cost.

The authoritative paper is:

~~~text
manuscript/elsarticle_submission/main_5p_2col.tex
~~~

Use the paper when an older report, script, or archive conflicts with it.

### Paper-aligned terms

- Logical modules: M1--M13
- Full-time-step baselines: J1--J7
- MUSCL path: V0, V0-MUSCL, V0-GS5, V1a, V1b, V2, V3a, V3b
- WENO5-JS controls: J5-V0, J5-V2, J5-V3a
- GS5*: compact GS5 chemistry preserving the algorithm and iteration order with a structure-of-arrays layout, one temperature input, and a scalar time step
- Reuse: cross-RK-substep workspace and stage-state reuse enabled by simplified interfaces and XLA

Logical modules are analysis units. They do not imply one GPU kernel launch per module.

### Workflow

1. Identify a module-level or full-step evaluation.
2. Trace the source call path and record interfaces, dtypes, grid shape, ghost layers, face count, and auxiliary fields.
3. Declare a storage contract for physical I/O, persistent fields, workspaces, temporary arrays, and runtime overhead.
4. Derive the lower bound without summing isolated module bounds into a full-step bound.
5. Measure available memory, maximum passing grid, OOM endpoint, timing, and throughput.
6. Run the fixed-grid Roofline profile on 112 x 64 x 256 when the interface matches the paper.
7. Diagnose materialized arrays, redundant interfaces, local recomputation, register pressure, and instruction-cache effects.
8. Run all four numerical validation families and check cross-version and directional equivalence.
9. Estimate multi-GPU count and GPU-hour cost after verifying throughput scale invariance.

### Scripts

Capacity search:

~~~text
python scripts/capacity_search.py ADAPTER --label V3a --kind algorithm --scope data --precision fp32 --output results/v3a_capacity.json
~~~

Roofline profile:

~~~text
python scripts/roofline_profile.py ADAPTER --case V3a --output results/v3a_roofline.json --artifact-dir results/v3a_roofline_artifacts
~~~

Plot and summarize:

~~~text
python scripts/plot_memory_efficiency.py results/v0_capacity.json results/v3a_capacity.json --roofline results/v3a_roofline.json --output-dir results/figures --lang en
~~~

Run capacity candidates in fresh processes when possible. Treat JSON output as measurement evidence, not as a replacement for the storage contract. Use synchronized wall-clock time for complete steps and active GPU time for isolated modules or single fused kernels. Mark missing counters as unavailable.

### JANC benchmark configuration

The paper uses 9 species, a 19-step Jachimowski H2/O2/N2 mechanism, 13 conserved variables, NASA7 thermodynamics, 3 ghost-cell layers, FP32, 3D periodic Cartesian grids, and an NVIDIA Tesla V100-SXM2-16GB with approximately 15.755 GiB calibrated available memory. The software environment is Python 3.10.12, JAX/jaxlib/jax-cuda12-plugin 0.6.2, and NVIDIA driver 550.163.01.

The V100 Roofline reference is 13.25 TFLOP/s achievable FP32 FMA, 792.0--829.9 GB/s HBM2 bandwidth, and a ridge point near 16.0 FLOP/B.

### Representative paper results

- M1 GS5: approximately 9.2% memory efficiency
- M2 MUSCL: approximately 47.8%
- Pure JAX/XLA full-step V0: approximately 7.4%
- V2: approximately 47.7% and approximately 72.0 million cells
- V3a: 62.8% and approximately 94.8 million cells on one 16 GB V100
- V3a steady-state throughput: approximately 47.9 million cells/s
- V2 fixed-grid MUSCL throughput: approximately 48.7 million cells/s
- V3a and J5-V3a stop at the stencil-to-cell-local dependency boundary
- V3b is a single mega-kernel control that needs double buffering and suffers instruction-cache pressure

The paper reports more than a sixfold speedup along the optimized MUSCL path and an approximately 8.5x GPU-count reduction for the representative 10^8-cell, 10^4-step cost study.

### Numerical validation

Use:

1. 0D constant-volume adiabatic ignition
2. 1D smooth entropy-wave advection
3. High-Mach pure-nitrogen symmetric shock tube
4. 1D self-sustaining ZND detonation

Also check V3a/V3b against V2, J5-V3a against J5-V2, x/y/z isotropy, and normalized L2 differences relative to the pure JAX baselines. The paper reports bitwise identity within each optimized comparison and normalized L2 differences of 10^-6--10^-5 against the corresponding pure JAX baselines.

### Validation and packaging

~~~text
python C:\Users\Kanty\.agents\skills\skill-creator-0.1.0\scripts\quick_validate.py gpu-memory-efficiency-analyzer
python C:\Users\Kanty\.agents\skills\skill-creator-0.1.0\scripts\package_skill.py gpu-memory-efficiency-analyzer gpu-memory-efficiency-analyzer-package
~~~

### Evidence rules

Keep theoretical lower bounds, measured memory and timing, derived estimates, and unavailable evidence separate. Do not infer a hardware bottleneck from one timing change. Capacity, throughput, efficiency, speedup, and causal claims should use paired measurements under the same GPU, grid, precision, input, compilation path, and correctness contract whenever possible.
