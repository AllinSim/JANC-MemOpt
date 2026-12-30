
# JANC V3a

[English](README.md) | [简体中文](README.zh-CN.md)

JANC V3a 是一个紧凑的 CUDA/JAX 三维反应流求解器实现。它使用两个 CUDA kernel 完成每个 TVD-RK3 子步，在单张 NVIDIA GPU 上推进包含 9 个组分和 19 步反应机理的氢气-空气混合物。

本仓库包含 V3a 源码，以及用于推导显存理论下界、测量单卡容量和吞吐率、分析算子融合路径的显存效率分析 skill。

## 主要内容

- 带 minmod 限制器的 MUSCL 重构
- HLLC 面通量和周期索引
- 五次 Gauss-Seidel 迭代的点隐式 GS5 化学积分
- NASA7 热力学和 Halley 温度反解
- 三阶段 TVD-RK3 时间推进
- 由 JAX FFI 调用的原生 CUDA kernel
- 对流 kernel 完成邻域读取后进行阶段状态原地复用
- 基于 FP32 归档参考结果的回归检查

## 目录结构

~~~text
.
├── src/
│   ├── convection.cuh
│   ├── chemistry.cuh
│   ├── thermo.cuh
│   ├── mechanism.cuh
│   ├── kernels.cu
│   ├── ffi.cc
│   └── launch.h
├── v3a.py
├── check.py
├── reference.csv
├── Makefile
├── README.md
├── README.zh-CN.md
└── skills/
    └── gpu-memory-efficiency-analyzer/
~~~

## 环境要求

- Linux x86-64
- 安装兼容驱动的 NVIDIA GPU
- CUDA Toolkit 12.x，并且 nvcc 在 PATH 中
- 兼容 CUDA 的 C++17 编译器
- GNU Make
- Python 3.11
- JAX、jaxlib 和 jax-cuda12-plugin 0.6.2
- NumPy 1.26.4

Makefile 使用 arch=native 针对本机 GPU 编译，并通过 --fmad=false 禁止 FMA 合并。更换 GPU 架构或 JAX 环境后，请执行 make -B 重新编译。

## 编译和回归检查

在目标 GPU 主机的仓库根目录运行：

~~~sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "jax[cuda12]==0.6.2" "numpy==1.26.4"
make
python check.py
~~~

检查成功时会输出：

~~~text
V3a regression passed
~~~

检查程序会在 8 x 16 x 24 周期网格上推进一个完整时间步，确认输入数组保持不变，并将 14 个输出通道与 reference.csv 比较，容差为 rtol 2e-5 和 atol 2e-7。

## Python 接口

公开入口是 step(u, t)。

- u 的形状为 (13, nx, ny, nz)
- t 的形状为 (1, nx, ny, nz)
- 两个数组都使用 float32
- 三个空间方向的网格数都必须是 8 的正整数倍
- 只传入内部网格单元
- CUDA kernel 内部处理三个方向的周期索引

函数返回更新后的守恒量和温度。数值格式、网格间距和时间步长固定在源码中。对于新的初始场，程序不会自动调整时间步长。

## Kernel 执行顺序

每个 TVD-RK3 子步启动两个 kernel。

1. conv_residual 读取周期邻域，完成 MUSCL 重构、HLLC 面通量和通量散度。
2. stage_chem_rk3_thermo 完成本地 GS5 化学积分、RK 加权更新以及 NASA7 和 Halley 温度反解。

第一个子步保留初始状态并写入独立的中间状态。第二和第三子步在对流 kernel 完成所有邻域读取后原地复用该状态。两个 kernel 之间唯一的全网格工作数组是 13 通道的对流残差。

## 论文源文件

skill 使用 manuscript/elsarticle_submission/main_5p_2col.tex 作为权威论文源文件。

## 显存效率分析 skill

skill 位于：

~~~text
skills/gpu-memory-efficiency-analyzer/
~~~

skill 的入口文档位于：

~~~text
skills/gpu-memory-efficiency-analyzer/README.md
~~~

该 skill 以最新 JANC 显存效率论文为准，推导模块级和完整时间步下界，执行容量与 Roofline 测量，并记录从 V0 到 V3a 的优化路径。

## 可复现性说明

反应机理和热力学系数已经包含在本仓库中。编译 V3a 示例不需要额外的 JANC checkout 或反应数据库。

本仓库用于 private research。生成的共享对象和目标文件已由 .gitignore 忽略，不应提交到仓库。
