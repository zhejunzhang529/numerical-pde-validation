# 各向异性扩散中的谱结构与实现取舍

## 1. 研究问题

本研究用常系数各向异性扩散作为受控问题，区分算法收敛、存储表示、实现变体和 OpenMP 并行的影响。核心问题是：line-PCG 沿强耦合方向构造预条件器时，迭代数和实际时间如何变化；CSR 与 matrix-free 的差异是否一致；线程扩展在不同网格上何时有效。144 模态制造右端项是求解器压力测试，不是物理数据。

## 2. 数学模型与谱机制

实际离散算子采用 row-major 排列：
\[
A=I\otimes T+\varepsilon T\otimes I,
\]
line 预条件矩阵为：
\[
M=I\otimes(T+2\varepsilon h^{-2}I).
\]
它直接处理主耦合方向的线性块，改变 \(M^{-1}A\) 的特征值分布。均匀网格常系数算子的对角线是常数，因此 Jacobi 在这里主要是标量缩放，不会在精确算术中改善条件数。谱聚集可以解释迭代数下降，但具体 RHS 仍会影响实际残差轨迹和时间。

## 3. 实验协议

所有 V2 案例使用 float64、零初值、seed 20261027 的固定 144 模态制造解，rtol=1e-10、atol=0、maxiter=10000。每个 \(\varepsilon\) 都重新计算 \(b=A(\varepsilon)u\)。求解器在接受递推残差候选前显式重算真实残差。

算法收敛网格共有 60 个数学配置：\(n=128,256,512,1024\)，五个 \(\varepsilon=10^{-4},10^{-3},10^{-2},10^{-1},1\)，以及 CG、Jacobi-PCG、line-PCG。原有 45 条记录和 4 条符合条件的 1024 pilot 被复用，只新增其余 11 条 1024 单次求解；新增运行耗时 167.92 秒，不作为七次正式计时。

solve 时间包括工作向量重置、迭代、候选真实残差验证和最终真实残差验证，不包括输入输出及算子/预条件器 setup。total 是 solve 加保存的算子、预条件器和 workspace setup；同一七次重复中的 setup 是共享记录，不是七次独立 setup 测量。表格同时保存中位数、IQR 和总体标准差。OpenMP 强扩展定义为：
\[
S(p)=T_{OMP1}/T_{OMPp},\qquad E(p)=S(p)/p.
\]

## 4. 收敛与 residual gap

新增 1024 扫描的迭代数如下：

| \(\varepsilon\) | CG | Jacobi-PCG | line-PCG |
|---:|---:|---:|---:|
| 1e-4 | 2730 | 2730 | 29 |
| 1e-3 | 4076 | 4076 | 119 |
| 1e-2 | 5636 | 5636 | 565 |
| 1e-1 | 4841 | 4842 | 1449 |
| 1 | 3131 | 3132 | 2397 |

15 个配置的最终真实相对残差均低于固定阈值。新增运行中有 6 次先拒绝递推残差候选，继续一次迭代后通过；细节见 results/sc1_hpc_formal_v2_analysis/rejected_candidates.csv。完整 60 点扫描中有 8 次候选拒绝，另外两次来自既有的 n=512 和 n=1024 pilot 记录。

原 V1 的 n=512、\(\varepsilon=0.1\) 失败案例仍单独保存。递推残差先达到阈值，但重算真实残差略高于阈值；V2 拒绝该点并在下一次迭代通过。这个结果说明存在有限精度下的 residual gap，但不能证明 residual gap 是所有失败的唯一原因。

## 5. 算法取舍

在 n=1024、\(\varepsilon=1e-4\)，line-PCG 需要 29 次迭代，CG 需要 2730 次；在 \(\varepsilon=1e-2\)，对应为 565 与 5636 次。Jacobi-PCG 在本常对角算子上与 CG 基本重合。到了 \(\varepsilon=1\)，line-PCG 为 2397 次，CG 为 3131 次，迭代优势缩小。因此不能把迭代下降直接写成普遍的运行时间加速。

n=512 的正式算法计时显示，\(\varepsilon=1e-4\) 时 CG 与 line-PCG total 中位数分别为 1.248099 s 和 0.036487 s；\(\varepsilon=1\) 时则为 1.473111 s 和 2.609185 s。同一预条件器并非在整个参数范围内都更快。

## 6. 矩阵表示

在 n=512、\(\varepsilon=1e-4\)，CSR CG、CSR line-PCG、matrix-free CG、matrix-free line-PCG 和 reduced-copy line-PCG 的 total 中位数分别为 1.774795、0.049854、1.267169、0.037132 和 0.037903 s。这个实现对照中 reduced-copy 慢约 2.1%。报告表使用的另一组累计测量中，对应 baseline 和 Reduced 中位数为 0.03856179 s 和 0.03791096 s，因此 Reduced 快 1.7%。两组测量都保留，不能互换。CSR 与 matrix-free 同时改变了存储和实现，不能把差异单独归因于存储格式。

## 7. Profiling 指导的优化

profiling 图以完整 solve 时间为分母。以 n=512、\(\varepsilon=1e-4\)、1 thread 为例，预条件器约占 51.3%，dot/reduction 32.3%，operator 8.3%，vector update 5.8%，真实残差验证 2.1%，未归类部分约 0.2%。这些是软件模块计时，不是硬件计数器结果，不能据此断言 memory-bound、compute-bound、cache、带宽或性能核/效率核调度原因。

theoretical_cost_model.csv 给出修正后的源码级估计：matrix-free 内部点为 8 FLOPs、48 个逻辑字节；CSR 内部代数行为 10 FLOPs，无 row-pointer 复用时为 116 个逻辑字节，理想共享端点指针时为 112 个。它区分逻辑向量/索引访问和实际 DRAM 流量，不是实测内存带宽。

## 8. OpenMP 强扩展

对 \(\varepsilon=10^{-2}\)，以 OpenMP-1 为分母，12 线程 total speedup 在 n=128、256、512、1024 分别约为 0.43、1.63、3.45、4.73。小网格的变慢被保留，未挑选有利配置。serial C++ 是另一个基线，不能替代 OpenMP-1 进入 \(S(p)\) 的定义。

## 9. 累计优化链

n=512、\(\varepsilon=1e-4\) 和 \(1e-2\) 分别沿着 CSR CG serial、CSR line-PCG serial、matrix-free line-PCG serial、reduced-copy serial、OpenMP-1、OpenMP-4、OpenMP-12 七个阶段记录。\(\varepsilon=1e-4\) 的 total 从 1.779948 s 降到 0.013294 s，累计比约 133.89；\(\varepsilon=1e-2\) 从 3.725830 s 降到 0.207457 s，约 17.96。这是完整优化链的比值，不是单独的 OpenMP 加速；OpenMP-4 和 OpenMP-12 是替代方案，不能相乘。

## 10. 局限与结论

证据限于常系数 PDE、固定制造 RHS、单台 Apple arm64 机器和当前编译器运行时。V2 审计覆盖 200 个逻辑记录和 962 次 timed execution，所有保存的计时结果均通过真实残差检查。没有测得峰值 RSS、内存带宽或硬件性能计数器。当前结果支持有条件的结论：当 line block 与主耦合方向匹配时，line-PCG 可以显著减少迭代，但实际时间收益仍取决于 \(\varepsilon\)、网格、表示方式和线程数，不能推广为普遍预条件器或缩放定律。

全部分析表和图由 src/analyze_sc1_hpc_formal_v2.py 从保存 JSON 读取生成，不覆盖原 V1/V2 结果目录。
