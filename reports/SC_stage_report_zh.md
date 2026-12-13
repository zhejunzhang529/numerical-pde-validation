# 各向异性扩散的预条件与 OpenMP 扩展

代码仓库：
https://github.com/zhejunzhang529/numerical-pde-validation

**研究背景。** 各向异性扩散的求解成本同时取决于迭代收敛速度和单次迭代
成本。本研究分别考察方向匹配的预条件、矩阵表示以及共享内存并行对获得
验证解所需时间的影响。

**方法。** 在单位正方形、齐次 Dirichlet 边界上求解
`-div(diag(1,epsilon) grad u)=f`。令 `h=1/(n+1)`，
`T=h^{-2} tridiag(-1,2,-1)`，则

`A=I⊗T+epsilon T⊗I`，
`M=I⊗(T+2 epsilon h^{-2}I)`。

`M` 是按行分组的 line block-Jacobi 预条件器，同一个三对角分解只准备一次并
重复使用。固定 `n` 时，`epsilon` 越小，预条件后的特征值越聚集到 1 附近，
这解释了强各向异性下 line 预条件的收敛优势。使用
`mu_r=4h^{-2} sin^2(r pi/[2(n+1)])`，对应谱为
`theta_pq=(mu_p+epsilon mu_q)/(mu_p+2 epsilon h^{-2})`，即 `M^{-1}A` 的特征值。

固定 144 模态制造解，并对每个 epsilon 重新构造 `b=A(epsilon)u`。所有求解器
使用双精度和零初值；只有重新计算的真实相对残差
`||b-Ax||_2/||b||_2 <= 1e-10` 才接受。

**结果与讨论。** 在强各向异性 `epsilon=1e-4`、`n=512` 下，line-PCG 使用
16 次迭代、0.0365 s；CG 使用 1333 次、1.25 s，测得时间比约为 34.2 倍。
在 `epsilon=1` 时，line-PCG 仍较少迭代（1192 对 1554），但时间为 2.61 s，
高于 CG 的 1.47 s，因此迭代次数减少不保证墙钟时间降低。图 1 将完全重合的
CG 与 Jacobi-PCG 收敛曲线合并显示，原始三算法数据保留在
`figure_1_convergence_summary.csv`。

CSR 表示压缩稀疏行算子，MF 表示 matrix-free stencil，Reduced 表示去除 line
apply 中冗余复制和输出初始化的变体。在六个共同的 serial line-PCG 案例中，
MF 比 CSR 快约 1.16--1.46 倍；这同时改变了存储表示和算子实现，不能归结为单一
硬件内存因素。profiling 显示 line 预条件器是单线程最大单项成本，因此测试
Reduced。六个 serial 对照中有五个的中位数更低。在 `n=512, epsilon=1e-4` 时，
Reduced 在实现对照中慢 2.1%，但在 Table 1 使用的另一组独立测量中快 1.7%。

在 `n=512, epsilon=1e-2` 下，预条件器占完整求解时间的比例由 1 线程的 52.5%
降至 12 线程的 31.7%，dot/reduction 由 32.6% 升至 40.4%。`n=128,256,512,1024`
的 12 线程加速比分别为 0.43、1.63、3.45、4.73。这些是模块计时占比，不是
硬件瓶颈诊断。累计表由完整精度保存记录动态生成。

证据范围限于常系数模型、固定制造解族、单台 Apple M3 Pro 及记录中的编译器和
运行时。理论 arithmetic intensity 是逻辑访问估计，不是实测 DRAM 流量；未记录
峰值 RSS 和硬件计数器。固定的 144 模态制造解在每个 epsilon 下分别给出
`b=A(epsilon)u`，同一配置内的实现共享该 `A` 和 `b`。图 1(b) 使用七次 solve
时间的中位数和 IQR，每次时间均加上同一个实测 setup 成本。

## 参考文献

Hestenes, M. R. and Stiefel, E. (1952), *Journal of Research of the National
Bureau of Standards*, 49, 409--436, DOI: 10.6028/jres.049.044。

Saad, Y. (2003), *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM。

Williams, S., Waterman, A. and Patterson, D. (2009), *Communications of the
ACM*, 52(4), 65--76, DOI: 10.1145/1498765.1498785。
