# 各向异性扩散求解器：谱结构与 OpenMP 扩展

## 研究问题

项目研究一个可严格验证的二维常系数各向异性扩散方程：
\(-\nabla\cdot(\mathrm{diag}(1,\varepsilon)\nabla u)=f\)，定义域为
((0,1)^2)，边界为齐次 Dirichlet。重点不是制造一个物理应用，而是区分三
种效应：离散误差、预条件器带来的算法收益、以及 C++/OpenMP 实现带来的
实际性能收益。

## 离散和推导

网格有每方向 (n) 个内部点，(h=1/(n+1))，
\(T=h^{-2}\mathrm{tridiag}(-1,2,-1)\)，代码实际使用
\(A=I\otimes T+\varepsilon T\otimes I\)。令列索引和行索引分别为
\(i,j=1,\ldots,n\)，\(x_i=ih\)、\(y_j=jh\)，零起始 row-major 存储索引为
`k=(j-1)*n+(i-1)`，其中列/\(x\) 方向连续。Python 版本是 SciPy CSR；C++ 第一版是
matrix-free 五点 stencil，二者数学一致但计时不能混写成语言对比。

离散正弦向量
\(v^{(p,q)}_{j,i}=\sin(p\pi i h)\sin(q\pi j h)\) 是特征向量，
其中 p 沿连续的列/\(x\) 方向，q 沿行/\(y\) 方向；特征值为
\(\lambda_{pq}=\mu_p+\varepsilon\mu_q\)，其中
\(\mu_r=4h^{-2}\sin^2(r\pi/(2(n+1)))\)。因此单一正弦制造解从零初值做 CG 时，
右端项与一个特征向量成比例，第一步 α 正好为 (1/\lambda_{pq})，精确算术下
一步收敛。

由于两个 Kronecker 项共享同一个一维正弦基，每个二维特征值按下式给出，
\(\kappa(A)=(\mu_{max}+\varepsilon\mu_{max})/(\mu_{min}+\varepsilon\mu_{min})
=\mu_{max}/\mu_{min}\)，所以在等距正方形网格和常系数假设下不依赖
各向异性参数。代码实际的 line 预条件器是
\(M=I\otimes(T+2\varepsilon h^{-2}I)\)，即 A 的直接块对角，不是遗漏横向
对角位移的 (I\otimes T)。其谱为
\(\theta_{pq}=(\mu_p+\varepsilon\mu_q)/(\mu_p+2\varepsilon h^{-2})\)，
并得到 \(\kappa(M^{-1}A)=(1+\varepsilon\kappa(T))/(1+\varepsilon)\)。

## 实验和正确性

单模态实验只验证离散特征结构和离散精度；五模态检查有限维 CG 的有限步性质；
144 模态和全离散谱是求解器压力测试。五模态超过五步目前只保留“有限精度导致
共轭性和递推残差关系不再精确”的解释，没有把它写成已经由单独诊断证明的唯一
原因。

七点诊断中，line-PCG 使用 8--67 步，CG 和 Jacobi-PCG 使用 321--699 步，
21 条真实相对残差均满足阈值。由于常系数对角线只是标量，Jacobi-PCG 与 CG
重合；line block 则保留强耦合方向的结构。这是固定构造解族下的算法诊断，
不等同于相同比例的运行时间加速，也不外推到所有 RHS。原有 `n=16,
\varepsilon=0.01` 残差历史和端点谱图保留为补充证据；`n=256` 正式计时结果
仍单独报告 141 对 1400 步。

制造解使用 (L^2_h=h\|e\|_2) 和 (L^\infty) 误差，并按真实网格比例
计算收敛阶。\(\varepsilon=1\) 时，n=16→32 的阶约为 2.0019 和 1.9924，
n=64→96 的阶约为 2.0002 和 1.9994。单模态的代数误差接近浮点误差，因而
离散误差和代数误差没有混在一起。

正式性能 RHS 使用固定种子生成的 12×12=144 个正弦模态；系数先在解 (u) 的
谱空间归一化，同时单独记录 (b=Au) 的谱。四个固定 144 模态 RHS 的准确含义
是四个 ((n,\varepsilon)) 配置共享一套种子生成的模态系数，不是四个独立随机右端项。

SC1 另有一个七点各向异性算法诊断，ε 取
\(10^{-4},2\times10^{-4},5\times10^{-4},10^{-3},2\times10^{-3},
5\times10^{-3},10^{-2}\)，固定 n=128。它固定 144 个模态系数定义的构造解
(u)，并在每个 ε 下重新构造 \(b=A(\varepsilon)u\)。因此同一个 ε 内三种求解器
使用完全相同的 A、b 和零初值，但不同 ε 之间的 b 不相同。

## C++ 与 OpenMP 结果

正式 benchmark 使用同一个 RHS、零初值、容差 (10^{-10})、一轮 warm-up、七次
重复，排除 I/O；报告 setup、median solve、total 和真实重算残差。三种求解器为
CG、Jacobi-PCG、line-PCG。serial C++、OpenMP-1 和多线程结果分开比较；OpenMP-1
包含 runtime 开销，不能当作 serial 可执行文件的同义词。

在 n=256、ε=0.01 时，serial 总时间分别为 CG 0.4264 s、Jacobi-PCG 0.4271 s、
line-PCG 0.0848 s；最佳测试配置为 4 线程，对应 0.2426、0.2426、0.0387 s，
相对 serial 加速比分别约 1.76、1.76、2.19。在 n=256、ε=10^-4 时，serial
为 0.1991、0.2009、0.00726 s；最佳线程数分别为 4、2、4，加速比约 1.76、1.32、
2.22。所有正式运行都通过真实相对残差检查。

同一求解器的并行收益按 `S(p)=T_OpenMP-1/T_OpenMP-p`、`E(p)=S(p)/p`
计算，另报 `T_serial/T_OpenMP-p`；这些实现收益不与预条件器造成的算法收益混合。

n=128 时 OpenMP 开销使 CG 和 Jacobi-PCG 通常不如 serial；line-PCG 仍有小幅收益。
n=256 时 4 线程常较好，但长运行的计时波动也更大。图中误差条是同一配置七次
solve 时间的总体标准差，计算时以七次重复数为分母。没有测量硬件计数器、缓存、带宽或性能核/效率核，因此不对
性能变化作这些因果归因。补验加速比按 T_serial/T_OpenMP-4 计算，2.133 和 2.110
对应正确方向；审计同时核对 T_serial/T_OpenMP-1 和 T_OpenMP-1/T_OpenMP。

外部审阅后补充修复了 benchmark：每次 timed solve 现在都会保存
`converged`、`iterations` 和重新计算的真实相对残差，并在计时结束后检查。只补
跑了 n=256、ε=0.01 和 10^-4 的 serial、OpenMP-1、OpenMP-4；原完整线程扫描
保留不变，补验结果单独标记，未用来替换原时间或重新选择最佳线程。补验共包含 126 次
timed solver executions，三个求解器各 42 次，全部通过 10^-10 残差检查；结果表和 JSON 位于
`results/external_review_benchmark_report.md` 与
`results/external_review_benchmark.json`。

## 局限和下一步

当前模型限于常系数、等距方网格、齐次 Dirichlet；没有物理应用场景。Python CSR
和 C++ matrix-free 的时间不能直接当作语言比较。机器只有一台 Apple arm64，网格
到 n=256，RHS 是算法压力测试而非物理载荷。

允许的额外 A（交错重复代表性计时）和 B（一个更大网格）均未扩展：本次补验只是
对已有 n=256 配置增加 timed-solve 正确性记录，不是新的线程扫描；n=128 与 n=256
已经提供了有限规模比较，报告也不外推到更大规模。是否继续测量单次 apply 或更大
网格，留给老师决定。

