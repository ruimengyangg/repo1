# Q9 · 这个岗位在技术栈的哪一层？

### 岗位明示的职责

NVIDIA 的同名招聘记录 JR2027337（Santa Clara）明确提到 cuDNN、FlashInfer，工作包括训练与推理 kernel、代码生成器、供框架/服务使用的抽象、领域专用即时编译器与运行时，以及与框架、库和 GPU 架构工程师协作。招聘条件涉及深度学习框架或引擎、Python、C/C++；CUDA C/C++、CUTLASS DSL 等被列作相关经验。标题为 New College Grad 2027，正文亦出现 Interns 字样。这里只采用官方职位记录可读索引中的技术描述，具体分组、实际项目和招聘状态需以招聘方为准。检索于 2026-12-10。[NVIDIA 官方岗位 JR2027337](https://nvidia.wd5.myworkdayjobs.com/nvidiaexternalcareersite/job/us-ca-santa-clara/software-engineer--dl-kernel-libraries---new-college-grad-2027_jr2027337)

### 一次矩阵运算怎样走到硬件？

神经网络的一层常需要矩阵乘法，例如 X 的每一行代表一个样本，乘权重 W 后得到一行新特征。高层框架知道要算什么，库根据大小、布局与精度选择实现。kernel 把工作分给线程组，在全局内存、共享内存及寄存器之间有计划地搬运数据，再使用适合的指令。以下是生态关系；不同实现可能走不同路径。

| 名称 | 它解决的问题 | 具体例子或边界 |
|---|---|---|
| CUDA | NVIDIA 的并行计算平台与编程模型 | 用 CUDA C++ 定义 kernel、网格与线程块，使用 stream 提交工作、event 计时。[Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) |
| cuBLAS | 在 NVIDIA GPU 上执行标准稠密线性代数 | GEMM 计算 D=αAB+βC。调用方描述矩阵，库执行选定运算。[cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html) |
| cuBLASLt | 可配置的矩阵乘法接口 | 用描述符传布局、计算类型和兼容的 epilogue，按约束选择候选算法；不同形状、workspace 有不同选择。[cuBLASLt](https://docs.nvidia.com/cuda/cublas/index.html#using-the-cublaslt-api) |
| cuDNN | 面向神经网络的运算与执行计划 | 卷积或注意力等问题可描述为运算图；支持范围内可融合，比较候选执行计划。数学图和最终发射的 kernel 数属于不同层次。[图 API](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html) |
| FlashInfer | 供大模型推理服务使用的 kernel 和生成工具 | 注意力会读取先前 token 的 key/value。缓存按页放置时要从页号找到数据，序列长度分布也影响一次 batch 的工作量。[NVIDIA 技术文章](https://developer.nvidia.com/blog/run-high-performance-llm-inference-kernels-from-nvidia-using-flashinfer/) · [注意力接口](https://docs.flashinfer.ai/api/attention.html) |
| CUTLASS | 构造和理解高性能矩阵计算 kernel 的开放组件 | 分块让加载的 A/B 参与多项乘加，warp 持有局部片段，epilogue 处理最终缩放或激活。可作为学习实现的入口。[NVIDIA 分块 GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) |
| Tensor Cores | GPU 上加速受支持的矩阵乘加的硬件单元 | 支持的输入、累加精度和 tile 因架构而异。若数据供应、布局或形状不合适，峰值算力无法转化为实际低延迟。[NVIDIA Tensor Cores](https://www.nvidia.com/en-us/data-center/tensor-cores/) |

**硬件与软件协同**可以落到一个具体问题。一块矩阵的数据搬入片上后能用几次？tile 增大可以增加复用，也可能用掉更多寄存器或共享内存，减少同时驻留的工作。库还得处理不能整除 tile 的尾部、选择累加精度、测试每种支持的输入。一个高层调用隐藏了这些决定，这正是库作者的工作有趣之处。两条现实路径是服务框架通过 FlashInfer 选择注意力实现，以及代码作者用 CUTLASS 学习构建 GEMM；不能由此推断每个 cuDNN 运算必经 cuBLASLt/CUTLASS，或目标团队拥有所有这些组件。[cuDNN 与服务端的连接](https://docs.nvidia.com/cudnn/overview/) · [CUTLASS 实现原理](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)

岗位和当前文档用于解释申请动机。实习可能接触的历史实现沿用 [Q1 固定快照](../q1_performance/01_repo_analysis.md)，其中 Iluvatar CUTLASS 参考 SHA 为 d97214987a8b774fba0fb4e72d4951853a300d1e；阅读样例不能证明本人在实习中使用某个 NVIDIA 库。
