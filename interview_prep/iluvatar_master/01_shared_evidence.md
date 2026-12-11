# 共用证据表 · 先找出处，再选择人称

| 证据类别 | 可核实的陈述 | 可支持的口述与边界 |
|---|---|---|
| RESUME CLAIM | Iluvatar CoreX，2025 年 6–8 月，C++/CUDA IXRT 插件；融合、合并访存、warp 级并行，算子延迟降 38% 且保持数值正确 | Q1 讲结果，Q6 讲验收思路。无原始时间对、硬件、具体算子或独立复算。 |
| RESUME CLAIM | 移植和验证 10+ 个分类、检测、分割模型，解决不支持算子、动态形状和 FP16/FP32 差异，使用 PyTorch reference | Q4 的个人起点、Q9 的调用者视角。三类问题可能来自不同模型。 |
| RESUME CLAIM | C++ benchmarking/GPU profiling harness 覆盖 45+ 配置；P50/P95、吞吐、传输开销、kernel 利用率；新增 25+ CI 测试 | 45+ 为全工具配置数，25+ 为 CI 总数；无法由此判定 38% 对应哪种统计量。 |
| RESUME CLAIM | 修读体系结构、操作系统、荣誉线性代数、机器学习 | Q9 的学习背景。课程经历不等于使用过某个 NVIDIA 库。 |
| REPOSITORY EVIDENCE | IXRT a18bb5ea918c33c15648e958702a2ac4caa6b4b2，解码器用 pos%height；有 IXRT hook、ORT saver 和逐层指标 | Q4 的公开源码例子。[定位及链接](../q4_debugging/01_source_analysis.md) |
| REPOSITORY EVIDENCE | DeepSparkInference 7ece218cb47668aa43da07d0f8987892fe762560，有 DETR PyTorch/ORT logits 对照、分类 warm-up/同步、Welford shuffle | 可解释调试和测量的不同边界，不能认作个人贡献。[Q1 仓库分析](../q1_performance/01_repo_analysis.md) |
| REPOSITORY EVIDENCE | Iluvatar CUTLASS d97214987a8b774fba0fb4e72d4951853a300d1e，有分块 GEMM 与尾处理示例 | Q6 解释精度边界，Q9 解释学习动机。 |
| LOCAL EXPERIMENT | Q1 M1 CPU 1024² 融合 P50 390.833→232.291 µs，输出差 0，降低 40.5652% | 可说明省中间数组的原理。该 CPU 数字独立于历史 38%。[数据](../q1_performance/experiments/summary.csv) |
| LOCAL EXPERIMENT | Q4 2×3 网格 4/6 错，换成 W 后九组全对；FP16 前缀在第二项首次出现差 1；OpenCV 拒绝自定义 Square，接受 Mul | 事后表达式、数值和兼容性实验。无 IXRT GPU 端到端结论。[输出](../q4_debugging/02_experiment_results.md) |
| LOCAL EXPERIMENT | 长度 4097 的随机归约，换 FP32 累加使最大绝对差 1.715→0.02774，仍越过教学预算；门槛使用 Q1 原始计时 | Q6 可解释精度提升与达标是两个判断。另三个门槛案例是合成控制。[记录](../q6_correctness_performance/02_experiment_results.md) |
| TECHNICAL INFERENCE | 正确性契约、独立参考、首个分歧边、warp 掩码、选择性快速路径 | 用 “I’d check…” 讲可检验的方法。 |
| OFFICIAL NVIDIA SOURCE | 招聘记录点名 cuDNN、FlashInfer、代码生成和与架构团队协作 | Q9 讲岗位，其他库作为生态背景。[官方来源与说明](../q9_why_nvidia/01_nvidia_technical_research.md) |
| REQUIRES CONFIRMATION | 实习的个人事故、基线、具体修复、阈值、上线结果，及什么真正让你兴奋 | 用个人可披露笔记补齐后再改第一人称。 |

简历来自 [NVIDIA 岗位 PDF](/Users/yangruimeng/Downloads/Ruimeng_Yang_NVIDIA_DL_Kernel_Libraries.pdf)。
