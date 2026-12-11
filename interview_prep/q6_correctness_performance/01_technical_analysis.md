# Q6 · 先说清楚什么样的输出可以交付

**RESUME CLAIM**　IXRT 插件在保持数值正确的条件下，算子延迟降低 38%。实习还包含 C++ 基准/GPU profiling、模型级 PyTorch 对照与 CI。实际插件 oracle、误差限、批准过程属于 **REQUIRES CONFIRMATION**。以下是判断一次优化能否接受的方法。

### 从数学式到应用结果

| 层次 | 举例与判断 |
|---|---|
| 数学等价 | 实数中 (a+b)+c=a+(b+c)。证明公式只是第一步。 |
| 浮点行为 | 有限位数让每步舍入。不同结合顺序可能产生不同浮点值；若合同规定某种顺序或可复现模式，也要遵守。 |
| 逐位相同 | 比较编码的每一位。+0 与 −0 数值相等但位不同。索引、计数常要求精确值；确定性测试还可能要求同环境每次输出一致。 |
| 逐元素容差 | 检查 abs(out−ref) ≤ atol+rtol×abs(ref)。atol 给零附近一个绝对尺度，rtol 随幅值放宽。先验 shape、布局、有限值及 NaN/Inf 语义。 |
| 模型准确率 | 分类用 top-1/top-5、检测可用 mAP。大多数样本正确可能掩盖少数特定场景失败。 |
| 应用语义 | 分数在 0.5 附近时很小的误差就可能翻转决策；重叠阈值附近可能多保留或少保留一个框。若阈值决策是硬性要求，需要单独测试。 |

### FP16 和 FP32 实际能表示什么

二进制浮点数用符号、指数和有效数字表示。正常数的相对间距大致固定，绝对间距随数值变大。下表是 IEEE 常见格式；具体硬件是否把次正规数冲为零须查运行模式。

| 格式 | 指数位 / 含隐含位的有效位 | 最大有限值 | 最小正正常数 / 次正规数 | 1 后一个数的间距 |
|---|---|---:|---|---|
| FP16 | 5 / 11 | 65504 | 2^-14 / 2^-24 | 2^-10 |
| FP32 | 8 / 24 | 约 3.40×10^38 | 2^-126 / 2^-149 | 2^-23 |

**TECHNICAL INFERENCE**　在常见的“舍入到最近，正中取偶”下，2048 和 2050 都是 FP16 数，2049 正好在中间，舍入为 2048。求和长度增加意味着更多次舍入；大正数和大负数相消后，先前的绝对误差可能占剩余结果的大部分。FP32 累加可以保存更多小贡献。输入转 FP16 时已经丢失的信息无法由宽累加器找回。溢出可能产生 Inf，微小数可能下溢到零。许多层连续计算时，误差可能缩小，也可能因增益、归一化或阈值而放大。[本机对照](02_experiment_results.md)

### 三种优化的收益、代价与拒绝条件

| 技术 | 值得尝试的原因 | 需要守住的约束 | 如何决定 |
|---|---|---|---|
| 融合 | 单消费者中间量可留在寄存器，少一次写回、读回和 launch | 存活值更多会增加寄存器压力、降低可驻留 warp 数或 spill；去掉中间类型转换、改变 FMA 舍入，调试更复杂 | 比较插件所有阶段和其他消费者；模型精度失败、目标 shape 尾延迟退化或维护成本过高时保留基线 |
| 合并访存 | 同一指令中邻近 lane 访问连续对齐的地址，可减少全局内存事务 | 线程到元素的映射必须保持；尾块、非连续输入、矩形 shape、对齐和转置成本不能漏算 | 把 layout 转换计入耗时；用标有行列和 batch 的输入查错位 |
| warp 协作 | shuffle 让组内 lane 交换寄存器值，可能省共享内存读写与块屏障 | 归约树更改求和顺序；掩码列出的 lane 必须正确参与，访问的来源必须有效；跨 warp 仍要汇合 | 对 1、31、32、33 和奇数长度比较。可令完整 warp 参与，无效元素填加法单位元 0；跨 warp 共享小计时保留所需同步 |

公开 YOLOX 的逐位置解码无显式 shuffle；DeepSpark 的 WelfordWarpReduce 用 shuffle 合并计数、均值与平方偏差和。Welford 用分组统计合并估计方差，避免直接用两个相近的大数计算 E[x²]−E[x]²。历史 CUTLASS 的 LinearCombinationRelu 在输出阶段缩放累加值、合并源矩阵并激活；融合边界适合检查转换和舍入。三处代码是技术依据。[YOLOX](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L29) · [Welford](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/audio/speech_recognition/transformer_asr/ixrt/faster_layer_norm/transformer_helper.cuh#L68) · [CUTLASS epilogue](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/include/cutlass/epilogue/thread/linear_combination_relu.h#L160)
