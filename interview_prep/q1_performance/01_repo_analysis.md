# Q1 源码取证｜2025 年 8 月快照

**RESUME CLAIM**　与题中四条逐字相符的是[岗位简历 PDF](/Users/yangruimeng/Downloads/Ruimeng_Yang_NVIDIA_DL_Kernel_Libraries.pdf)。工作目录里没有简历，实际从 Downloads 读取。2025 年 6–8 月在 Iluvatar CoreX 任 Software Engineer Intern。简历记载 C++/CUDA 插件的算子延迟降低 38%，团队运行时相关工作还包括移植和验证 10+ 模型、为 45+ 配置建立 C++ 基准与 GPU profiling 工具、添加 25+ CI 测试。这三组数字各有范围，不能把 45 个配置都计作该插件的测速点。**REQUIRES CONFIRMATION**　个人算子、代码改动、原始计时和硬件尚无对应记录。

下文标记 **REPOSITORY EVIDENCE** 表示可以在指定版本复核。**TECHNICAL INFERENCE** 表示基于代码推导的机制或待验证的假设。**LOCAL EXPERIMENT** 只用于在本机执行并记录的结果。

| 仓库 | 实际分析版本 | 选择依据 |
|---|---|---|
| Deep-Spark/iluvatar-corex-ixrt | [a18bb5ea918c33c15648e958702a2ac4caa6b4b2](https://github.com/Deep-Spark/iluvatar-corex-ixrt/tree/a18bb5ea918c33c15648e958702a2ac4caa6b4b2)，2025-08-30；ixrt/version.py 写 1.0.0 | 本机 master HEAD f9044cbb6273f605a3f3d92c46cfedc834455be3 为 2026 年版本。从历史对象读源码。Python 包版本、插件接口版本和实习 SDK 版本是三个独立信息。 |
| Deep-Spark/DeepSparkInference | [7ece218cb47668aa43da07d0f8987892fe762560](https://github.com/Deep-Spark/DeepSparkInference/tree/7ece218cb47668aa43da07d0f8987892fe762560)，2025-08-28；git describe 为 25.06-91-g7ece218c | 本机 HEAD 9bef830c464c945dee8b2490fd6286c1d449f515。两仓均从本地 master 历史按 2025-09-01 UTC 截止选取。 |
| Iluvatar-CoreX/cutlass | [d97214987a8b774fba0fb4e72d4951853a300d1e](https://github.com/Iluvatar-CoreX/cutlass/tree/d97214987a8b774fba0fb4e72d4951853a300d1e)，提交日期 2021-04-02 | 本机没有第三份 checkout。本次通过 GitHub 按固定 SHA 读取下列四个源文件。只用于学习 GPU 实现。 |

本机复核示例，在工作区根目录运行：

```sh
git -C iluvatar-corex-ixrt show a18bb5e:samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu | nl -ba
git -C DeepSparkInference show 7ece218:models/cv/classification/ixrt_common/inference.py | nl -ba
```

## A. 主例｜YOLOX 解码器从插件入口到每个线程

**REPOSITORY EVIDENCE**　历史根 CMakeLists.txt 查找编译器、CUDA 和 IXRT 后进入 samples；samples/plugins/CMakeLists.txt 收集 .cc/.cu，构建 oss_ixrt_plugin 共享库，链接 ixrt、cudart、cublasLt，头文件通过 IXRT_INCLUDE_DIR 等路径提供。历史树没有当前 HEAD 里的顶层 include/NvInferVersion.h。Python 样例 samples/python/resnet18/utils/infer_ixrt.py 的 check_cls_result 检查首个样本的期望标签是否进入 top-k；不能用这个检查证明逐元素正确。[构建入口](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/CMakeLists.txt)

**数学任务。** 每个特征图位置预测一个候选框。设 B 为 batch，C 为类别数，H/W 为特征图高宽，P=HW，s 为特征图步幅。三个线性格式输入依次为类别概率 [B,C,H,W]、框参数 [B,4,H,W]、目标概率 [B,1,H,W]。按网格定义，中心为 ((dx+列)s,(dy+行)s)，宽高为 (exp(dw)s,exp(dh)s)。左上角为中心减半个宽高，右下角由左上角加宽高得到。每类分数为目标概率乘类别概率。源码虽定义 sigmoid，主 kernel 没有调用它。输出框形状是 **[B,4,1,P]**，分数是 **[B,C,P]**。这里 grid stride 指从特征图换算到图像坐标的比例，与内存地址步长含义不同。[kernel L25–82](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L25)

**生命周期。** REGISTER_TENSORRT_PLUGIN 注册 creator，名字 YoloxDecoder_IXRT，版本 1。createPlugin 解析 num_class、stride；也能从序列化数据恢复。configurePlugin 检查三个四维输入并保存 H/W；initialize 查询设备并使用 common_def.cuh 的固定 block 大小（Iluvatar 分支 1024，另一分支 256）。getWorkspaceSize 返回 0。运行时给 enqueue 描述符、输入输出地址和 stream；它从描述符读 batch，按 FP32/FP16 分派 YoloxDecoderImpl，向同一 stream 发射 ceil(BHW/blockSize) 个 block。tid 越界直接返回。cudaGetLastError 检查启动错误，不能作为完成计时。保存和恢复四个 int32 字段：类数、stride、高、宽。动态接口下 H/W 来自配置阶段，变化的空间形状尤其需要实测。[creator 与 enqueue](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodePlugin.cc#L197) · [平台常量](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/common/common_def.cuh)

**访存和融合。** 一个线程处理一个位置。固定 batch 和通道时，lane 对应相邻 pos，读取 bbox[base+k*P+pos]，写回同样的平面布局；类分数循环亦如此。单个线程跨通道走 P 个元素，与一条指令内相邻 lane 访问连续地址完全相容。跨 batch 边界或地址未对齐时，实际事务数可变。中心、宽高、角点及分数在一次 launch 内计算，源码没有中间全局张量、显式 shared memory、块屏障或 shuffle。变量可能进入寄存器，实际寄存器数要看编译报告。公开文件只呈现该实现，没有给出实习 A/B 基线。[线程和启动](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L29)

**正确性线索。** L42 的横坐标是 pos % height；行主序期望 pos % width。H=2、W=3、pos=2 时，正确列是 2，源码表达式给 0，中心相差 2s。方图会掩盖这一点。**LOCAL EXPERIMENT**　隔离表达式的 2×3 检查发现 4/6 处差异。[实验记录](02_experiment_results.md) **REQUIRES CONFIRMATION**　历史插件是否支持非方图、本人是否碰过这段代码均未知。

**TECHNICAL INFERENCE**　当 C 大时，每个位置需读写 C 个分数，可先估算这些字节并观察有效带宽；当 C 小时，exp 和启动成本的相对影响可能更大。可验证的下一步是按 C、H/W、batch 扫描、比较 block 大小并核对占用率与延迟。只有下游不需要全量分数且语义允许时才考虑融合筛选。逐位置的独立运算没有天然跨 lane 归约需求。

### 补充线索｜共享内存、工作区和显式 shuffle 分别在哪里？

**REPOSITORY EVIDENCE**　NMS 用分数排序后保留高分候选，抑制与已保留框交并比过高的同类候选。nmsImpl.cc 的 NMSImpl 路径把调用方提供的 workspace 划为索引、排序分数等区域，依次按类排序、allClassNMS、按图排序、gather 输出。allClassNMS.cu 用动态 shared bool 标记保留框，在选择参考框及并行更新标志之间用 __syncthreads() 协调。按排序索引取框可能分散。这里展示为何涉及跨线程依赖时不能随手移除屏障。[工作区与阶段](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/nmsImpl.cc#L30) · [共享标志](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/allClassNMS.cu#L145)

**REPOSITORY EVIDENCE**　从解码结果接入 NMS 时，框为 [B,4,1,P]，分数为 [B,C,P]。该版本校验 share_location 为真，即所有类别共享候选框坐标。设 K=max_output_boxes，四个输出依次为有效数量 [B,1]、框 [B,K,4]、分数及类别各 [B,K]。creator 注册 NMS；运行时查询 getWorkspaceSize 后把临时空间交给 enqueue，后者按输入类型调用 NMSImpl。抑制阶段按排序列表连续读索引，再按索引取框，后一次读取的 lane 地址可能分散。IoU 等于交集面积除以并集面积；代码在 IoU 严格大于阈值时抑制。该路径有多阶段 launch，抑制 kernel 使用共享标志和块屏障，源码没有显式 shuffle。排序库内部的实现另计。[入口及形状](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/nmsPlugin.cc#L215)

**TECHNICAL INFERENCE**　NMS 可先分别计时排序、抑制、收集，统计过分数阈值后的候选数。若无效候选多，评估提前压缩是否省下足够的排序工作，抵消压缩自身成本。比较优化前后的有效计数、框顺序与分数，重点覆盖相同分数、IoU 恰在阈值附近、没有保留框的输入。

**REPOSITORY EVIDENCE**　DeepSpark 的 transformer_asr/ixrt/faster_layer_norm/transformer_helper.cuh 中，WelfordWarpReduce 每轮 shuffle 对方的均值、平方偏差和、计数，再用 WelfordCombine 合并两组统计量，用于归一化。这是跨 lane 协作的直接源码例子。历史 IXRT 的 common_def.cuh 在 __ILUVATAR__ 分支定义 kWarpSize=64，在另一分支为 32；不要从该辅助函数的全掩码字面值推断实习设备宽度。[Welford 实现](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/audio/speech_recognition/transformer_asr/ixrt/faster_layer_norm/transformer_helper.cuh#L55)

**REPOSITORY EVIDENCE**　另一个层次的融合在 tools/optimizer/passes/fusion_yolov5_decoder.py，匹配包含 Concat、Slice、Sigmoid 等的父节点路径，全部匹配后建立 YoloV5Decoder 节点、移除旧节点。图重写能改变运行时调用的算子；实际发射几个 kernel 要继续看后端。此 pass 针对 YOLOv5。[图重写](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/tools/optimizer/passes/fusion_yolov5_decoder.py#L60)

## B. DeepSparkInference｜跟踪一次 ResNet50 FP16 测试

以下文件均为 **REPOSITORY EVIDENCE**，代表公开评测流程。

1. tests/README.md 指向 CI 用途。tests/run_ixrt.py 从 --model 或 TEST_CASE 取名字，以 model_name 与 framework=ixrt 查 tests/model_info.json，按 category 分派。ResNet50 条目包含模型目录、权重 URL、fp16/int8；tests/utils.py 只用 IS_DEBUG 控制调试。分类 runner 运行 prepare、accuracy、performance，正则解析 FPS/Acc@1/Acc@5 并记录日志；匹配到指定数量指标可设 PASS。复用方法时还应检查进程退出码和阈值。[分类 runner](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/tests/run_ixrt.py#L165)
2. resnet50/ixrt/ci/prepare.sh 调用 ../../ixrt_common/export.py。模型加载 state_dict、eval，以 [1,3,224,224] 输入导出 opset 13 ONNX，动态轴为 batch。performance 脚本默认 B=32、预热 3 次、计时 20 次，可传 --bs；先简化模型，再改 batch，按模型/精度/batch 命名并缓存 engine。这个路径展示按 batch 重建；不能据此声称一次构建覆盖所有动态空间尺寸。[导出](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/export.py#L65) · [脚本](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/resnet50/ixrt/scripts/infer_resnet50_fp16_performance.sh)
3. ixrt_common/build_engine.py 解析 ONNX，设 builder flag，build_serialized_network 写入 engine。此版 precision 分支对非 int8 选择 FP16，做 FP32 对照需要核实实际 flag。inference.py 用 engine/context 和预分配的 bindings 调 execute_v2。另有 ONNX Runtime 后端可运行同一输入。FPS 路径预热后同步、计时循环、再同步，分子是 min(50000,loops×B)。默认 640 个样本；循环内没有逐批加载图片、H2D 或 D2H。这里只产生聚合 FPS，无法从这一个数恢复 P95。[构建](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/build_engine.py#L23) · [循环与同步](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/inference.py)
4. ACC 分支将数据转 binding dtype 并连续化，加载、执行、取回结果，累计与标签比较的 top-1/top-5，按 acc_target 判定。模型标签正确仍可能有局部张量差异。IXRT 自身 compare_result/compare.py 提供 IXRT/ORT 对齐后的最大绝对差、相对差均值、绝对差和、余弦等指标；相对差分母用 max(|res|,|ref|)+0.001。实习简历提及的 PyTorch reference 是另一条证据。[张量比较](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/ixrt/cli/compare_result/compare.py#L135)
5. toolbox/ByteMLPerf 的 ILUVATAR runtime_backend_iluvatar.py 用指定 batch/shape 的测试数据，预分配，30 次预热，逐次记录 wall time，排序计算 AVG、P99 和 QPS。不同模型走 predict_timing 或 predict，计时边界各异。借鉴“保存单次观测再求分位数”时，需统一同步和传输范围。[工具箱 L452–511](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/toolbox/ByteMLPerf/byte_infer_perf/general_perf/backends/ILUVATAR/runtime_backend_iluvatar.py#L452)

**REPOSITORY EVIDENCE**　检测模型也展示了计时边界的实际差别。YOLOX 的 inference.py 在 perf_only 路径预热后用主机时钟包住多次 execute_v2，按命令行 batch 计算平均 FPS。准确率路径额外做数据加载、末批补齐、H2D、D2H、裁回原 batch 并调用 COCO evaluator。FP16 performance shell 产生 yolox_decoder.onnx，但交给 build_engine.py 的参数实际是 yolox.onnx，构建器解析的是 config.model。复现时应保存实际构建输入及绑定的形状，单看 engine 文件名无法判断 decoder 已进入计时范围。[推理代码](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/yolox/ixrt/python/inference.py#L183) · [构建调用](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/yolox/ixrt/scripts/infer_yolox_fp16_performance.sh) · [解析器](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/yolox/ixrt/python/build_engine.py)

## C. CUTLASS｜从四个文件理解分块与尾处理

- **REPOSITORY EVIDENCE**　00_basic_gemm 设置矩阵类型和布局，构造 device::Gemm 的参数并调用 gemm_operator(args)。GEMM 的数学式是 D=αAB+βC。[调用示例](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/examples/00_basic_gemm/basic_gemm.cu#L97)
- **REPOSITORY EVIDENCE**　mma_pipelined.h 的迭代器载入 A/B 分块、写 shared memory、做块同步，warp 再加载片段，通过 warp_mma 更新累加片段。主循环交替使用片段缓冲。旁边的 pitch_linear_thread_map.h 用 initial_offset(thread_id) 和 kElementsPerAccess 决定每线程向量的连续坐标，布局与对齐决定具体事务。[流水化主循环](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/include/cutlass/gemm/threadblock/mma_pipelined.h#L202) · [线程映射](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/include/cutlass/transform/pitch_linear_thread_map.h#L532)
- **REPOSITORY EVIDENCE**　LinearCombinationRelu 在尾处理（epilogue）里缩放累加结果、按模式合并源矩阵并执行阈值激活，然后转换输出类型。[尾处理函数](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/include/cutlass/epilogue/thread/linear_combination_relu.h#L160)
- **TECHNICAL INFERENCE**　一个 M×N 输出块沿 K 归约，每加载 M×K 与 K×N 元素能做约 2MNK 次浮点操作；复用使运算量相对访存量增长。中间累加通常保存在寄存器，分块变大也会消耗更多寄存器和共享内存。尾处理直接写激活后的值可省掉完整矩阵的一写一读。这个机制帮助解释融合，不能据此认定实习插件是 GEMM 或使用了 Tensor Core。
