# Iluvatar CoreX · IXRT 推理、算子实现与性能验证技术报告

**证据边界**　【简历 / RESUME CLAIM】是已提交的个人陈述。【源码 / REPOSITORY EVIDENCE】是固定版本可核实的公共实现。【实测 / LOCAL EXPERIMENT】仅指记录在本机的执行结果。【推导 / TECHNICAL INFERENCE】包括手算、设计理由、验证方案与改进选择。【待确认 / REQUIRES CONFIRMATION】记录真实实习经历中还缺的事实。代码块中标为“原文”的行可在相邻链接复核，伪代码和手算用来解释契约。

## 1. 工作范围与版本

| 已提交的个人经历 | 技术对象 | 证据尚缺的部分 |
|---|---|---|
| 2025 年 6–8 月在上海 Iluvatar CoreX 实现并优化一个 IXRT C++/CUDA operator plugin，通过 fusion、coalescing、warp-level parallelism 使算子延迟降低 38%，保持数值正确 | 单个算子的计算、访存和线程组织 | 算子名、原实现、两次延迟、统计量、精度、设备、三种优化各自贡献 |
| 移植并验证 10+ 个分类、检测和分割模型，处理 unsupported op、动态形状、FP16/FP32 差异，使用 PyTorch reference | 导出图、运行时、模型级质量 | 具体模型清单、哪一个问题出在哪个模型、个人修复 diff |
| C++ 基准和 GPU profiling harness 覆盖 45+ 配置，量 P50/P95、吞吐、传输开销和 GPU kernel utilization | 模型×batch×精度×shape 中实际选取的配置 | 完整矩阵、计时 API、指标定义及 38% 的汇总方式 |
| 新增 25+ CI 测试，涉及正确性、精度、动态形状、序列化、性能，防范 runtime/firmware/driver 更新导致回归 | 功能契约与跨版本稳定性 | 每一测试名称、门槛、运行频率与捕获过的实际回归 |

【源码】本地按截止 2025-09-01 UTC 的 master 历史选取 IXRT **a18bb5ea918c33c15648e958702a2ac4caa6b4b2**（08-30，ixrt/version.py 为 1.0.0）及 DeepSparkInference **7ece218cb47668aa43da07d0f8987892fe762560**（08-28，git describe 为 25.06-91-g7ece218c）。本机较新的 HEAD 分别为 f9044cbb6273f605a3f3d92c46cfedc834455be3、9bef830c464c945dee8b2490fd6286c1d449f515。CUTLASS 采用此前按 SHA 核阅的 Iluvatar-CoreX/cutlass **d97214987a8b774fba0fb4e72d4951853a300d1e**（2021-04-02），未把新一代 GPU 功能倒推到实习。git blame 将 YOLOX 的余数表达式追到 2024-09-09 的初始快照 b77f50a；分类构建脚本的文件历史有 2025-04-30 的 3a84da1d。同步或导入提交只能界定公开版本，不能据此重建公司内部开发者和提交时间。[简历](/Users/yangruimeng/Downloads/Ruimeng_Yang_NVIDIA_DL_Kernel_Libraries.pdf) · [IXRT 快照](https://github.com/Deep-Spark/iluvatar-corex-ixrt/tree/a18bb5ea918c33c15648e958702a2ac4caa6b4b2) · [DeepSpark 快照](https://github.com/Deep-Spark/DeepSparkInference/tree/7ece218cb47668aa43da07d0f8987892fe762560) · [CUTLASS 快照](https://github.com/Iluvatar-CoreX/cutlass/tree/d97214987a8b774fba0fb4e72d4951853a300d1e)

## 2. 从模型到结果，逐层理解执行边界

```text
训练完成的 PyTorch module + state_dict + eval() + 输入预处理
          │ export(opset, 名称, 动态轴)      ┌─ 同输入 PyTorch reference
          ▼                                │
ONNX 图：node/domain/op/attribute、edge、shape、initializer
          ├─ ORT CPU 执行导出图 ─────────────┤── 对齐公共输出，定位第一处分歧
          ▼                                │
可选子图改写 → 注册 plugin creator → parser → network + builder config/profile
          ▼
serialized plan → runtime.deserialize… → engine → execution context
          ▼
设置运行 shape → 分配 host/device bindings → H2D → enqueue(stream)
          ▼
插件读取描述符 → 分派 dtype → kernel(s) / workspace → D2H
          ▼
按模型后处理 → top-k / bbox AP / mask AP → 功能与性能 CI
```

【源码】YoloXOnnxTRTAPIExec 示例要求命令行传入插件共享库，main 中 dlopen(..., RTLD_LAZY)。builder 创建 explicit-batch network 和 IBuilderConfig，Q/DQ 模式设 kINT8，另一条路径设 kFP16；parser->parseFromFile 后检查输入和输出；buildSerializedNetwork 得到 IHostMemory。程序可把 plan 写入磁盘，再用 runtime->deserializeCudaEngine 和 execution context 执行。样例使用 UPtr/ObjectDeleter 管理对象生命周期。samples/plugins/CMakeLists.txt 将 .cc/.cu 构建为 oss_ixrt_plugin，链接 ixrt、cudart、cublasLt；链接依赖并不证明某个 kernel 执行过 GEMM。[主机调用](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleYoloX/sampleYoloX.cc#L72) · [共享库构建](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/CMakeLists.txt)

【源码】DeepSpark 的 classification/ixrt_common/export.py 在 eval() 后以 [1,3,224,224] 的随机输入导出 opset 13，将输入输出第 0 维标为动态；高宽仍是静态。DenseNet 的部分旧 state_dict 名字在加载前用正则改键。modify_batchsize.py 修改每个图输入的第 0 维，CLI 的 --batch_size 是整数；strict_mode 清空旧 value_info 和输出 shape，infer_shapes 再 checker.check_model。多输入网络有时也含标量、shape tensor 或非 batch 首维，不能机械套用此规则。[导出器](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/export.py#L51) · [形状改写](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/modify_batchsize.py)

【源码】common.py 的 get_io_bindings 路径按 binding index 保存 name、dtype、shape、allocation、nbytes，并按索引顺序构造 allocations。线性致密张量需 prod(shape)×itemsize 字节。例：[32,3,224,224] FP16 为 9,633,792 B；如果实际 binding 为 FP32，则翻倍。输入需按 binding dtype 连续化，输出也须按真实 dtype 解释。engine 里仍有 −1 时，构建期形状不足以分配内存。IXRT 的 C++ 动态 ResNet 样例展示 profile 的 MIN/OPT/MAX 分别 [1,3,112,112]、[1,3,224,224]、[1,3,448,448]，随后选择 profile、setInputShape、从 context 查询输出实际维度，再分配。旧 binding API 的样例用 profile_index×num_io_tensor 得到 binding cell offset；这是该接口的约定。[分配与加载](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/common.py#L22) · [动态 profile 与 context](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleResNet/classification.cc#L1315)

【推导】图是一份数学与类型契约，engine 是特定构建条件下的执行产物，context 则保存一次执行所需状态。模型能导出、ONNX checker 通过、parser 接受、engine 构建成功、产生正确数值是五个不同的检查点。缓存引擎时应能追溯原 ONNX、权重、插件库及 ABI、精度 flag、profile 与运行时版本。只按文件名复用 engine 可能把上一次构建的行为误认作新改动。

## 3. 检测图中的完整数据流

【源码】IXRT 自己的 samples/sampleYoloX/create_onnx.py 用 GraphTransform.make_operator 插入三个 YoloxDecoder_IXRT，然后插两个 Concat 和 NMS_IXRT。以 add_yolox_postprocess_nodes 为例：decoder_6400、decoder_1600、decoder_400 的 stride 分别为 8、16、32，num_class=80。框沿 axis=3 拼，分数沿 axis=2 拼。NMS 设 share_location=1、iou_threshold=0.45、score_threshold=0.7、max_output_boxes=1000、background_class=-1，最后删除旧 output 并 cleanup。[图构建原文](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleYoloX/create_onnx.py#L71)

【推导】在对应的 640×640 输入示例下，三层产生 80²+40²+20²=8400 个候选位置。拼接后 boxes 是 [B,4,1,8400]，scores 是 [B,80,8400]。B=1 时仅 scores 就有 672,000 个数，FP32 占 2,688,000 B，FP16 占 1,344,000 B。同一个位置的框坐标跨类别共享，所以四坐标只存一次。把坐标和类别都放在“最后一维”的直觉会在这个布局上读错数据。

【源码】DeepSpark 的另一个 YOLOX deploy.py 插入的名称为 YoloXDecoder，输入顺序是 reg、obj、cls。它与 IXRT 上面这组 YoloxDecoder_IXRT 的名字和代码接口不同。DeepSpark 的 performance shell 生成 yolox_decoder.onnx，但给 build_engine.py 的 --model 是 yolox.onnx，engine 文件名带 decoder。要证明某插件在被测路径上，须追真实 parser 输入、图节点和执行 trace。[部署脚本](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/yolox/ixrt/python/deploy.py#L24) · [性能入口](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/yolox/ixrt/scripts/infer_yolox_fp16_performance.sh)

### 3.1 插件生命周期与算子契约

【源码】REGISTER_TENSORRT_PLUGIN(YoloxDecoderPluginCreator) 注册 creator；名字 YoloxDecoder_IXRT、版本 "1"。createPlugin 从 PluginFieldCollection 解析 num_class、stride；默认 80、32。configurePlugin 接受三个四维输入，保存 mHeight/mWidth。supportsFormatCombination 要求线性格式以及匹配的半/单精度。initialize 读取设备属性，实际使用平台常量设置 block 大小，Iluvatar 分支 1024，另一分支 256。getWorkspaceSize 为 0。enqueue 从当前 inputDesc[0] 读取 batch，按 type 调 YoloxDecoderImpl<float> 或 YoloxDecoderImpl<__half>，传入缓存的空间大小和调用者 stream。启动后 cudaGetLastError() 检查 launch 错误；完成时刻需另测。序列化依次写 mNumClass、mStride、mHeight、mWidth，四个 int32_t 共 16 B；反序列化检查长度并同序读取。[插件](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodePlugin.cc) · [平台常量](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/common/common_def.cuh)

【推导】零 workspace 仅描述插件临时空间；输入输出仍由 runtime 分配。序列化应保存可恢复的逻辑状态，设备指针及 stream 具有进程/设备上下文生命周期。若插件字段布局变化又沿用旧版本号，字节数相同也可能解释错。一次往返测试应比较构建后/context 重建后/新进程重新注册库后同输入的输出。空间维来自配置、batch 来自调用的组合尤需验证；profile 变化后 shape inference 的表达式与 enqueue 的缓存可能处于不同生命周期。快照本身无法给出每种 profile 的实测结果。

### 3.2 逐线程推导与水平偏移

【源码】令 P=HW。输入顺序为 cls_prob[B,C,H,W]、bbox[B,4,H,W]、box_prob[B,1,H,W]。线程处理一个 (b,pos)，四个坐标平面步长 P，类别分数平面步长也为 P。下面为 kernel 中的原文片段。[yoloxDecodeKernel.cu](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L33)

```cpp
const int32_t hw = height * width;
const int32_t batchIdx = tid / hw;
const int32_t pos = tid % hw;
const int32_t h_idx = pos / width;
const int32_t w_idx = pos % height;
```

逻辑目标是 cx=(dx+col)s、cy=(dy+row)s、w=exp(dw)s、h=exp(dh)s；left=cx−w/2，top=cy−h/2，right=left+w，bottom=top+h；score[c]=objectness×class_probability[c]。kernel 内未调用文件中定义的 sigmoid。若上游送的是 logits，需查图中概率转换发生在哪里。输出框 [B,4,1,P]，输出分数 [B,C,P]。block 数为 ceil(BP/blockSize)，越界 tid 直接返回。

【推导】H=W=3、row=1、col=2、dx=.25、dy=.5、dw=dh=0、s=8 时，中心 (18,12)，宽高 (8,8)，角点 (14,8,22,16)。若 objectness=.8、某类概率=.5，分数=.4，会低于这个样例的 .7 阈值。H=2,W=3 时 pos=2 在第 0 行第 2 列，源码取 2%2=0，水平中心偏 −16 像素；左右角同时移动，宽、高、类别分数仍可正确。内存 load 用 pos，故坐标错位可与合法地址并存。连续 NCHW 的元素 strides 为 (CHW,HW,W,1)，此处的检测 stride=8 是像素比例，两者单位不同。

【实测】CPU 独立按 b,r,c 三重循环枚举，与模拟线性线程号逐一比较。B,H,W=(1,1,1)、(1,4,4)、(2,5,5) 全对；(1,2,3) 与 (1,3,2) 都错 4/6；(3,3,5) 错 36/45；(2,7,6) 错 72/84；(2,1,7) 错 12/14；(3,7,1) 错 18/21。采用 pos%width 后九组全对。未运行完整 IXRT 检测器。正方形验证集上的同类输入再多，也无法分辨这两个表达式。[网格实测](q4_debugging/experiments/grid.csv)

## 4. NMS 的时间、空间、精度与坐标契约

【源码】NMS::enqueue → NMSImpl<T> → sortScoresPerClass → allClassNMS → sortScoresPerImage → gatherNMSOutputs。分数条件为严格大于 confidence_threshold；内部 top_k=2048 和调用者最终保留数量 keep_topk 含义不同。第一轮按 batch 和类别分段排序，传 CUB DeviceSegmentedRadixSort::SortPairsDescending；排序 key 为 score、value 为候选索引。后续以排序顺序选择参考框，与候选算 Jaccard overlap，大于阈值才抑制。共享 kept_bboxinfo_flag 协调块内选择，更新之间有 __syncthreads()。最后按图再排序，gather 将四个坐标从分平面布局写成 [B,K,4]，并产生 [B,1] 数量和 [B,K] 分数/类别。原实现 NMS::getOutputDataType 返回 inputTypes[0]，gather 按 T_SCORE 清零计数并 atomicAdd；读回时要核 engine 实际 dtype。即使类别和计数在语义上是整数，也不能随意把缓冲区 reinterpret 成 int32。[主流程](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/nmsImpl.cc#L26) · [排序](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/sortScoresPerClass.cu#L131) · [收集](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/gatherNMSOutputs.cu#L125)

【源码与推导】工作区按 256 B 对齐，分配前排序索引、两阶段 scores/indices，以及两种排序临时空间的较大者。B=1,C=80,P=8400 时，仅首批 int32 索引就要 2,688,000 B；FP32 时后四段各约 80×2048×4=655,360 B；合计 5,309,440 B，尚未计 CUB 工作空间及对齐。排序阶段有顺序取索引的机会，随后 gather 按分数顺序读原框，地址可能离散。公开路径通过 const_cast 把 score 缓冲区交给排序并用作输出；若设想在同一输入上连续微基准、或图分叉还有消费者，要验证原始分数是否需保留/恢复。只重用地址而未恢复数据可能改变后续迭代工作量。[workspace](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/nmsHelper.cc#L25)

【新增发现，源码／表达式实测】通常 IoU=交集面积/(面积 A+面积 B−交集面积)。该快照 NMSImpl 传 is_normalized=false、caffe_semantics=false。jaccardOverlap 的交集宽高用 xmax−xmin，而 bboxSize 在 normalized=false 时给单框面积用 (w+1)(h+1)。对两个完全相同、宽高差均为 d 的正方框，该组合给出 d²/[2(d+1)²−d²]。d=2 时为 4/14≈0.285714，小于 .45；d=4 时约 .470588，才超过 .45。两种一致的坐标约定对相同非退化框都应给 1。影响随框尺寸变化，适合用按目标大小分桶的 recall 或重复框测试定位。应先明确连续坐标或 inclusive pixel 约定，再使单框和交集一致。这里验证了表达式；实际特定 engine 调哪个实现、对数据集 AP 的影响仍未知。[面积与交集原文](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/allClassNMS.cu#L99)

## 5. 实例分割提供的第二种算子视角：Mask R-CNN 与 RoIAlign

【源码】DeepSpark 的 build_rcnn_model 读 weight_map，用 network API 构建 ResNet50 backbone、RPN proposals、ROI heads，标记多个输出后序列化。该路径的输入显式为 [1,3,INPUT_H,INPUT_W]、float32；builder 设置 FP16。RoiAlignPlugin::supportsFormatCombination 要求 kFLOAT/kLINEAR，getOutputDataType 返回 kFLOAT。这说明构建器选择混合精度时，一个插件仍可要求 FP32 I/O。是否插入 reformat 或 cast，应看生成的执行计划和张量描述符。[建图](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/instance_segmentation/mask_rcnn/ixrt/python/maskrcnn.py#L97) · [插件接口](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/instance_segmentation/mask_rcnn/ixrt/plugins/plugin_src/RoiAlignPlugin.h#L74)

【源码】输出形状 [B,N,C,R,R]，N 为 proposals 数，R 为 pooler_resolution。roiAlign 启动 nthreads=B×N×C×R² 个逻辑工作项，每 block 至多按样例常量 1024 线程配置。RoIAlignForward 使用 grid-stride loop，将 index 反解为 proposal、channel、pooled row 和 column。框先乘 spatial_scale，再减 0.5；划分为固定网格；sampling_ratio>0 用固定采样数，否则按 ceil(roi_height/pooled_height) 和宽度的对应式自适应。每个 bin 内多点采样，分别双线性插值，再取平均。[CUDA 源码](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/instance_segmentation/mask_rcnn/ixrt/plugins/plugin_src/RoiAlign.cu#L73)

【推导】横向小数 u、纵向小数 v，四邻域权重依次为 (1−v)(1−u)、(1−v)u、v(1−u)、vu。假设邻点为 [[0,10],[20,30]]，x=.25、y=.5，插值得 12.5。把 RoI 坐标先 round 到整数或遗漏 −0.5 会产生系统性几何偏移；把 mask 的微小概率误差转为二值图又可能让边缘跳一像素。GPU 上相邻输出连续写，但输入由框/采样点决定，四邻域存在局部复用而跨框访问可能分散。固定 sampling_ratio 令工作量可控，自适应采样对大小不同的框会产生不同工作量。

【源码与边界】bilinear_interpolate 对 x<−1 或 x>width 等情形返回 0，在边缘夹紧索引。offset_bottom_data 只包含 c×height×width，未从 n 恢复 feature batch offset；当前建图 B=1 与之相容。若扩展 B>1，应让不同图有不同常量特征，验证采样来自正确 batch。自适应采样时若允许零面积 RoI，count 可能为零，应明确上游过滤或定义输出。roiAlign 在指定 stream launch 后调用 cudaDeviceSynchronize() 并 return 0；它引入设备级等待，此返回路径没有把同步错误码传回。若改为异步，应保证消费者遵守 stream 依赖并在适当边界检查异步错误。以上属于代码审阅与变更条件，未在 GPU 验证。

【源码】前处理按比例缩放，空白用 128，分别保留左右上下 pad；减均值 [103.53,116.28,123.675]、按 std 归一化、HWC→CHW。后处理先减 pad、按原图缩放，将局部 mask 转 uint8、resize 到框内大小、阈值 127 二值化，最终按 Fortran 顺序 RLE 编码。runtime 输出 scores/boxes/classes/masks。评估分别调用 COCOeval(...,"bbox") 与 COCOeval(...,"segm")；通过判定取各 stats[1] 即 AP50，分别对目标比较。AP50 与 COCO 汇总的多 IoU 平均 AP 不同。该性能路径单张零输入，5 次预热、20 次 execute_v2，计的是前向时间。真实图片准确率路径覆盖解码、数据传输与后处理，两条路径应各自解读。[前处理](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/instance_segmentation/mask_rcnn/ixrt/python/img_preprocess.py) · [后处理](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/instance_segmentation/mask_rcnn/ixrt/python/img_postprocess.py#L39) · [评估](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/instance_segmentation/mask_rcnn/ixrt/python/maskrcnn.py#L329)

## 6. GPU 实现的成本模型

| 机制 | 从源码能看见什么 | 还需怎样验证 |
|---|---|---|
| Launch | YOLOX 一次启动完成一个尺度的框与分数；图上还有其他尺度、Concat 和 NMS | 记录时间线区分提交、排队、执行；小 shape 可能被固定开销支配 |
| 全局访问 | 一个线程访问不同通道相距 P；固定通道时同组相邻 pos 连续 | 用 requested bytes、事务/sector、DRAM bytes 与延迟并看。对齐、跨 batch、缓存会改变真实事务 |
| 寄存器 | xywh、中心、宽高和临时分数为线程局部值 | 编译报告可证实寄存器数、spill；合并太多阶段可能减少同时驻留的 warp |
| Shared memory | NMS 动态共享 flags，CUTLASS 用共享 tile | 多线程复用可减少冗余加载；bank conflict、屏障和容量可能抵消收益 |
| Warp shuffle | WelfordWarpReduce 从伙伴 lane 读取 mean、m2、count | 掩码和有效源 lane 必须与后端一致；跨 warp 的小计仍需下一层合并 |
| H2D/D2H | double_buffer.cc 建 input/output 缓冲并分 stream 拷贝 | 能否与计算重叠受 pinned host memory、设备引擎、依赖与工作大小影响 |
| 数据类型 | FP16 将每个元素字节数减半 | 可能要转换，计算吞吐取决于指令/硬件；宽累加与最终 cast 是单独选择 |

【推导】YOLOX 每个位置的逻辑读为 4 个框量、1 个目标概率、C 个类别概率；写 4 个角点、C 个分数。因此最少显式张量访问 (9+2C)×sizeof(T) B/位置。C=80 时为 676 B/FP32 位置；8400 个位置共 5,678,400 B，不含 Concat、NMS、缓存事务或 launch。大 C 时可以先查分数读写；小 C 时 exp 和固定启动开销比例可能更高。带宽上界应用同设备、同数据层级的实测可持续带宽。Roofline 近似给出 FLOP/s ≤ min(算力上界, bytes/s×FLOP/byte)。高 occupancy 表示可驻留 warp 多，不能独立证明流量高或延迟低。

【源码／推导】Welford 单样本更新 n+=1，δ=x−μ，μ'=μ+δ/n，M2'=M2+δ(x−μ')。合并 A、B 两组时，δ=μB−μA，n=nA+nB，μ=μA+δ nB/n，M2=M2A+M2B+δ² nA nB/n。总体方差为 M2/n。保存 mean、M2、count 才能合并不同大小的组；简单平均两个均值只在组大小相等时成立。相比 E[x²]−E[x]²，这种计算减轻两个大且接近的量相减的风险。公开 helper 在 warpSize/2、…、1 的不同 offset 上用三次 __shfl_down_sync 取同伴统计量并合并。CUDA 32-lane 的归约示例与 IXRT common_def.cuh 的 __ILUVATAR__ 分支 kWarpSize=64 要分开理解；不能仅凭 0xffffffff 常量断定设备语义。[Welford](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/audio/speech_recognition/transformer_asr/ixrt/faster_layer_norm/transformer_helper.cuh#L43)

【源码／推导】CUTLASS basic_gemm 用 device::Gemm 的 Arguments 传 (M,N,K)、矩阵地址、leading dimension 与 alpha/beta，计算 D=αAB+βC。mma_pipelined.h 分块载入 A/B、写 shared memory、块同步、warp 读片段、warp_mma 更新 accumulator；pitch_linear_thread_map.h 由 thread_id 拆 warp_id/lane_id 得起始坐标。M×N 输出块在一个 K 段可做约 2MNK 次浮点运算，读 (MK+KN) 个输入元素，复用越多，每个输入字节支撑的计算越多。LinearCombinationRelu 在 epilogue 缩放累加量、合并源、激活并转换输出，省去一次独立全矩阵激活的物化机会。tile 增大受寄存器、shared 容量和边缘 tile 利用率约束。Tensor Cores 加速满足条件的矩阵乘加，YOLOX 中的 exp 或 NMS 的间接索引不会因链接矩阵库自动获得这项加速。[GEMM 主循环](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/include/cutlass/gemm/threadblock/mma_pipelined.h#L202) · [epilogue](https://github.com/Iluvatar-CoreX/cutlass/blob/d97214987a8b774fba0fb4e72d4951853a300d1e/include/cutlass/epilogue/thread/linear_combination_relu.h#L160)

### 算子延迟、流水吞吐与 Amdahl

【源码】samples/sampleHideDataTransfer/double_buffer.cc 的 IxRTAPIEnqueueHideDataTransferDoubleBuffer 建 warmup 和双组设备 I/O，用 cudaMallocHost 申请部分 host 缓冲，enqueueV2 计算当前槽，cudaMemcpyAsync 预取下一输入、读回上一输出，在槽复用边界等待。pipeline.cc 创建 input/infer/output 三条 nonblocking stream，event 用 cudaEventDisableTiming 创建，作依赖信号。没有时间戳的依赖 event 与计时 event 用途不同。[双缓冲](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleHideDataTransfer/double_buffer.cc#L223) · [Pipeline](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleHideDataTransfer/pipeline.cc#L29)

【推导】设每批传入 h、计算 k、传出 d，串行服务时间 h+k+d；理想充分重叠时稳态批间隔趋近 max(h,k,d)，首批仍须走完整依赖链。真实重叠可能因 copy engine 竞争或设备同步而变少。enqueue 返回只说明 host 已提交，CPU 计时若没有等完成，可能仅测到提交开销。对单流多 kernel 算子使用同流 start/event、全部工作、stop/event，等 stop 再取 elapsed。多流须把各分支完成依赖汇入 stop。端到端以主机单调时钟从输入就绪量到结果可用。多次迭代只在末尾同步适合稳态吞吐，不能由总时间重建单请求 P95。

【简历／推导】历史 Lnew=0.62Lold，在同工作量下速度比约 1.613。若原算子占串行端到端延迟的 f，其余开销不变，整图降低率是 0.38f。例如 f=0.20 时是 7.6%，这是算例。若有流水化、并行分支或瓶颈迁移，临界路径需重新实测。

## 7. 精度、模型转换与调试方法

【源码】classification/ixrt_common/build_engine.py 对 int8 设置 INT8，对其他命令行值选择 FP16。一个真实的局部精度策略在 Swin V2 分支：模型路径含 swin_v2_s_model_sim 且配置为 float16，打开 PREFER_PRECISION_CONSTRAINTS，遍历 network.num_layers，对列举的 attention Div_4 层设 layer.precision=ixrt.float32。注释指出除法可能超半精度范围。这是对选定层的偏好；实际执行类型和模型改善仍需测量。靠模型/节点名匹配也意味着导出器改名后策略可能不再命中。一个更容易审计的构建报告会输出命中层数和每层实际精度。[构建代码](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/build_engine.py#L23)

【源码／推导】样例 yolox_qdq.py 读取校准图像，调用 static_quantize(..., quant_format="qdq")，保存 ONNX 和量化参数。Q/DQ 表达量化、反量化边界，典型映射为 q=clip(round(x/s)+z)，近似恢复 x'=s(q−z)。固定范围过宽会使小信号分辨率不够，过窄会饱和大值；校准集分布与部署输入相关。FP16 是浮点表示，INT8 affine quantization 有 scale、zero point 与截断。简历未声称本人负责 INT8 校准或实现量化器。[Q/DQ 示例](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleYoloX/yolox_qdq.py#L56)

【源码】DETR 的 export_model.py 取 PyTorch model(input)["pred_logits"] 与 ORT CPU 的第一个输出，打印最大绝对差；代码没有用该值自动判 pass。IXRT 的 ort_layer_saver.py 将节点输出增列为 graph outputs，运行 ORT 后按边保存数组。ixrt_layer_saver.py 在运行 hook 将张量复制为 NumPy；compare.py 寻找公共边并处理部分 reformat，比较最大绝对差、绝对差和、平均相对差、cosine。相对差分母为 max(|res|,|ref|)+0.001；实际判定含配置化指标。两个图融合边界不同，应该先固定语义一致的输入输出再缩小子图。保存张量会改变时序，因此诊断运行与性能运行分开。[DETR 验证](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/detr/ixrt/export_model.py#L82) · [IXRT 对照](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/ixrt/cli/compare_result/compare.py#L206)

**新增发现：比较器本身也要有 oracle。** 历史 compare.py 对相同 rank 而 shape 不同的张量，按逐维最小值切片再比较；rank 不同可打印并继续。对有序 dtype 对 [ixrt float32, ort float16] 的一个分支，两边都 astype(np.int64)。小数截断可能使错误输出变得相同，反向 dtype 顺序也不在同一列表里。隔离相应表达式实测：[0.125,1.25] 对 [0.875,1.75] 的浮点最大误差为 0.75，转整数后为 0；[[1,2,99]] 与 [[1,2]] 的重叠区误差为 0，原形状不同。应独立把 shape 作为硬条件，兼容浮点用共同浮点类型比较，并单测调换方向、NaN/Inf、空张量与遗漏边。只比较重叠区可辅助定位，对完整输出合同不能据此放行。这些是表达式复现，未经完整 CLI 运行。[具体条件与强制转换](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/ixrt/cli/compare_result/compare.py#L254)

【推导】有四种常见分叉。① PyTorch 与 ORT 已不同，先查 eval 状态、预处理、权重键、opset 和导出拆分。② 两者一致而 IXRT FP32 异常，查 binding、布局、profile、图改写、插件语义。③ FP32 正常、FP16 异常，拆开输入量化、单次算术、累加和输出 cast，逐个替换精度。④ 张量误差可接受但模型指标变动，查几何映射、阈值、tie-breaking、padding 与统计分母。最有信息量的证据是最后一个正常边、首个异常边、能复现的最小输入，以及只改一个因素后的结果。

## 8. 基准、profiling、CI 与发布判断

【源码】IXRT sampleYoloX.cc 的一次具体时序是：准备输入 → 创建 context → 50 次 executeV2 预热 → stream 0 record(start) → 单次 executeV2 → record(stop) → cudaEventSynchronize(stop) → cudaEventElapsedTime → D2H。单位 ms，范围覆盖被调用的 engine forward，D2H 在外，只产生一次观测。DeepSpark ResNet50 FP16 performance 脚本默认 B=32，预热 3 次、计时 20 次。classification/ixrt_common/inference.py 在循环前后 torch.cuda.synchronize()，FPS=min(50000,loops×B)/elapsed。默认分子 640；若提交量超过 50000，上限会影响分子。FPS 路径预分配 bindings；ACC 路径才按 batch 复制输入、取回输出、计算标签 top-1/top-5。ByteMLPerf 的 ILUVATAR backend 另有 30 次预热、逐轮时间、排序取 P99、QPS，不同模型计时范围有差异。三段代码都不足以确定个人 38% 用的是哪种计时法。[C++ event](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/sampleYoloX/sampleYoloX.cc#L234) · [ResNet 性能入口](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/inference.py#L144) · [ByteMLPerf](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/toolbox/ByteMLPerf/byte_infer_perf/general_perf/backends/ILUVATAR/runtime_backend_iluvatar.py#L452)

【源码】tests/run_ixrt.py 从 tests/model_info.json 查模型、框架、精度和脚本位置；分类分支跑 accuracy 和 performance，正则取 FPS、Acc@1、Acc@5，累计 match_count。普通路径的设置 PASS 条件是 match_count==len(patterns)，并未在这一步检查三个不同键的集合或 r.returncode。run_script 本身能拿到返回码。只打印三条匹配行不能证明所有阶段及门槛通过；重复日志与中间进程失败都是值得覆盖的测试情形。对模型级 CI，应保留原始退出状态、数值、单位、分母、运行条件，分别检查必要键、阈值和非有限值，必要时为构建、执行、评估分别记录结果。[分类 CI 分支](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/tests/run_ixrt.py#L165)

| 性能假设（推导） | 观察证据 | 最小对照 |
|---|---|---|
| 算力受限 | 算术流水线繁忙、指令类型相关吞吐接近可持续上界 | 保持输入字节相近，减少昂贵算术，检查时间与误差 |
| 带宽或访问延迟受限 | 低 arithmetic intensity，测得字节及时间；访问离散也可能带宽低 | 用相同布局和同机流式基准校准，减少中间访问或仅改变 lane 映射 |
| Launch/host 受限 | 许多短 kernel、CPU 提交空档，小输入时固定成本占比高 | 比较 device 段与同步的 host 完整调用，检查排队和依赖 |
| 同步/流水受限 | barrier stalls、跨 stream 等待、周期性 GPU 空闲 | 检查生产消费边界和 buffer 生命周期，再改变同步粒度 |
| Cache 或 allocator 影响 | 首轮、变 shape、重建 engine 或内存申请特别慢 | 分拆冷启动/稳态，预分配，测一次切形状再测稳定 shape |
| 改善在成本边界外消失 | kernel 变快却增加 layout 转换、H2D、workspace 或另一消费者重算 | 以所有受影响的调用者和完整请求为测量边界 |

【推导】一次可靠比较要固定输入内容、dtype、layout、形状、baseline commit、编译选项（含 fast math/FMA）、硬件软件版本及并发。耗时分布存原始样本；同输入交替 A/B，报告 P50、P95 与吞吐。吞吐为完成样本数/总秒数；并发或批处理下不能简单取单请求 P50 的倒数。先问“utilization”究竟是设备忙时占比、活跃 warp、指令流水利用还是显存带宽；不同利用率可能给出相反的瓶颈结论。没有 counters 时，可以报告假设与受控对照，不把它升级为已观测硬件原因。

### 回归维度与最小见证

| 契约 | 最低成本、最高区分力的输入或对照 | 通过条件 |
|---|---|---|
| 地址与形状 | 2×3、3×2、1×W、H×1、B=2 且 batch 内容不同 | 所有空间索引、batch、输出 shape 精确匹配；整除尾部无遗漏 |
| 动态上下文 | 同一 context 按 small→large→small 输入；重开 context、切 profile | 每次输出同对应独立参考一致；缓存状态、容量与真实描述符匹配 |
| 插件参数 | round-trip serialize/deserialize，检查字段顺序、长度与名称版本 | 同参数同输入等价；损坏/不支持组合有明确失败路径 |
| 精度 | 长归约、近零、大小数相消、临界 decision、half 最大值 | 先查 finite；逐元素容差、离散决策和模型指标均满足各自合同 |
| 检测 | 空保留集、同类重叠框、不同类重叠、相同分数、IoU/score 阈值等值 | 类别抑制、计数、最多 K 及 tie 语义符合定义 |
| 实例分割 | 已知像素斜坡、边界框、奇数 padding、同尺寸不同 batch 编码 | 插值与逆变换正确；分别验证 bbox 和 mask 质量 |
| 性能 | 常用和边缘 shape、独立进程复测、P95 对照 | 输出合法，收益超过噪声，尾延迟、workspace 和维护成本满足预算 |
| 升级定位 | 固定输入与模型，保存 last-known-good 的 engine 构建信息、运行时、驱动与固件组合 | 在受支持版本组合间对照；避免把非兼容 plan 的加载错误当成 kernel 数值回归 |

### 三种实际优化对应的替代方案

**融合。** 一写一读的 N 个 FP32 临时量提供约 8N B 逻辑流量的节省机会。单消费者的逐元素链最易融合。多消费者可能需要保留中间张量；需要全 grid 完成的阶段不能只靠 __syncthreads() 衔接。可选图重写自定义节点、手写单 kernel、库 epilogue，或保留分离算子以复用已优化实现。图节点减少只是图证据，kernel 数量要看后端。

**改变线程映射。** 对行主序 M×N，线性线程 i 若访问 (i%M)N+i/M，相邻 lane 多半隔 N 个元素；映射到地址 i 则连续。在两种版本中保留 out[addr]=f(in[addr]) 才能同义比较。必须同时核对读和写两端、非方形与尾部。若要先转置整张量，只有连同转换计时才知道总收益。

**组内协作。** 以一 warp 的 32 个部分和为例，shuffle_down 在 offset 16、8、4、2、1 交换寄存器值；直接共享数组的朴素实现需要写入、读伙伴并进行多轮同步。warp 指令有参与掩码和依赖延迟；尾 warp 可让全组执行，无效项填归约单位元，或明确有效源。不同 reduction tree 会改变浮点结果；独立逐元素任务加 shuffle 可能徒增工作。跨 warp 汇总还需共享内存或另一阶段。

## 9. 新增 CPU 见证的复现命令与原始读数

在工作区根目录，macOS 15.6.1 arm64、Apple M1、Python 3.11.5、NumPy 2.3.3，退出 0。只隔离源代码的面积与数组转换表达式；没有编译模型或调用 CUDA。相同框在连续坐标约定下的 IoU 参考为 1。

```sh
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 - <<'PY'
import numpy as np
for d in (1,2,3,4,8,32):
    score=d*d/(2*(d+1)**2-d*d)
    print(f'd={d:2d} helper_IoU={score:.6f} suppress={score>0.45}')
x=np.array([0.125,1.25],np.float32)
y=np.array([0.875,1.75],np.float16)
print('float max_abs',np.max(np.abs(x-y.astype(np.float32))),'integer max_abs',np.max(np.abs(x.astype(np.int64)-y.astype(np.int64))))
a=np.array([[1.,2.,99.]])
b=np.array([[1.,2.]])
print('shapes',a.shape,b.shape,'overlap_max_abs',np.max(abs(a[:,:2]-b)))
PY
```

```text
d= 1 helper_IoU=0.142857 suppress=False
d= 2 helper_IoU=0.285714 suppress=False
d= 3 helper_IoU=0.391304 suppress=False
d= 4 helper_IoU=0.470588 suppress=True
d= 8 helper_IoU=0.653061 suppress=True
d=32 helper_IoU=0.887348 suppress=True
float max_abs 0.75 integer max_abs 0
shapes (1, 3) (1, 2) overlap_max_abs 0.0
```

## 10. 哪些历史细节最能提高可信度

【待确认】首要是个人算子的数学合同、原始实现和配对计时；其次是一次真实移植事故的模型、最小输入、首个分歧、你做的修改及改后证据；再次是当时采用的 reference、误差门槛、CI 触发与失败工件。若有权限保留记录，可按一行一配置整理：模型与算子、输入哈希、shape/dtype/layout、baseline/optimized 构建标识、硬件软件版本、计时边界、统计量、输出差、模型指标。没有消融数据时只能解释三种技术各自可能省什么，无法给出它们对 38% 的单独贡献。多人协作、优先级选择、交付时间、线上影响、客户反馈等需要本人记忆或记录；公共仓库与 CPU 实验无法提供这些事实。

【技术联系】对于 DL kernel library，kernel author 关心线程怎样重用数据，runtime author 关心 shape/precision/workspace/stream 合同，模型调用者关心同一计算在其输入上是否仍正确。CUDA 提供编程和执行模型，cuBLAS/cuBLASLt 提供稠密线性代数与可配置 matmul，cuDNN 提供神经网络运算与计划，CUTLASS 可用于构造和学习 tiled kernel，FlashInfer 面向推理工作负载。这说明实习技能可以怎样迁移；个人对这些库的生产使用经验仍以实际履历为准。

## 附录 A · 融合、访存、warp 与解码精度原始实验

**LOCAL EXPERIMENT**　macOS 15.6.1 (24G90)，arm64，Apple M1 CPU，集成 7 核 Apple GPU、支持 Metal。Apple clang++ 17.0.0。默认 /opt/homebrew/bin/python3 为 3.14.3，没有 torch、numpy、ixrt。另一个 Python 3.11.5 环境有 PyTorch 2.9.1 和 NumPy 2.3.3，torch.cuda.is_available() 为 False，本次进程 torch.backends.mps.is_built() 为 True、is_available() 为 False，ixrt 未安装。系统 Python 3.9.6 也无上述三包。PATH 未找到 nvcc、nvidia-smi 或 ixsmi；检测时数据卷可用 3.7 GiB。MPS 使用 Metal，无法执行这里的 CUDA 源码。

### 复现与执行记录

从工作区根目录进入 interview_prep/q1_performance/experiments，下列命令均在该目录执行。无需依赖安装。重跑会刷新同名 CSV，系统负载会影响结果。

```sh
cd interview_prep/q1_performance/experiments
clang++ -std=c++17 -O3 -ffp-contract=off bench.cpp -o /tmp/q1_iluvatar_bench
/tmp/q1_iluvatar_bench > summary.csv
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 validate.py > accuracy.csv
python3 shape_check.py > shape_check.txt
```

| 项目 | 源码 | 实际执行和退出状态 | 完整实际输出 |
|---|---|---|---|
| 1 融合、2 CPU 访存、5 计时 harness | [bench.cpp](q1_performance/experiments/bench.cpp) | 同一 C++ 可执行文件顺序覆盖三项，编译 0，运行 0 | [stdout](q1_performance/experiments/summary.csv) · [732 次单独计时](q1_performance/experiments/timings.csv) |
| 4 数值正确性 | [validate.py](q1_performance/experiments/validate.py) · [shape_check.py](q1_performance/experiments/shape_check.py) | 上述 Python 命令各退出 0 | [16 行精度结果](q1_performance/experiments/accuracy.csv) · [矩形索引输出](q1_performance/experiments/shape_check.txt) |
| 2 CUDA 访存、3 两种归约 | [gpu_examples.cu](q1_performance/experiments/gpu_examples.cu) | **NOT EXECUTED**，无 CUDA 设备或 nvcc；编译与运行退出码均不适用，无输出 | 在 NVIDIA CUDA 主机上的复现命令为 `nvcc -O3 gpu_examples.cu -o /tmp/q1_gpu && /tmp/q1_gpu`。variant 0/1 是列优先/行优先，2/3 是 shared/shuffle。 |

### 1、2、5｜同一计时框架下的 CPU 结果

**LOCAL EXPERIMENT**　每次只处理一张 side×side 的 FP32 矩阵。初始化、内存申请、校验和文件写入均在计时区外；同一输入和输出缓冲区、同一编译单元与优化选项、单个 CPU 线程、确定性输入。用 steady_clock，先校验两种结果与逐元素期望值，再对每种实现预热 8 次、测量 61 次；每轮对调两种实现的先后顺序，编译器屏障防止死代码消除。P50/P95 为排序后的第 31/58 项。吞吐为总元素数除以所有计时之和，单位百万元素/秒；延迟单位 µs，降低率按两者 P50 计算。

| 工作负载 | 边长 | 基线 P50 / P95 | 优化 P50 / P95 | 基线 → 优化吞吐 | P50 降低 |
|---|---:|---:|---:|---:|---:|
| 分段 → 融合 | 64 | 1.458 / 1.542 | 0.875 / 0.958 | 2814 → 4722 | 39.99% |
| 分段 → 融合 | 256 | 54.792 / 55.583 | 33.625 / 34.125 | 1198 → 1946 | 38.63% |
| 分段 → 融合 | 1024 | 390.833 / 496.167 | 232.291 / 282.75 | 2509 → 4398 | 40.57% |
| 跨行 → 连续 | 64 | 3.625 / 3.708 | 0.542 / 0.584 | 1134 → 7312 | 85.05% |
| 跨行 → 连续 | 256 | 323.791 / 359.667 | 7.25 / 16.667 | 221 → 6558 | 97.76% |
| 跨行 → 连续 | 1024 | 8960.92 / 10001.2 | 149.458 / 235.458 | 116 → 6385 | 98.33% |

**1｜融合。** 抽取 YOLOX 的横向中心公式，显式给定 grid 数组。分段版先写 tmp=x+grid，再读 tmp 并乘 8；融合版一次循环完成。同一 FP32 数据和运算顺序，各尺寸输出最大绝对差均为 0。**TECHNICAL INFERENCE**　按源码每元素请求量计，分段为 2 读 1 写再 1 读 1 写，共 20 B；融合为 2 读 1 写，共 12 B。中间流量由 8N B 变为 0，大尺寸省 8 MiB。基线需 1 个中间数组，融合路径需 0 个；harness 启动时统一预分配，计时中两者均无动态申请。这里的字节数是理论值，缓存、写策略和向量化会影响实际流量；没有测 DRAM 计数器。两个 noinline 阶段人为保留物化边界，属于教学基线。

**2｜访存。** 同一个行主序矩阵、同一个 y[i]=8x[i]，两种遍历均完整读写每个元素一次。连续版相邻迭代间隔 4 B，跨行版间隔 4×side B。CPU 自动搬入整条 cache line；先用相邻元素可在该行仍驻留时多次命中。跨行访问也会受预取、地址翻译、缓存组冲突、编译器向量化影响，尤其是这里的二次幂边长。算法工作量相同不保证指令数相同。GPU 对应概念是同一访存指令的一组 lane 同时发出的地址能否合并为少量事务，详见 [GPU 基础](q1_performance/06_gpu_fundamentals.md)。CUDA 版两种映射都写回原地址，改变输入输出两端的访问模式。

**5｜读数限制。** 最小尺寸的连续遍历 P50 只有 0.542 µs，计时调用自身的固定成本在这一规模更值得关注。每个尺寸只有一个进程内测量序列，没有锁频、绑核或隔离系统任务。缓存是热复用条件。不同地址步长、工作集和编译器会改变结果。CPU 数据支持“避免物化/改善局部性有机会降低耗时”，没有 GPU launch、真实 GPU 事务或实习插件的测量。这里的比例与简历的 38% 各自独立。

### 3｜32 个值的 warp 归约（解析推导）

**TECHNICAL INFERENCE**　输入 lane 0…31 各持 1…32，目标为 528。令 d 依次为 16、8、4、2、1，低 d 个 lane 各把上轮位置 lane+d 的数加入自身。下面记录每轮对最终结果有贡献的前缀。

| d | 更新后有效 lane 的值 |
|---:|---|
| 16 | 18,20,22,…,48（1+17 到 16+32） |
| 8 | 52,56,60,64,68,72,76,80 |
| 4 | 120,128,136,144 |
| 2 | 256,272 |
| 1 | 528 |

shared_sum 先让 32 个线程把值写入共享数组并执行一次 block barrier，然后 5 轮各有一次 barrier。shuffle_sum 把本线程的部分和保存在寄存器，用 5 次 __shfl_down_sync 按指定掩码交换值；所有 32 个 lane 都参与，只有 lane 0 写结果。两者全局输入输出数量相同；区别在中间通信。示例的 shared 版是朴素对照，末轮屏障可以进一步优化。shuffle 指令仍需指定 lane 会合，并有依赖延迟。跨 warp 的归约还要合并各组部分和。这段推演没有设备耗时。

### 4｜数值验证

**LOCAL EXPERIMENT**　独立标量参考从三维索引取列，以输入 dtype 量化后的相同值在 FP64 计算中心；分段版本用目标 dtype 运算，另一版在 FP64 计算等价式 8x+8col 再舍入回目标 dtype。后者用于隔离舍入行为；实际融合速度来自 C++，没有把 NumPy 表达式作为单个 kernel 计时。覆盖单元素、零、接近抵消、负数、宽高不等、batch=2 与非整 warp 尺寸。对每元素检查 |out−ref| ≤ atol + rtol×|ref|，汇总 max/mean absolute error；诊断相对误差分母 max(|ref|,1e−6)。两种实现、两种精度、四个形状，16 项全部通过。

| 2×13×64，两种实现结果一致 | 最大绝对差 | 最大安全相对差 | 平均绝对差 | atol / rtol |
|---|---:|---:|---:|---:|
| FP16 | 0.25 | 4.8520e−4 | 0.04325 | 1e−5 / 6e−4 |
| FP32 | 3.0518e−5 | 5.9538e−8 | 5.1518e−6 | 1e−7 / 1e−7 |

**TECHNICAL INFERENCE**　乘 8 在本例的正常数范围内只平移二进制指数，等价变形出现相同误差是合理结果。一般情况下加法重新分组、融合乘加一次舍入、FP16 中间量上溢都可能改变输出。该容差按本例精度量级设置，不能直接作为检测模型的验收标准。先核对 shape、有限性，再看错误空间分布；若阈值边缘的框改变保留集合，应复核任务指标。输入量化已在参考前完成，表中不含输入量化本身相对原始数据的误差。

**LOCAL EXPERIMENT**　shape_check.py 独立枚举行列，把源码的 pos % height 与列索引比较：3×3 为 0/9，2×3 和 3×2 均为 4/6，首处均在 pos=2。这是逻辑表达式复现，未执行上游 GPU 插件。

## 附录 B · 坐标、精度链与 ONNX 兼容性原始实验

**LOCAL EXPERIMENT**　Apple M1 CPU，macOS 15.6.1 arm64，Python 3.11.5，NumPy 2.3.3，PyTorch 2.9.1，OpenCV 4.13.0。下列命令从工作区根目录执行。每项退出 0，原始 stdout/stderr 保存在所列文件。CUDA、IXRT、ORT 引擎比对均 **NOT EXECUTED**，无兼容设备/本地运行时，无设备耗时或端到端准确率。

```sh
cd interview_prep/q4_debugging/experiments
p=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3
"$p" decode_grid.py > grid.csv
"$p" trace_precision.py > trace.txt
"$p" compatibility.py > compatibility.txt 2>&1
```

| B,H,W | 原式错误位置 / 总位置 | 用 W 取余后 | 最大水平偏差，s=8 像素 |
|---|---:|---:|---:|
| 1,1,1；1,4,4；2,5,5 | 0/1；0/16；0/50 | 全部 0 | 0 |
| 1,2,3；1,3,2 | 各 4/6 | 全部 0 | 16 |
| 3,3,5 | 36/45 | 0 | 32 |
| 2,7,6 | 72/84 | 0 | 48 |
| 2,1,7；3,7,1 | 12/14；18/21 | 全部 0 | 48 |

**网格。** 独立嵌套循环枚举 batch、行和列作为 oracle；对照路径按模拟线性线程号计算索引并屏蔽尾块。32 线程仅为构造尾块的测试参数。每个 batch 都重复相同空间规律。测的是整数表达式，像素偏差由索引差乘 8 得出。真实插件缓存 H/W、精度、buffer 和下游模型均未执行。[代码](q4_debugging/experiments/decode_grid.py) · [完整输出，含屏蔽线程数](q4_debugging/experiments/grid.csv)

**首个数值偏差。** 对 [2048,1,−2048] 依次记录输入、乘 1、前缀和、是否大于 0.5。前三个输入在 FP16 中都可精确表示；输入与乘法最大差为 0。FP64 前缀是 [2048,2049,1]，FP16 是 [2048,2048,0]，首次差值超过教学阈值 0.25 的边为 prefix_sum，索引 1。最后决策从真变假。仅把累加器改为 FP32 就恢复参考结果。此图刻意选择精确输入，以隔离累加舍入；真实模型也可能在输入转换时首次产生误差。[代码](q4_debugging/experiments/trace_precision.py) · [逐边输出](q4_debugging/experiments/trace.txt) · [更广的误差实验](q6_correctness_performance/02_experiment_results.md)

**不支持算子。** 用本机 PyTorch 的版本相关私有导出接口，在内存生成真正的 opset 13 ONNX 图，输入 FP32 [1,3]。自定义域 demo v1 的 Square 在 OpenCV DNN 导入阶段触发 missing dispatch map / Square 错误。将同一数学操作分解为标准 Mul(x,x)，导入成功，输出 [[4,0,2.25]] 与 torch.square 完全一致。脚本捕获预期的导入异常后继续检查成功路径，整体退出 0。自定义节点只为演示构造，此结果只描述当前 OpenCV 后端。[代码](q4_debugging/experiments/compatibility.py) · [导入器原始诊断](q4_debugging/experiments/compatibility.txt)

## 附录 C · 归约精度、CPU 耗时与自动门槛

**LOCAL EXPERIMENT**　Apple M1 CPU，macOS 15.6.1 arm64，Python 3.11.5，NumPy 2.3.3。以下命令从工作区根目录开始。CUDA/IXRT 混合精度和设备计时 **NOT EXECUTED**，本机无兼容设备、nvcc 或 IXRT。

```sh
cd interview_prep/q6_correctness_performance/experiments
p=/Library/Frameworks/Python.framework/Versions/3.11/bin/python3
"$p" reductions.py > reductions.csv
"$p" gate.py > gate.txt
for case_name in fusion incorrect complex noisy; do "$p" gate.py --check "$case_name"; echo "exit=$?"; done > ci.txt
```

### 归约实验

同一组原始 FP64 输入，对每行用 math.fsum 生成高精度浮点参考；比较 FP64 左到右、FP32 左到右、FP16 左到右、FP16 输入 FP32 累加，以及在 FP16 中先偶数位置再奇数位置。每例 8 行；随机输入 8 行各自不同，构造的边界输入重复 8 行。随机种子 2025。输入量化误差保留在对原始参考的比较中。各方法原生累加类型即结果类型；若 API 承诺 FP16 输出，还须测最后一次转换。每行取最终和，要求有限且绝对误差 ≤ 1e−6+1e−3×|参考|。这里的阈值是教学约定。CSV 包含全部 45 项的最大绝对误差、最大相对误差（分母下限 1e−6）、平均绝对误差、RMSE、结果和 P50。[脚本](q6_correctness_performance/experiments/reductions.py) · [全部原始输出](q6_correctness_performance/experiments/reductions.csv)

| 标准正态输入，8×4097 | 最大绝对差 | 最大安全相对差 | 平均绝对差 | RMSE | 容差 | 本机 P50 µs |
|---|---:|---:|---:|---:|---|---:|
| FP64 | 5.97e−13 | 5.29e−15 | 1.41e−13 | 2.36e−13 | 通过 | 197.917 |
| FP32 | 2.26e−4 | 2.73e−6 | 8.76e−5 | 1.20e−4 | 通过 | 185.500 |
| FP16 | 1.715 | 0.03650 | 0.5180 | 0.7917 | 未通过 | 566.667 |
| FP16 输入、FP32 累加 | 0.02774 | 0.001846 | 0.01492 | 0.01660 | 未通过 | 192.167 |
| FP16 偶/奇重排 | 1.958 | 0.01310 | 0.3964 | 0.7185 | 未通过 | 574.417 |

每个实现预热 4 次、测 21 次，使用单调计时器，输出缓冲区预分配。np.add.accumulate 写下每一步前缀；输入转换与重排在计时外。FP32 混合路径在 ufunc 内将元素提升精度。数值比较针对最后一项；计时适用于这个前缀计算。固定执行顺序、单进程、缓存及调频影响时间。推断纯求和或 GPU 性能需要重新测量。reductions.py 退出 0 表示全部对照执行完成，CSV 中 False 是观察到的容差判定。

| 特制输入 | 窄精度结果 | 改变一个因素后的解释 |
|---|---|---|
| 4097 个 1 | FP16 结果 2048 | 2048+1 舍入回 2048；FP32 累加得到 4097 |
| [2048,1,−2048] | FP16 得 0，参考 1 | 先抵消大数或只改 FP32 累加都得到 1 |
| [65504,65504,−65504] | FP16 中间溢出得 Inf | 最终数学值 65504 可表示；宽累加或本例重排恢复该值 |
| 256 个 1e−8 | FP16 输入全为 0 | 混合路径仍为 0；输入转换已丢失全部 2.56e−6 的和 |
| [1+2^-12,−1] | 窄输入把第一项舍入到 1 | 即使 FP32 累加也丢失真实残差 2^-12 |
| [1024,0.0625,−1024] 重复 31 次 | 顺序半精度误差 1.9375 | 混合累加误差 0；重排半精度仍有 1.875 误差 |

### 自动门槛

gate.py 直接消费 Q1 C++ harness 生成的 correctness summary 和配对原始计时，按相同 iteration 对齐。教学规则要求输出正确、配对降低率中位数的重采样区间下端至少 5%，且候选 P95 至多比基线高 2%。用同一随机种子对 61 对观测有放回抽样 4000 次，取中位数的百分位区间。一次进程内观测可能自相关，区间不能代表跨机器或跨会话置信度。这里的配对中位降低率与 Q1 的“两组 P50 之比”统计量也不同。[门槛代码](q6_correctness_performance/experiments/gate.py) · [判定输出](q6_correctness_performance/experiments/gate.txt) · [逐项 CI 退出状态](q6_correctness_performance/experiments/ci.txt)

| 输入证据 | 正确性 | 性能依据 | 决定 / 单项退出码 |
|---|---|---|---|
| 实测，Q1 CPU 1024² staged/fused | C++ 逐元素检验通过 | 配对降低率区间 39.43%–41.30%；原始 P95 496.167→282.750 µs | ACCEPT / 0 |
| **合成负例**，故意让第二个输出错误，复用上述计时 | 比对失败 | 无需评估性能 | REJECT_WRONG / 1 |
| **合成对照**，假定更复杂路径各次仅快 1% | 预设通过 | 区间 1%–1% | KEEP_BASELINE / 1 |
| **合成噪声**，交替快 15%、慢 6% | 预设通过 | 区间 −6%–15% | INCONCLUSIVE / 1 |

gate.py 默认报告模式退出 0，单项检查只有 ACCEPT 返回 0。生产 CI 还应在稳态机器上跨进程重跑、按支持配置分别判定、明确 P95 预算与统计不确定性。Q1 的原始测量得以复用，没有为此虚构新的 GPU 数据。38% 始终是实习简历数字。

## 附录 D · 可以单独推演的实现片段

**融合前后的真实本地实现。** 以下是 bench.cpp 中三个函数的循环主体，分别来自 add、scale、center。前两者作为独立 noinline 阶段顺序调用；第三者替代这两步。相同的 x 与 grid，乘数 8.0f，预分配输出；没有把 malloc 的时间算成优化收益。[完整代码](q1_performance/experiments/bench.cpp)

```cpp
for (size_t i = 0; i < x.size(); ++i) tmp[i] = x[i] + grid[i];
for (size_t i = 0; i < tmp.size(); ++i) out[i] = tmp[i] * 8.0f;
// center
for (size_t i = 0; i < x.size(); ++i) out[i] = (x[i] + grid[i]) * 8.0f;
```

**CUDA 归约中的通信。** 这是已保存但没有在本机执行的 NVIDIA 完整单 warp 示例的核心。调用方对每个 block 准确启动 32 个线程，输入每组都是 1…32，lane 0 写总和。shared 版用块屏障发布上一轮部分和；在 shuffle 版中，每一参与 lane 都执行指令，最终只需要 lane 0 的值。[源代码](q1_performance/experiments/gpu_examples.cu)

```cpp
values[lane] = x[32 * blockIdx.x + lane];
__syncthreads();
for (int offset = 16; offset; offset /= 2) {
    if (lane < offset) values[lane] += values[lane + offset];
    __syncthreads();
}
// shuffle_sum 中
float sum = x[32 * blockIdx.x + threadIdx.x];
for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
```

**算子注册和内核执行分属不同阶段。** 以下是 YOLOX 插件文件/内核文件中三个实际调用点。creator 可以在加载库时已注册但最终图没有该节点；engine 也可能缓存了与期望不同的图。在同一条执行证据链中分别查节点、creator 和 launch。[插件入口](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodePlugin.cc#L227) · [启动](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L92)

```cpp
REGISTER_TENSORRT_PLUGIN(YoloxDecoderPluginCreator);

// enqueue 的 FP32 分支
return YoloxDecoderImpl<float>(stream, mMaxThreadsPerBlock, inputs[0], inputs[1], inputs[2], outputs[0],
                               outputs[1], mNumClass, mStride, batch, mHeight, mWidth);

// YoloxDecoderImpl
YoloxDecoderForward<T><<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
    outputSize, static_cast<const T*>(cls_prob), static_cast<const T*>(bbox), static_cast<const T*>(box_prob),
    static_cast<T*>(output_bbox), static_cast<T*>(output_score), numClass, stride, height, width);
```

**归一化的白板例子。** 两组值 A=[1,3]、B=[5,7]，nA=nB=2，均值为 2、6，各自 M2=2。合并后均值 4，M2=2+2+(6−2)²×2×2/4=20，总体方差 5。只把两个 M2 相加会漏掉“组均值不同”带来的 16。这解释 Welford helper 为什么既交换均值也交换 M2 和 count；用 shuffle 替代 shared memory 仍须满足这一数学合同。典型 LayerNorm 输出为 γ(x−μ)/sqrt(var+ε)+β；ε 防方差极小时除以零，其具体值、归约轴及尺度参数都属于算子语义。

**输入验证与边界。** YOLOX 的 checkValidInputs 验证三个输入均为四维；validateAttributes 要求 num_class>0 和 stride%2==0。读到此处应检查模型是否另外保证 channel 数、B/H/W 一致及 stride>0。源码的 rank 检查本身不能证明这些条件成立。更有价值的单元用例是合法但不常见的输入，以及不合法配置能否在构建期产生明白的错误。对很大 shape，计算 volume、字节数和 grid 时还应核对乘积类型、合法上限与容量；未在本机据此复现任何设备错误。
