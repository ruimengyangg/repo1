# Q4 · 哪一条边最先算错了？

**RESUME CLAIM**　2025 年 6–8 月在 Iluvatar CoreX 移植和验证了 10+ 个模型，解决过不支持的算子、动态形状和 FP16/FP32 差异，用过 PyTorch 参考输出。以下三条线索能帮助复盘；具体事故归属见[待确认信息](06_missing_historical_details.md)。

### A · 动态形状与检测框坐标

**REPOSITORY EVIDENCE**　IXRT 取 2025-08-30 的 a18bb5ea918c33c15648e958702a2ac4caa6b4b2。YoloxDecoder_IXRT creator 注册后读取类别数与图像步幅 s。configurePlugin 缓存高 H、宽 W；enqueue 从当次描述符读取 B，把三个输入和两个输出、缓存的 H/W、stream 传入对应 FP16/FP32 的 YoloxDecoderImpl。kernel 的每个有效线程处理一个空间位置。动态接口意味着形状有机会在构建/执行阶段变化；该快照中缓存的 H/W 是另一项需要在真实 profile 上验证的假设。[插件配置、执行和序列化](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodePlugin.cc#L227) · [GPU 索引和框公式](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L29)

**TECHNICAL INFERENCE**　行主序把一整行放在下一行前面。对连续 NCHW 张量，四个维度的元素步长分别为 CHW、HW、W、1。比如 H=2,W=3，第 0 行是位置 0、1、2，第 1 行是 3、4、5。先令 tid=blockIdx.x×blockDim.x+threadIdx.x，tid≥BHW 的线程退出。再取 b=tid/(HW)，pos=tid%(HW)。固定 b、通道 k 的地址是 (bC+k)HW+pos。张量步长描述地址，解码步幅 s 描述图像像素距离，两者单位不同。

```cpp
// 正整数维度，整除；相同读写位置，只比较坐标换算
int row = pos / width;
int col_source = pos % height;  // 快照 L42
int col_candidate = pos % width; // 从 pos = row*width + col 反解
```

**REPOSITORY EVIDENCE**　输入为类别 [B,C,H,W]、框参数 [B,4,H,W]、目标概率 [B,1,H,W]。cx=(dx+col)s，cy=(dy+row)s，宽高为 exp(dw或dh)s。输出框 [B,4,1,HW]，分数 [B,C,HW]。col 只参与水平中心运算，指针仍按 pos 取值，故边界检查可以通过而框出现横向平移。**TECHNICAL INFERENCE**　左右角同移，框宽、纵坐标和分数可保持正常。两个框交集与并集的面积比 IoU 可能越过抑制阈值，最终保留框集合可能变化。尚未运行端到端检测或测得 mAP 变化。[解码 kernel](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/yoloxDecodePlugin/yoloxDecodeKernel.cu#L54) · [NMS 阈值](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/samples/plugins/src/nmsPlugin/allClassNMS.cu#L286)

### B · 精度和逐层比对

**REPOSITORY EVIDENCE**　ORT saver 把节点输出加入图输出，建立 ONNX Runtime session，运行后以边名保存 NumPy 数组。IXRT saver 在执行 hook 内把层输入/输出复制为 NumPy，记录产生它的节点。compare.py 可只验最终输出或遍历中间边，尝试跨 reformat 匹配公共边，对找不到的边记录信息。融合后两图未必有一一对应的层；比较最近语义一致的子图边界。[ORT saver](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/ixrt/cli/compare_result/ort_layer_saver.py#L42) · [IXRT hook](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/ixrt/cli/compare_result/ixrt_layer_saver.py#L69)

compare_tensor 计算最大绝对差、绝对差之和、平均相对差和余弦相似度。相对差分母为 max(|res|,|ref|)+0.001。验收结合余弦、平均相对差及启用的最大差/差和阈值。全零张量有特别处理。平均值可能掩盖个别大误差，余弦对整体正比例缩放不敏感。DeepSparkInference 的 2025-08-28 快照 7ece218cb47668aa43da07d0f8987892fe762560 中，分类 runner 有 ORT 和 IXRT 路径；用标签验 top-1/top-5 与逐元素对参考是两种检查。简历中的 PyTorch 是个人工作所述参考，公开 saver 使用 ORT。[指标与判定](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/ixrt/cli/compare_result/compare.py#L135) · [分类 runner](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/inference.py)

**TECHNICAL INFERENCE**　先对齐输入、预处理、layout 和导出图。用同输入比较 PyTorch 与 ORT FP32，若二者已分歧，优先查导出语义；若一致，再看 IXRT FP32 和 FP16 在哪条公共边首次超出容差。固定上游张量单独重放该子图，可以区分继承的误差与本地计算引入的误差。捕获张量会改变计时条件，性能另跑。

### C · 从模型算子到可执行实现

ONNX 用有向图表示计算，节点说明域、操作类型、属性和输入输出边。模型为每个域声明 opset，解析器据此选择对应版本的算子语义。shape inference 是根据输入和属性推导输出形状；符号维只给约束，仍需运行时支持具体 shape、dtype 和 layout。PyTorch 能执行的操作，导出器可能无法表达，或目标解析器认识该名字却缺少指定精度的实现。定位时分别检查导出、解析、构建、执行这四处。

**REPOSITORY EVIDENCE**　历史 ResNet 导出器用 opset 13、动态 batch。YOLOv5 图重写器验证若干父路径，提取类别、stride、anchor 等参数后创建 YoloV5Decoder 节点；另一个公开的 YOLOX 插件展示 creator 注册、输出维度、格式协商、初始化、enqueue 和反序列化。两者属于不同模型。**TECHNICAL INFERENCE**　遇到缺算子，先评估用已有节点分解，检查广播、形状、特殊值和舍入；若代价太高或语义难表达，再评估自定义域及插件、加载注册库、版本匹配、序列化和维护成本。[导出](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/classification/ixrt_common/export.py#L71) · [图改写](https://github.com/Deep-Spark/iluvatar-corex-ixrt/blob/a18bb5e/tools/optimizer/passes/fusion_yolov5_decoder.py#L61)

**REPOSITORY EVIDENCE · 一个直接使用 PyTorch 输出的例子**　DeepSpark 的 DETR 导出脚本在 validate 分支用同一输入计算 PyTorch 的 pred_logits 和 ORT CPU 的第一个输出，打印两者最大绝对差。该分支没有根据此差值作自动通过判定，仅覆盖所选 logits。它展示了怎样先隔离导出阶段；没有执行 IXRT。[DETR 导出验证 L82–89](https://github.com/Deep-Spark/DeepSparkInference/blob/7ece218/models/cv/object_detection/detr/ixrt/export_model.py#L82)
