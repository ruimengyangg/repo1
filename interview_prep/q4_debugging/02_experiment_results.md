# Q4 · 三个可复现实验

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

**网格。** 独立嵌套循环枚举 batch、行和列作为 oracle；对照路径按模拟线性线程号计算索引并屏蔽尾块。32 线程仅为构造尾块的测试参数。每个 batch 都重复相同空间规律。测的是整数表达式，像素偏差由索引差乘 8 得出。真实插件缓存 H/W、精度、buffer 和下游模型均未执行。[代码](experiments/decode_grid.py) · [完整输出，含屏蔽线程数](experiments/grid.csv)

**首个数值偏差。** 对 [2048,1,−2048] 依次记录输入、乘 1、前缀和、是否大于 0.5。前三个输入在 FP16 中都可精确表示；输入与乘法最大差为 0。FP64 前缀是 [2048,2049,1]，FP16 是 [2048,2048,0]，首次差值超过教学阈值 0.25 的边为 prefix_sum，索引 1。最后决策从真变假。仅把累加器改为 FP32 就恢复参考结果。此图刻意选择精确输入，以隔离累加舍入；真实模型也可能在输入转换时首次产生误差。[代码](experiments/trace_precision.py) · [逐边输出](experiments/trace.txt) · [更广的误差实验](../q6_correctness_performance/02_experiment_results.md)

**不支持算子。** 用本机 PyTorch 的版本相关私有导出接口，在内存生成真正的 opset 13 ONNX 图，输入 FP32 [1,3]。自定义域 demo v1 的 Square 在 OpenCV DNN 导入阶段触发 missing dispatch map / Square 错误。将同一数学操作分解为标准 Mul(x,x)，导入成功，输出 [[4,0,2.25]] 与 torch.square 完全一致。脚本捕获预期的导入异常后继续检查成功路径，整体退出 0。自定义节点只为演示构造，此结果只描述当前 OpenCV 后端。[代码](experiments/compatibility.py) · [导入器原始诊断](experiments/compatibility.txt)
