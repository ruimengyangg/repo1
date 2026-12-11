# Q4 · 选择一个可以在白板上验证的根因

| 候选 | 简历与岗位关联 | 可展示的证据、技术深度 | 可解释性、追问风险 |
|---|---|---|---|
| **主例：动态形状下的解码坐标** | 实习解决过动态形状；库代码必须遵守 layout、shape 契约 | 固定版本有具体表达式、独立枚举参考、九组 shape 对照，能追到几何输出 | 一张 2×3 网格讲清。个人工单、是否支持矩形和上线效果未知 |
| **备例：FP16/FP32 首次分歧** | 实习用 PyTorch 对照过数值差异；混合精度是库设计问题 | 三个数隔离输入量化、累加、分类阈值，有真实逐层工具作参照 | 数值可手算，实验图是教学构造。若能回忆真实出错层，此例可升为主例 |
| 不支持的 ONNX 算子 | 简历明确解决过；涉及图与后端接口 | OpenCV 真正解析了两个微型 ONNX 图，公开 IXRT 有注册和重写代码 | 导入错误容易定位；缺失的真实 IXRT 算子及更改方式仍未知 |

### 动态形状主例的调试时间线

以下是 **REPOSITORY EVIDENCE / LOCAL EXPERIMENT** 支持的复盘步骤，线上症状与处理顺序属于 **REQUIRES CONFIRMATION**。

1. **症状**　可观测的是坐标枚举与表达式不一致。若线上只出现框偏移，先取得后处理前的候选框。
2. **难点**　H=W 时两个除数相同。分数和张量维度看起来都正常，最后的框过滤又可能掩盖最早分歧。
3. **复现**　固定 B=1,H=2,W=3，给每个位置标上行列。pos=2 就能区分两个表达式。
4. **列假设**　预处理转置、缓存 H/W、batch 偏移、精度转换、坐标解码或 NMS 都可能改变最终框。
5. **缩小范围**　选择解码和 NMS 的边界，不用权重、数据集或阈值。用普通整数求网格，排除本例里的舍入干扰。
6. **比较中间值**　pos=2 时 row=0，参考 col=2，源码 col=0。首次分歧已出现，尚未做浮点框计算。
7. **解释根因**　一行包含 W 个位置，余数每 W 项重新从零开始。用 H 令这个周期变成 H。方图正好隐藏差异。
8. **候选修正**　用 pos%W 计算列。另核对入口的 H/W 与实际描述符，两个问题可以独立存在。
9. **验证**　九组输入，改正表达式后每个 batch、每个位置都和枚举一致。在兼容设备上还应比对整张框/分数张量及最终检测指标。
10. **防复发**　保留方图作控制，两种长宽方向、单行/单列、尾块、B>1；用不同 batch 标记值再测真实缓冲区。序列化后切换 profile 重跑。记录首个错误坐标和期望值，便于下一次定位。

### 精度备例的讲法

先说实习期间确实处理过 FP16/FP32 输出差异。将真实参考输入固定，核对形状、预处理、dtype，再逐边比较。用本地三项和作为单独例子：输入和乘法相同，第二次前缀值舍入，最后的布尔判断翻转。改累加器后错误消失，说明可以用一次局部干预检验原因。真实故事还需要当时的层名、异常值、修复和回归输入。如果只能记起类别，口述保留“公开例子”或“简化例子”的时间界限。

**备例口述（可接追问）。** “I dealt with FP16 and FP32 discrepancies when porting models to IXRT, using PyTorch as a reference. A small case that illustrates how I’d isolate one is adding 2048, one, and minus 2048. All three inputs fit in half precision. The first difference appears when the partial sum should be 2049. It rounds to 2048, so the final answer is zero. Changing only the accumulator to FP32 restores the one. In a model, I’d use the same idea: hold the input fixed, find the first tensor outside the accuracy budget, and change one stage to check the explanation.”
