# 本机实验｜命令、结果与解释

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
| 1 融合、2 CPU 访存、5 计时 harness | [bench.cpp](experiments/bench.cpp) | 同一 C++ 可执行文件顺序覆盖三项，编译 0，运行 0 | [stdout](experiments/summary.csv) · [732 次单独计时](experiments/timings.csv) |
| 4 数值正确性 | [validate.py](experiments/validate.py) · [shape_check.py](experiments/shape_check.py) | 上述 Python 命令各退出 0 | [16 行精度结果](experiments/accuracy.csv) · [矩形索引输出](experiments/shape_check.txt) |
| 2 CUDA 访存、3 两种归约 | [gpu_examples.cu](experiments/gpu_examples.cu) | **NOT EXECUTED**，无 CUDA 设备或 nvcc；编译与运行退出码均不适用，无输出 | 在 NVIDIA CUDA 主机上的复现命令为 `nvcc -O3 gpu_examples.cu -o /tmp/q1_gpu && /tmp/q1_gpu`。variant 0/1 是列优先/行优先，2/3 是 shared/shuffle。 |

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

**2｜访存。** 同一个行主序矩阵、同一个 y[i]=8x[i]，两种遍历均完整读写每个元素一次。连续版相邻迭代间隔 4 B，跨行版间隔 4×side B。CPU 自动搬入整条 cache line；先用相邻元素可在该行仍驻留时多次命中。跨行访问也会受预取、地址翻译、缓存组冲突、编译器向量化影响，尤其是这里的二次幂边长。算法工作量相同不保证指令数相同。GPU 对应概念是同一访存指令的一组 lane 同时发出的地址能否合并为少量事务，详见 [GPU 基础](06_gpu_fundamentals.md)。CUDA 版两种映射都写回原地址，改变输入输出两端的访问模式。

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
