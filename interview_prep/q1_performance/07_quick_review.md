# 面试前一页｜只复习 Q1

**RESUME CLAIM**　2025 夏，IXRT C++/CUDA 插件；目标是算子更快、输出正确；融合、合并访存、warp 协作；结果为算子延迟下降 38%。工具量过 P50/P95、吞吐、传输开销、kernel 利用率。45+ 是工具配置数，10+ 是移植验证的模型数，25+ 是 CI 测试数。

| 面试官要听什么 | 你要能说清的一句话 |
|---|---|
| Where did the time go? | 先说明算子边界，再把提交、设备执行、复制分开。 |
| Fusion | FP32 单消费者中间量若有 N 个元素，一写一读合计 8N 字节。 |
| Coalescing | 看同一指令的邻近 lane 地址，固定通道的相邻空间位置通常连续。 |
| Warp | NVIDIA 的 32 个 lane 可以分担工作，shuffle 适合组内交换。 |
| Fair timing | 相同 shape、dtype、输入、编译与设备。预热，同流事件，等待完成，存原始样本。 |
| 38% | (旧−新)/旧；新时间是旧的 62%。确认统计量和条件后再给毫秒数。 |
| Correctness | 先对齐 shape/layout，再逐元素比较，近零用绝对误差，补边界和模型指标。 |

**REPOSITORY EVIDENCE**　YOLOX 每线程一个空间位置，一个 kernel 输出框和分数，无显式 shuffle；DeepSpark Welford 才有实际 shuffle。**LOCAL EXPERIMENT**　M1 上 1024² 中心变换 P50 为 390.833 → 232.291 µs，输出差为零。2×3 复现说明方形测试会掩盖列索引错误。讲这些例子时用 “In a public example I studied…” 或 “In a CPU experiment I ran while preparing…”。

**REQUIRES CONFIRMATION**　算子名字、基线、工作负载、计时范围及历史测量对。先练[主答](04_interview_answer.md)，再尝试不用术语画出原实现的一次读写和线程分工。
