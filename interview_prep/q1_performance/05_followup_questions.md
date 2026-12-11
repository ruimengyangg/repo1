# Q1 追问｜先理解中文，再用一句英语回答

每题的标记限定其证据来源。涉及未核实细节的英文句子用于诚实应答；拿到本人记录后，用一个具体、可复核的事实替换它。

**1. What specific operator did you optimize? — REQUIRES CONFIRMATION**

要补的是算子名、输入输出和在图中的位置。公开解码器把网格预测转成框和类别分数，可以拿来解释原理，但仓库没有把它与你个人的插件联系起来。

“I worked on a C++/CUDA operator plugin for IXRT. I’d need to check my project notes to give you its exact name.”

**2. What did the original implementation look like? — REQUIRES CONFIRMATION**

恢复原始 kernel 数、每次读写的张量和中间缓冲区大小。有融合并不能倒推出恰好有两个 kernel。本机的加法、乘法两阶段是有意构造的对照。

“I can explain the change I made: fusion kept intermediate work inside a kernel. I’d want to verify the original launch sequence before drawing it.”

**3. How did you identify the bottleneck? — RESUME CLAIM / TECHNICAL INFERENCE / REQUIRES CONFIRMATION**

能确认你量了延迟、传输开销、利用率；第一条 trace、工具和 counter 未知。复盘时先切开 H2D、算子、D2H，再区分短 kernel 间的空档与 kernel 内耗时，最后做只改变一个因素的 A/B。

“My harness tracked latency, transfer overhead, and kernel utilization. To pinpoint a bottleneck, I’d isolate the operator on a timeline and test one change against the baseline.”

**4. How did you determine whether the operator was memory-bound? — TECHNICAL INFERENCE**

算术强度是每搬一字节做多少计算。低强度是线索，进一步用实际读写字节除以 kernel 时间，对照同设备的持续带宽。若减少字节后时间随之下降而运算量类似，证据更强。非合并访问也可能造成低有效带宽；原始 counter 未知。

“I’d compare measured bytes per second with sustainable bandwidth on that device, then reduce intermediate traffic while holding the arithmetic roughly constant and check whether time falls.”

**5. What is kernel fusion? — RESUME CLAIM / TECHNICAL INFERENCE**

kernel 是主机提交到 GPU 的并行函数。若前一步产生的元素只供后一步使用，可能在一次 launch 内完成两步。融合的合法性取决于依赖、下游消费者、精度语义。

“Fusion lets one kernel produce a value and consume it immediately. For example, a thread can add a grid offset and scale the result before writing it out.”

**6. Why does kernel fusion reduce memory traffic? — TECHNICAL INFERENCE**

N 个 FP32 中间值，生产者写 4N 字节、消费者读 4N 字节。若中间值留在寄存器，能省去这 8N 字节的逻辑访问。缓存可能接住部分读写，实际 DRAM 节省量要用硬件计数器验证。

“A single-use FP32 intermediate costs one four-byte store and one four-byte load per element. Keeping it in a register can remove both requests.”

**7. When can kernel fusion hurt performance? — TECHNICAL INFERENCE**

合并后更多变量同时存活，可能降低并发度，甚至寄存器溢出。生产者和消费者可能偏好不同的 block 形状，或者中间结果会被多次复用。量所有受影响消费者的总时间。

“If fusion increases register pressure enough to cause spills, or forces two stages into a poor thread mapping, the combined kernel can take longer.”

**8. What is coalesced memory access? — TECHNICAL INFERENCE**

从一条指令横看一个 warp 的地址。相邻 lane 读取对齐连续 FP32 时，有用数据集中在少量内存段；大步长会触及更多段。合并不等于“一定只有一个事务”。

“It means a group of threads accesses addresses the hardware can serve with relatively few memory transactions. Adjacent lanes reading adjacent aligned elements is a common case.”

**9. How did you change the memory access pattern? — RESUME CLAIM / REQUIRES CONFIRMATION**

简历确认使用了 coalescing；原 layout 和 lane 映射要补。可以在白板上画已验证的公开例子：同一类别平面内 lane i 的地址为 base+i，单个线程下一轮类别访问才跨 HW。问及历史差异时要说明未知项。

“I optimized the plugin for coalesced access. The idea is to map neighboring lanes to neighboring elements. I’d need my original layout to give the exact before-and-after indexing.”

**10. What is a warp? — TECHNICAL INFERENCE / REPOSITORY EVIDENCE**

在 NVIDIA CUDA 上，一个 warp 是 32 个线程组成的执行组，每个线程是一个 lane。分支可使部分 lane 暂时不参与某条指令。IXRT 样例的两个编译分支对 kWarpSize 的设定不同，实习设备配置仍待核实。

“On NVIDIA GPUs, a warp is a group of 32 threads. Each lane has its own data, and the lanes can cooperate using warp-level instructions.”

**11. What is warp-level parallelism? — RESUME CLAIM / TECHNICAL INFERENCE**

把问题拆给同组线程，各自产生局部结果，需要时用组内原语交换。例如一个 lane 一个元素，五轮配对相加得出 32 个值的总和。具体实习任务是否归约未确认。

“It means dividing work across lanes in a warp. In a reduction, for example, each lane starts with one value and exchanges partial sums with partner lanes.”

**12. Why can warp shuffle be faster than shared-memory communication? — TECHNICAL INFERENCE**

shuffle 直接把另一个参与 lane 的寄存器值交给当前线程，省 shared store/load 和示例中的多次 block 屏障。它仍需要有效参与掩码，跨 warp 不能直接 shuffle。要测量替代实现，现代共享内存归约也可以优化。

“A shuffle can move a partial result directly between lanes, saving shared-memory loads, stores, and block-wide barriers when the communication fits within one warp.”

**13. How did you measure GPU kernel latency? — RESUME CLAIM / REQUIRES CONFIRMATION / TECHNICAL INFERENCE**

工具和个人计时 API 均待确认。解释可复现的方法：同流事件夹住待测工作、等 stop 完成、读取设备时间，重复采样。插件若有多个 kernel，把所有 launch 都夹在里面，单独记录 H2D/D2H。host 提交开销另测。

“I built a C++ profiling harness. To reproduce a device-side measurement, I’d record events on the same stream around the work, wait for the stop event, and collect repeated samples.”

**14. Why is GPU synchronization necessary? — TECHNICAL INFERENCE**

提交线程通常可以先返回。若在 enqueue 返回就停止 CPU 时钟，可能只测提交成本；若同步所有流，可能又把无关工作算入。设备事件计时应等待目标事件并覆盖全部依赖。

“Launches can return while the GPU is still working. Waiting for the relevant completion event makes sure the timing covers the work we care about.”

**15. Why did you use warm-up iterations? — TECHNICAL INFERENCE / REQUIRES CONFIRMATION**

首次执行可能初始化上下文、分配资源、填充缓存或改变时钟状态。稳态实验在两版相同预热后开始；冷启动体验应单列。公开脚本 3 次，本地实验 8 次；历史次数未知。

“For steady-state latency I’d warm up both versions so first-use initialization doesn’t dominate. I’d report cold-start latency separately if it mattered to the workload.”

**16. Why measure both P50 and P95? — RESUME CLAIM / TECHNICAL INFERENCE**

P50 是中位数；P95 附近体现慢的一端。优化后中位数下降、P95 升高是可能的，例如少量请求产生临时分配或系统竞争。P95 需要足够多的单次样本，最好多轮确认。

“P50 tells me what a typical request sees. P95 tells me whether slower requests also benefited or whether the change introduced more variability.”

**17. How was the 38% improvement calculated? — RESUME CLAIM / REQUIRES CONFIRMATION**

同条件下取同一个延迟统计量，(旧−新)/旧。新值为旧值的 62%，旧/新约 1.61。原始时间对、统计量及工作负载请补，不能把本机实验数字填进去。

“It’s the baseline latency minus the optimized latency, divided by the baseline. A 38% reduction means the operator took 62% of its previous time.”

**18. Did performance improve consistently across input shapes? — REQUIRES CONFIRMATION**

45+ 是整个 harness 的配置覆盖数。要回答一致性，需要每个 shape 的配对结果，特别是小 batch、非方图、边界尺寸。最小 shape 会对固定 launch 开销更敏感。

“My harness covered multiple shapes and batch sizes. I’d need the per-shape results to say how consistent the gain was or which shape benefited most.”

**19. How did you verify numerical correctness? — RESUME CLAIM / TECHNICAL INFERENCE / REQUIRES CONFIRMATION**

移植模型时用 PyTorch reference，CI 测精度和动态形状。插件专用 oracle 与阈值未知。做法是固定输入、先对齐维度和 dtype，比较逐元素绝对与相对差，再看模型指标；近零看绝对误差。

“In model validation I compared IXRT outputs with PyTorch, and I added accuracy and dynamic-shape regression tests. For a specific plugin I’d also check boundary inputs with a precision-appropriate tolerance.”

**20. What would you improve if you worked on this project again? — TECHNICAL INFERENCE**

留存可追溯的原始测量最有价值。按配置记录 baseline、融合单独启用、映射调整、warp 改动、组合版本的结果和误差；这能解释总收益来自哪里，也能暴露局部退化。

“I’d save the raw baseline and optimized timings for each shape, along with correctness results and one-change-at-a-time measurements. That would make the 38% result much easier to explain and reproduce.”
