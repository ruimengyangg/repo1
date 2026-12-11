# Q1｜可以直接练习的英语回答

### Main answer · 约 60–90 秒

During my internship at Iluvatar CoreX, I worked on a C++/CUDA operator plugin for IXRT, our inference runtime. Every time a model called that operator, the next step depended on its output. My goal was to get that output ready sooner while preserving numerical accuracy.

I built a C++ benchmark harness that measured median and P95 latency across different batch sizes, input shapes, and precisions. I also tracked throughput and time spent on memory transfers.

On the plugin, I fused operations so a kernel could use an intermediate value as soon as it produced it. I changed how threads accessed memory so neighboring threads could read neighboring values, and I used warp-level parallelism to divide the work. Together, those changes reduced operator latency by 38%.

In my broader validation work, I checked IXRT outputs against PyTorch and added accuracy and dynamic-shape regression tests. I learned to define exactly what I was timing and check the output alongside every performance result.

### 30-second answer

At Iluvatar CoreX, I optimized a C++/CUDA operator plugin for IXRT. I built a harness that tracked P50 and P95 latency, throughput, and transfer overhead. I used kernel fusion, coalesced memory access, and warp-level parallelism to reduce operator latency by 38% while preserving correctness. I also validated model outputs against PyTorch. I learned to measure the cost of moving data as carefully as the cost of doing the math.

### 中文理解

第一段把任务说小、说准：你优化的是推理路径中的一个算子，要求输出仍然正确。第二段回答“怎么量”：P50 表示典型延迟，P95 能揭示慢请求，同时记录吞吐和传输开销，给不同工作负载建立可比较的数据。第三段把三个技术名词说成动作：少存一次中间张量、让相邻线程读相邻值、让同组线程分担工作。最后把结果限定为算子延迟降低 38%，并用模型级 PyTorch 对照和 CI 的经历说明你怎样看待正确性。

**RESUME CLAIM**　口述中的个人工作与数字来自岗位简历。**TECHNICAL INFERENCE**　对三个机制和工程收获的描述可用公开实例辅助解释。**REQUIRES CONFIRMATION**　简历未说明 38% 是 P50 还是其他统计量，也未说明该插件的参考实现、warp 内算法、各技术各自贡献。在补齐前，保留 “my broader validation work” 的范围。回答 “which operator?” 时请看 [第 1 个追问](05_followup_questions.md)，不要把公开 YOLOX 示例换成个人履历。
