# Q9 · Why this team? Follow-ups

| Question | Spoken answer | 中文解释 |
|---|---|---|
| 1. Why NVIDIA rather than another semiconductor company? | This particular role connects cuDNN and FlashInfer users with people working on the GPU architecture. That’s the feedback loop I want to learn from. | 讲目标岗位确有的协作方式，无需评价其他公司。 |
| 2. Why kernel libraries rather than application-level AI? | I enjoyed making a model run, but the question I kept coming back to was why its underlying operation behaved differently across shapes. | 喜欢基础软件的可复用性。个人兴趣要自己认可。 |
| 3. Which technologies interest you most? | cuDNN’s execution plans interest me, and I’d like to use CUTLASS to understand what different matrix tilings actually do. | 前者面向选择执行方案，后者便于看实现。 |
| 4. What interests you about GPU computing? | You can keep the math fixed and get a completely different outcome for latency just by changing how threads reach the data. | 同一 load 的 lane 地址分布影响访存事务。 |
| 5. CUDA versus CUTLASS? | CUDA is the programming platform and model. CUTLASS provides building blocks for implementing efficient computations such as tiled matrix multiplication on that platform. | 平台、组件库是两个层次。 |
| 6. cuBLAS versus cuDNN? | cuBLAS handles dense linear algebra, like matrix multiplication. cuDNN exposes neural-network computations such as convolution and attention. | 不需要假设二者的内部依赖。 |
| 7. Why do Tensor Cores matter? | They can do supported matrix multiply-accumulate operations efficiently. A kernel still has to supply the data in the right format and protect the required accuracy. | 硬件吞吐与端到端性能之间还有布局、搬运和精度。 |
| 8. What do you still want to learn? | I'd like to understand how a kernel library chooses a tile and accumulation type for a real workload, and how engineers validate that choice across architectures. | 具体学习目标比泛称想学 CUDA 更容易展开。 |
| 9. How did the internship prepare you? | I’ve written a runtime operator, checked model outputs against PyTorch, and built benchmarks across shapes and precisions. Those give me a starting point for evaluating a library change. | 只引用简历确认的能力。 |
| 10. What problem would excite you? | I'd like to take one attention workload, vary sequence length, and figure out when memory traffic changes the best implementation. | 这是未来兴趣，尚无实习 attention 报告。 |
| 11. What is cuBLASLt for? | It lets a caller describe a matrix multiply in more detail, including layouts and supported epilogues, and choose an algorithm under constraints like workspace. | epilogue 是写回前的缩放、偏置等尾处理。 |
| 12. What is hardware–software co-design to you? | A hardware feature changes which operations are cheap. Software exposes it in a form callers can use, and real workloads show architects where the next bottleneck is. | 举例从数据复用、累加精度或约束出发。 |
| 13. Have you shipped a cuDNN or FlashInfer change? | My internship work was in IXRT. My interest in cuDNN and FlashInfer comes from what I learned there and from reading about this role. | 不把公开源码和个人生产经验混为一谈。 |
