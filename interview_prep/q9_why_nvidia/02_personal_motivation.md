# Q9 · 从做一个插件到想写一套库

**RESUME CLAIM**　体系结构、操作系统、荣誉线性代数、机器学习是简历列出的课程。实习做过 C++/CUDA 插件、模型移植、数值验证、性能基准和 CI。你有具体的切入点：一个式子写在纸上只有一行，实现它时却需要决定线程分工、数据存放位置和容许的舍入误差。

**候选个人动机，REQUIRES CONFIRMATION**　如果符合你的真实经历，可以这样串起来：最初对 AI 模型和软件感兴趣；实习时为了让模型真正运行，开始关心 GPU 为什么等数据、相同数学运算为何表现不同；现在想把一个插件上的思考推广到许多调用者都能使用的库。若最喜欢的是追查误差，也可以从“怎样在换精度后依然知道答案可信”开头。请选自己会在没有面试时也愿意追下去的问题。

**为什么具体到 NVIDIA**　这个岗位把两端放在同一份工作里。上面有 cuDNN / FlashInfer 的调用者和多种工作负载，下面有 GPU 架构与 kernel 工程师；中间要做形状选择、数值契约和可靠实现。你已经接触了运行时作者和模型移植者两种视角；下一步想学的是一个可复用实现怎样服务多个调用者。目标可具体到“不同序列长度为何适合不同注意力执行策略”，保留 “I'd like to learn” 的语气。[官方岗位](https://nvidia.wd5.myworkdayjobs.com/nvidiaexternalcareersite/job/us-ca-santa-clara/software-engineer--dl-kernel-libraries---new-college-grad-2027_jr2027337)

**讲述分量**　第一句给出个人好奇的问题，一句话说明经历，一句话说明 NVIDIA 能让你继续研究的具体工作，最后点出对下游开发者的意义。无需逐一背库名，或说自己在生产中用过 cuDNN、FlashInfer、CUTLASS、cuBLASLt 或 Tensor Cores。
