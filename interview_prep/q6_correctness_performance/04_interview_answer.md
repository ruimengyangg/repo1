# Q6 · Correctness and performance

## 60–90 seconds

I start by asking what the caller needs to be able to rely on. A box has to come from the right position in the input. With a floating-point sum, there may be room for a small difference, depending on what uses that sum next.

That distinction mattered at Iluvatar CoreX. I optimized an IXRT operator whose latency dropped by 38%, and my model-validation work included checking FP16 and FP32 outputs against PyTorch. If a faster version changes an output, I want to know where the difference first appears. For example, if small contributions disappear during a long sum, I’d try keeping the inputs in FP16 and accumulating in FP32. Then I’d check the error again, including inputs close to a decision threshold.

I’d also compare typical and tail latency across the shapes we support. If the improvement disappears in the measurement noise, I’d keep the simpler version. A fast path earns its complexity when I can explain both the gain and the error it allows.

## 30 seconds

I define what has to be exact and where the caller can tolerate rounding. At Iluvatar, my model-validation work used PyTorch outputs as a reference. For a faster kernel, I’d check boundary inputs and downstream decisions, then compare median and tail latency on the supported shapes. If it changes a required result or the gain is too small to measure reliably, I’d keep the simpler implementation.

个人结果来自简历。窄输入、宽累加是说明决策的例子；实习中是否实施过该方案待确认。
