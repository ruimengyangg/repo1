# Four spoken answers

主答与 30 秒版均摘自各题文件。Q4 中事后例子的时间说明是答案的一部分。

## Q1

### Main answer · 约 60–90 秒

During my internship at Iluvatar CoreX, I worked on a C++/CUDA operator plugin for IXRT, our inference runtime. Every time a model called that operator, the next step depended on its output. My goal was to get that output ready sooner while preserving numerical accuracy.

I built a C++ benchmark harness that measured median and P95 latency across different batch sizes, input shapes, and precisions. I also tracked throughput and time spent on memory transfers.

On the plugin, I fused operations so a kernel could use an intermediate value as soon as it produced it. I changed how threads accessed memory so neighboring threads could read neighboring values, and I used warp-level parallelism to divide the work. Together, those changes reduced operator latency by 38%.

In my broader validation work, I checked IXRT outputs against PyTorch and added accuracy and dynamic-shape regression tests. I learned to define exactly what I was timing and check the output alongside every performance result.

### 30-second answer

At Iluvatar CoreX, I optimized a C++/CUDA operator plugin for IXRT. I built a harness that tracked P50 and P95 latency, throughput, and transfer overhead. I used kernel fusion, coalesced memory access, and warp-level parallelism to reduce operator latency by 38% while preserving correctness. I also validated model outputs against PyTorch. I learned to measure the cost of moving data as carefully as the cost of doing the math.

## Q4

### 60–90 seconds

At Iluvatar CoreX, I helped port models from PyTorch and ONNX to IXRT. One of the harder parts was figuring out why a model ran successfully but gave a different answer. I used PyTorch outputs as a reference, and dynamic shapes were one class of issue I worked on.

A concrete example I can walk through comes from revisiting a public decoder after the internship. Each thread turns a flat position into a row and a column. On a square grid, the decoder agreed with a simple reference. On a two-by-three grid, four of the six positions mapped to the wrong column. Position two was the giveaway. It’s still in the first row, so its column should be two. The code took the remainder using the height and got zero.

Using the width matched the reference across all nine test cases. What I’d take back to a real model is that debugging move: find the smallest input where two explanations predict different outputs.

### 30 seconds

At Iluvatar, I debugged model-porting issues by checking IXRT outputs against PyTorch. A shape issue I studied afterward shows why small tests matter. A public decoder used the height to recover a column from a flat index. Square grids hid it. On a two-by-three grid, four positions were wrong. Using the width matched an independent reference. That gives me a concrete way to narrow down a much larger mismatch.

## Q6

### 60–90 seconds

I start by asking what the caller needs to be able to rely on. A box has to come from the right position in the input. With a floating-point sum, there may be room for a small difference, depending on what uses that sum next.

That distinction mattered at Iluvatar CoreX. I optimized an IXRT operator whose latency dropped by 38%, and my model-validation work included checking FP16 and FP32 outputs against PyTorch. If a faster version changes an output, I want to know where the difference first appears. For example, if small contributions disappear during a long sum, I’d try keeping the inputs in FP16 and accumulating in FP32. Then I’d check the error again, including inputs close to a decision threshold.

I’d also compare typical and tail latency across the shapes we support. If the improvement disappears in the measurement noise, I’d keep the simpler version. A fast path earns its complexity when I can explain both the gain and the error it allows.

### 30 seconds

I define what has to be exact and where the caller can tolerate rounding. At Iluvatar, my model-validation work used PyTorch outputs as a reference. For a faster kernel, I’d check boundary inputs and downstream decisions, then compare median and tail latency on the supported shapes. If it changes a required result or the gain is too small to measure reliably, I’d keep the simpler implementation.

## Q9

### 60–90 seconds

What excites me about NVIDIA is that the kernel libraries team works on a question I came away from Iluvatar wanting to understand better: how do you make one operation work well for all the different models that call it?

At Iluvatar, I worked on both sides of that problem. I wrote a C++/CUDA operator plugin, and I also ported models into the runtime. Writing the plugin got me interested in where the data goes and how threads share the work. Porting models gave me the caller’s perspective: I want to change a batch size or a precision and still be able to trust the result.

This role mentions cuDNN and FlashInfer and working directly with GPU architecture engineers. I’d love to learn how that team chooses an implementation when, say, the sequence length changes the cost of attention. I like the idea that doing that work well once can help developers running many different models.

### 30 seconds

At Iluvatar, I wrote an operator plugin and also ported models that depended on a runtime. That made me curious about both sides of a library call. NVIDIA’s role brings them together through cuDNN, FlashInfer, and collaboration with GPU architecture engineers. I’d like to learn how to turn a kernel that works for one input into something developers can rely on across many models and shapes.
