# Q9 · Why NVIDIA?

## 60–90 seconds

What excites me about NVIDIA is that the kernel libraries team works on a question I came away from Iluvatar wanting to understand better: how do you make one operation work well for all the different models that call it?

At Iluvatar, I worked on both sides of that problem. I wrote a C++/CUDA operator plugin, and I also ported models into the runtime. Writing the plugin got me interested in where the data goes and how threads share the work. Porting models gave me the caller’s perspective: I want to change a batch size or a precision and still be able to trust the result.

This role mentions cuDNN and FlashInfer and working directly with GPU architecture engineers. I’d love to learn how that team chooses an implementation when, say, the sequence length changes the cost of attention. I like the idea that doing that work well once can help developers running many different models.

## 30 seconds

At Iluvatar, I wrote an operator plugin and also ported models that depended on a runtime. That made me curious about both sides of a library call. NVIDIA’s role brings them together through cuDNN, FlashInfer, and collaboration with GPU architecture engineers. I’d like to learn how to turn a kernel that works for one input into something developers can rely on across many models and shapes.

## Conversational alternative

The part I’d happily spend an afternoon figuring out is why the same piece of math runs beautifully for one input shape and poorly for the next. That question feels pretty real after working on an IXRT plugin and then checking model outputs across shapes and precisions. At NVIDIA, I could follow it from the library call down to what the GPU is doing, alongside people who work on both. And if we figured it out, someone using that library could get the benefit without having to solve the whole problem again. That sounds like work I’d enjoy.

三版动机均为候选自述。岗位事实见[官方记录](https://nvidia.wd5.myworkdayjobs.com/nvidiaexternalcareersite/job/us-ca-santa-clara/software-engineer--dl-kernel-libraries---new-college-grad-2027_jr2027337)。
