# Q4 · Debugging follow-ups

英文可直接口述。中文说明下一步怎样验证。

| Question | Spoken answer | 中文要点 |
|---|---|---|
| 1. Was YOLOX the model you personally fixed? | I can confirm dynamic-shape debugging during the internship. This specific decoder example comes from a later source review. | 归属要靠个人记录。 |
| 2. Why did the square case pass? | Height and width were equal, so the two remainder expressions produced identical values. | 方图上的更多随机数也无法区分这两个公式。 |
| 3. What's your smallest useful input? | A one-by-two grid already separates the formulas. Two by three also shows the row transition. | 单行第二个位置参考为 1，原式给 0。 |
| 4. What did you use as an oracle? | I enumerated batch, row, and column with nested loops. | 独立构造参考，避免复制错误公式。 |
| 5. How did you distinguish layout from rounding? | The first mismatch is an integer column, before any floating-point arithmetic. | 先看离散索引，再看浮点中心。 |
| 6. Did this cause an out-of-bounds load? | In this expression the column changes the decoded coordinate. The tensor loads are indexed separately by position. | tid 边界检查解决多余线程，解决不了合法地址上的错误语义。 |
| 7. Why include multiple batches? | The flat thread index must reset the spatial position at each batch boundary. | b=tid/(HW)，pos=tid%(HW)；真实内存另需不同 batch 内容。 |
| 8. What would NMS see? | Some boxes could move horizontally while keeping the same scores. That can change their overlap and which boxes survive. | 对下游影响是推论；需测 IoU、有效框与检测指标。 |
| 9. How would you test dynamic execution? | I'd alternate two supported shapes in one context and inspect the runtime descriptors and decoded outputs after each switch. | 还要考虑 engine 的优化 profile 和序列化回环。 |
| 10. How would you locate a mismatch in a fused graph? | I'd compare matching subgraph inputs and outputs, then replay the smallest suspect region with fixed inputs. | 融合后节点名可能消失；用语义相同的公共张量。 |
| 11. Why use both PyTorch and ONNX Runtime? | PyTorch gives me the original model. Running its export separately helps isolate errors introduced during conversion. | 同一预处理、权重、eval 状态才有可比性。 |
| 12. What was the first FP16 mismatch in the small test? | The inputs and scaled values matched. The second prefix sum rounded 2049 to 2048, which eventually flipped the decision. | 小和消失后再减 2048，产生 0 而非 1。 |
| 13. Would loosening tolerance fix it? | A tolerance can describe acceptable rounding. It can't justify a wrong coordinate or an incorrect required decision. | 先定契约；近零用绝对误差辅助判断。 |
| 14. How would you debug an unsupported operator? | I'd isolate one node, check its domain, opset, input types and attributes, then identify which stage rejects it. | 导出、导入、构建、运行的失败需要不同修法。 |
| 15. When would you implement a plugin? | If supported primitives can't express the semantics efficiently, I'd define the shape and precision contract before writing the plugin. | 还需验证注册名、版本、序列化和不支持配置的处理。 |
| 16. Does the local test prove the runtime failed? | It proves the coordinate discrepancy under a row-major rectangular contract. I'd need the actual engine and a supported rectangular profile to test deployment impact. | 目前只验证表达式与小型独立图。 |
| 17. What would catch this regression cheaply? | Keep the first failing coordinate as a unit test and a rectangular end-to-end case on supported hardware. | 快速数学测试与设备集成测试提供不同证据。 |
