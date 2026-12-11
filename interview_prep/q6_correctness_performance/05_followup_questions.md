# Q6 · Engineering judgment follow-ups

| Question | Spoken answer | 中文抓手 |
|---|---|---|
| 1. What must be exact? | Shapes, index mappings, and required discrete outputs must meet the interface contract. | 错位不能靠调容差解决。 |
| 2. Why allow different floats at all? | A different reduction tree rounds at different intermediate values. The caller may allow a bounded difference. | 实数加法结合律不等于浮点结合律。 |
| 3. How do you choose tolerances? | I'd set them from the precision, output scale, accumulation length and downstream decision margin, before evaluating the candidate. | 保留临界样本和误差分布来检验预算。 |
| 4. Why both absolute and relative error? | Absolute error gives a useful scale around zero. Relative error tells me how large the discrepancy is compared with a meaningful signal. | 报告的分母下限与验收公式需各自写清。 |
| 5. Is FP32 accumulation always enough? | It helps if the loss happens during addition. It can't recover information lost when the input was cast. | 1e−8 转半精度为零即为反例。 |
| 6. Can a finite correct result overflow? | Yes. An intermediate half-precision sum can overflow before a later subtraction brings the mathematical result back in range. | 65504+65504−65504。 |
| 7. Why check the model after tensor checks? | A score close to a threshold can cross it even when its absolute change is small. | 比较变化样本的 margin、类别或保留框。 |
| 8. Is unchanged top-1 sufficient? | I'd also inspect tensor error and rare inputs. A typical prediction can stay the same while a supported corner case breaks. | 均值与整体准确率会稀释局部错误。 |
| 9. When can fusion hurt? | Extra live values can cause register spills, and removing an intermediate cast can change rounding. | 同时看总时间、寄存器和误差。 |
| 10. What if transposing enables faster loads? | I'd include both layout conversions and any downstream reuse when timing the change. | 转换可比单个 kernel 的节省更贵。 |
| 11. How do you handle a partial warp? | Where possible I'd have a full warp participate and give out-of-range elements the reduction identity. Otherwise I'd explicitly handle valid source lanes. | 掩码正确也不保证所读伙伴有效。 |
| 12. How would you measure a real gain? | I'd alternate matched inputs, warm up, time completed work, and look at the distribution across independent runs. | GPU 用事件计时；一次进程里的区间只是初筛。 |
| 13. Would you accept a faster median and a worse P95? | Only if the tail still meets the agreed budget on the relevant workloads and the benefit justifies it. | 服务尾延迟、离线批量吞吐的预算可能不同。 |
| 14. What if only one shape benefits? | I'd consider a guarded fast path, measure dispatch overhead, and keep a tested fallback. | 专门化引入额外的维护与测试成本。 |
| 15. Was 38% the minimum acceptance threshold? | It was the operator latency reduction on my résumé. I'd need the original records to give the historical release criteria. | 本地教学 5% 规则也有独立出处。 |
| 16. What if the reference itself is wrong? | I'd check hand-computable cases and a second implementation, then verify the written operator semantics. | 参考也需要独立验证。 |
| 17. How would you respond to a flaky benchmark? | I'd repeat it in fresh processes under controlled load and defer the change if the uncertainty still covers a negligible gain. | 延后判断与确认退化是不同结论。 |
