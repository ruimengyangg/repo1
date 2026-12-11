# Q4 · Debugging a difficult problem

## 60–90 seconds

At Iluvatar CoreX, I helped port models from PyTorch and ONNX to IXRT. One of the harder parts was figuring out why a model ran successfully but gave a different answer. I used PyTorch outputs as a reference, and dynamic shapes were one class of issue I worked on.

A concrete example I can walk through comes from revisiting a public decoder after the internship. Each thread turns a flat position into a row and a column. On a square grid, the decoder agreed with a simple reference. On a two-by-three grid, four of the six positions mapped to the wrong column. Position two was the giveaway. It’s still in the first row, so its column should be two. The code took the remainder using the height and got zero.

Using the width matched the reference across all nine test cases. What I’d take back to a real model is that debugging move: find the smallest input where two explanations predict different outputs.

## 30 seconds

At Iluvatar, I debugged model-porting issues by checking IXRT outputs against PyTorch. A shape issue I studied afterward shows why small tests matter. A public decoder used the height to recover a column from a flat index. Square grids hid it. On a two-by-three grid, four positions were wrong. Using the width matched an independent reference. That gives me a concrete way to narrow down a much larger mismatch.

**使用说明**　开头是简历事实，中段是事后公开例子；末句是可采纳的经验。面试官若限定必须讲当天的单个事件，可直接说明目前能确认的是实习问题类别，再讲能够核实的个人工单。补证前，这份材料不能还原一次具体的历史修复。[需要补的三项](06_missing_historical_details.md)
