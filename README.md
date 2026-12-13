# ai-learning-lab

A hands-on AI engineering learning lab covering deep learning, LLMs, agents and practical implementations.


AI-Study 的**代码与实验仓库**。学习文档在上一级目录的 `AI-Studying-routine-and-Instructions/`，
这里只放「能运行、能验证」的东西。

## 规则

1. 一个文件对应一个可独立运行的问题，不写"教学讲义"。
2. 每个脚本运行后必须打印**断言结果**或**数值**，而不是只打印说明文字。
3. 结论只有两种状态：`跑到过`（有输出）或 `没跑`。没有第三种。

## 怎么跑

```bash
uv sync
uv run python verify/t1_shapes.py
uv run python verify/t2_autograd.py
uv run python verify/t3_causal_mask.py
uv run python verify/t4_layernorm.py
uv run python verify/t5_residual_grad.py
uv run python verify/t6_cross_entropy.py
```

`demo01-basic-classifier/src/train.py` 是你在 Mac 上跑通的降级版 Demo01 的参考重建
（`Tensor(...)` 写法的错误已按你的实际修复方式改成 `torch.tensor(...)`，并在 CrossEntropyLoss
前把 label 变成 1 维），首次运行请对照你本地的版本，不一致的地方以你的版本为准并记录差异。

