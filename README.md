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
uv run python verify/t0_device.py    # 先确认在哪个设备上跑
uv run python verify/t1_shapes.py
uv run python verify/t2_autograd.py
uv run python verify/t3_causal_mask.py
uv run python verify/t4_layernorm.py
uv run python verify/t5_residual_grad.py
uv run python verify/t6_cross_entropy.py
```

## 设备说明（重要）

`mps.is_available() == True` **不等于**默认就在用 GPU。
例如 Mac 上实测：`torch 2.12.1 / mps.is_available=True / get_default_device()=cpu`，
即 `torch.zeros(1).device` 仍是 `cpu`。

因此：

1. 每个数值结论都要注明运行设备，先跑 `verify/t0_device.py`。
2. 要真正用上 GPU，必须显式 `.to("mps")`（或 `torch.set_default_device("mps")`）。
3. MPS 与 CUDA 不同，有未实现的算子与精度差异；GPU 化以实测为准，不以配置推断。

## Demo01 降级版

`demo01-basic-classifier/src/train.py` 是降级版 Demo01 的可运行版本
（手写 `zero_grad → backward → step` 循环，打印 shape 与梯度）。
它在 **Windows/CPU** 上实测输出 `final accuracy = 1.00`；Mac 上是否运行过尚未确认。

