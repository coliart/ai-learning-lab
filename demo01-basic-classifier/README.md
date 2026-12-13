# Demo01 — Build the Training Loop（降级版）

> 降级版：用 6 个维度为 2 的样本、一个 `nn.Linear(2, 2)`，把
> `forward → loss → backward → step` 的每一步 shape 和梯度亲眼看一遍。
> 不涉及 tokenizer、HF 模型和 AG News——那是正规版（见 `AGNews-TODO.md`）。

## 怎么跑

```bash
uv sync
uv run python demo01-basic-classifier/src/train.py
```

或者直接用仓库里的虚拟环境（Windows）：

```powershell
.\.venv\Scripts\python.exe demo01-basic-classifier\src\train.py
```

## 预期输出（本机实测，CPU，seed=0）

```text
epoch=  1 inputs=(2, 2) logits=(2, 2) labels=(2,) loss=0.8675 |grad_W|=0.4423
epoch= 10 inputs=(2, 2) logits=(2, 2) labels=(2,) loss=0.3231 |grad_W|=0.0503
epoch= 50 inputs=(2, 2) logits=(2, 2) labels=(2,) loss=0.0717 |grad_W|=0.0630
final accuracy = 1.00
```

`labels` 是 `(2,)` 而不是 `(2, 1)`，因为 `CrossEntropyLoss` 要的是 1 维的类别下标
（`int64`），不是 one-hot。

## 文件

| 文件 | 职责 |
|---|---|
| `src/config.py` | 超参数（batch_size / lr / epochs） |
| `src/dataset.py` | 最小 `Dataset`：返回 `(x[B=2], label)` |
| `src/model.py` | `nn.Linear(2, 2)`，输出 logits `[B, 2]` |
| `src/train.py` | 手写循环：`zero_grad → backward → step` |
| `AGNews-TODO.md` | 正规版 D2–D5 的骨架，按天自己填 |
