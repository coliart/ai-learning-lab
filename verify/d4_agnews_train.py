"""D4 在线验收：真实 AG News + 真实 distilbert 权重，跑 1 个 batch。

验证训练循环的四个环节真的按顺序发生了（不是"没报错"就算过）：
    1. logits.shape == [B, 4]
    2. loss 是 0 维
    3. backward 填满了 .grad
    4. step 真的改了参数（weight 前后差 != 0）

另外记录：真实 batch 的 L、类别分布、device。
device 用 devices.train_device()：Mac 上是 mps，Windows 上是 cpu。
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "demo01-basic-classifier" / "src")
)

from agnews_train import (  # noqa: E402
    BATCH_SIZE,
    LR,
    build_batch,
    build_model,
    build_optimizer,
    train_step,
)
from devices import train_device  # noqa: E402


def main() -> None:
    device = train_device()
    print(f"device = {device}   lr = {LR}")

    model = build_model(device)
    optimizer = build_optimizer(model)
    batch = build_batch(device)

    print("\n--- 输入 ---")
    for k in ("input_ids", "attention_mask", "labels"):
        t = batch[k]
        print(f"{k:<15} {tuple(t.shape)} {str(t.dtype):<14} {t.device}")
    print(f"labels 分布      {batch['labels'].tolist()}")

    before = model.classifier.weight.detach().clone()

    logits, loss = train_step(model, optimizer, batch)

    delta = (model.classifier.weight.detach() - before).abs().max().item()
    n_grad = (model.classifier.weight.grad != 0).sum().item()
    n_total = model.classifier.weight.numel()

    print("\n--- 训练一步 ---")
    print(f"logits                     {tuple(logits.shape)}")
    print(f"loss                       {loss.item():.6f}  dim={loss.dim()}")
    print(f"classifier.weight          {tuple(model.classifier.weight.shape)}")
    print(f"classifier.weight.grad     {tuple(model.classifier.weight.grad.shape)}")
    print(f"grad 非零元                {n_grad}/{n_total}")
    print(f"weight 前后最大差          {delta:.3e}")
    print(
        f"ln(4) = {torch.log(torch.tensor(4.0)).item():.6f}  （未训练时 loss 应接近此值）"
    )

    ok1 = logits.shape == (BATCH_SIZE, 4)
    ok2 = loss.dim() == 0
    ok3 = n_grad > 0
    ok4 = delta > 0
    ok5 = loss.item() < 5.0  # 未训练模型不该出现离谱的 loss

    print()
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. logits.shape == [{BATCH_SIZE}, 4]")
    print(f"[{'PASS' if ok2 else 'FAIL'}] 2. loss 是 0 维")
    print(f"[{'PASS' if ok3 else 'FAIL'}] 3. 梯度非空")
    print(f"[{'PASS' if ok4 else 'FAIL'}] 4. 参数被 step 更新")
    print(f"[{'PASS' if ok5 else 'FAIL'}] 5. loss 合理 (< 5.0)")

    all_ok = all([ok1, ok2, ok3, ok4, ok5])
    print(f"\nD4 {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
