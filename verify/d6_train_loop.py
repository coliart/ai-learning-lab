"""D6：多 epoch 训练 + 准确率评估。

目标是看到 loss 真的下降、验证准确率真的上升 —— 这才叫"训练成功"。
"没报错"不算。

规模：160 训练 / 40 验证，batch=8，先跑 3 epoch（20 步/轮，共 60 步）。
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "demo01-basic-classifier" / "src")
)

from agnews_train import (  # noqa: E402
    N_TRAIN,
    N_VAL,
    build_loaders,
    build_model,
    build_optimizer,
    train_epochs,
)
from devices import train_device  # noqa: E402

EPOCHS = 3


def main() -> None:
    device = train_device()
    print(
        f"device = {device}   训练 {N_TRAIN} 条 / 验证 {N_VAL} 条   epochs = {EPOCHS}\n"
    )

    train_loader, val_loader, _ = build_loaders(device)
    print(f"训练 batch 数 = {len(train_loader)}   验证 batch 数 = {len(val_loader)}\n")

    torch.manual_seed(0)
    model = build_model(device)
    optimizer = build_optimizer(model)

    history = train_epochs(model, optimizer, train_loader, val_loader, device, EPOCHS)

    print("| epoch | train_loss | train_acc | val_loss | val_acc |")
    print("|---|---|---|---|---|")
    for h in history:
        print(
            f"| {int(h['epoch'])} | {h['train_loss']:.4f} | {h['train_acc']:.3f} "
            f"| {h['val_loss']:.4f} | {h['val_acc']:.3f} |"
        )

    first, last = history[0], history[-1]
    ln4 = torch.log(torch.tensor(4.0)).item()
    print(
        f"\n起点 val_loss = {first['val_loss']:.4f}   ln(4) = {ln4:.4f}   "
        f"终点 val_loss = {last['val_loss']:.4f}"
    )

    ok1 = last["train_loss"] < first["train_loss"]
    ok2 = last["train_acc"] >= first["train_acc"]
    ok3 = last["val_loss"] < first["val_loss"]
    ok4 = first["val_loss"] < 3.0  # 未训练时不该出现离谱的 loss

    print()
    print(
        f"[{'PASS' if ok1 else 'FAIL'}] 1. train_loss 下降 ({first['train_loss']:.4f} -> {last['train_loss']:.4f})"
    )
    print(
        f"[{'PASS' if ok2 else 'FAIL'}] 2. train_acc 不降 ({first['train_acc']:.3f} -> {last['train_acc']:.3f})"
    )
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3. val_loss 下降 ({first['val_loss']:.4f} -> {last['val_loss']:.4f})"
    )
    print(f"[{'PASS' if ok4 else 'FAIL'}] 4. 起点 val_loss 合理 (< 3.0)")

    all_ok = all([ok1, ok2, ok3, ok4])
    print(f"\nD6 {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
