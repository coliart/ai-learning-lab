"""Demo01 降级版：手写最小训练循环。

每次 epoch 打印一行：shape 流、loss、第一个参数的梯度范数。
"""

import torch
from torch import nn
from torch.utils.data import DataLoader

import sys
from pathlib import Path

# 允许 `uv run python demo01-basic-classifier/src/train.py` 与 `pytest` 两种方式导入同目录模块
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TrainingConfig  # noqa: E402
from dataset import MyDataset  # noqa: E402
from model import MyModel  # noqa: E402


def main() -> None:
    torch.manual_seed(0)
    config = TrainingConfig()

    dataset = MyDataset()
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    model = MyModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        for inputs, labels in dataloader:
            logits = model(inputs)          # [B, 2]
            loss = criterion(logits, labels)  # labels 是 1 维 [B]，int64

            optimizer.zero_grad()
            loss.backward()
            grad_norm = model.linear.weight.grad.norm().item()
            optimizer.step()

            total_loss += loss.item()

        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(
                f"epoch={epoch + 1:3d} "
                f"inputs={tuple(inputs.shape)} "
                f"logits={tuple(logits.shape)} "
                f"labels={tuple(labels.shape)} "
                f"loss={total_loss / len(dataloader):.4f} "
                f"|grad_W|={grad_norm:.4f}"
            )

    model.eval()
    with torch.no_grad():
        x = torch.stack([s[0] for s in dataset.samples])
        logits = model(x)
        pred = logits.argmax(dim=1)
        gold = torch.tensor([s[1] for s in dataset.samples])
        print(f"final accuracy = {(pred == gold).float().mean().item():.2f}")


if __name__ == "__main__":
    main()
