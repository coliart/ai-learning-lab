"""D4：手写训练循环 forward -> loss -> backward -> step。

本文件只提供"能跑的功能"，不打印 PASS/FAIL —— 验收在 verify/d4_agnews_train.py。

关于 label 形状（D4 的"故意失败"，实测报错原文）：
    把 label 传成 one-hot（shape [B, 4]、dtype int64）时：
    RuntimeError: Expected floating point type for target with class probabilities, got Long
    转成 float 后能跑通，loss 与 [B] int64 版本一致（差 1.19e-07，float32 精度极限），
    但显存是 B*C*4 字节、计算是 C 次乘加，数值还多一次浮点误差。
    所以标准分类用 [B] int64，不用 one-hot。one-hot 只用于软标签（label smoothing / 蒸馏 / mixup）。

四个环节：
    optimizer.zero_grad()  ->  清空上一步残留的 .grad（PyTorch 的 grad 是累加的）
    logits = model(...)    ->  forward
    loss = CE(logits, y)   ->  loss，0 维
    loss.backward()        ->  反向传播，把梯度填进每个参数的 .grad
    optimizer.step()       ->  按 .grad 更新参数
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

sys.path.insert(0, str(Path(__file__).parent))

from agnews_dataset import AGNewsDataset  # noqa: E402
from agnews_model import AGNewsClassifier  # noqa: E402

MODEL = "distilbert-base-uncased"
BATCH_SIZE = 8
LR = 2e-5
TOTAL = 200
N_TRAIN = 160
N_VAL = TOTAL - N_TRAIN


def split_data() -> tuple[tuple[list[str], list[int]], tuple[list[str], list[int]]]:
    """取前 200 条（已 shuffle(seed=20)），按顺序切 160/40。

    因为上游已经打乱过，顺序切等价于随机切，不需要再打乱一次。
    切分放在这里而不是 AGNewsDataset 里：Dataset 只管"给 texts/labels 就出样本"，
    分不分训练验证不是它的职责。
    """
    raw = load_dataset("ag_news", split="train").shuffle(seed=20).select(range(TOTAL))
    texts, labels = raw["text"], raw["label"]
    return (
        (texts[:N_TRAIN], labels[:N_TRAIN]),
        (texts[N_TRAIN:], labels[N_TRAIN:]),
    )


def build_loaders(device: torch.device):
    """建训练/验证两个 DataLoader。返回 (train_loader, val_loader, tokenizer)。"""
    (train_texts, train_labels), (val_texts, val_labels) = split_data()
    tok = AutoTokenizer.from_pretrained(MODEL)
    collate = DataCollatorWithPadding(tok)
    train_ds = AGNewsDataset(train_texts, train_labels, tok, max_length=64)
    val_ds = AGNewsDataset(val_texts, val_labels, tok, max_length=64)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )
    return train_loader, val_loader, tok


def move(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def build_batch(device: torch.device) -> dict[str, torch.Tensor]:
    """取第一段 200 条、按 seed 打乱、取第 1 个 batch 并搬到 device。"""
    raw = load_dataset("ag_news", split="train").shuffle(seed=20).select(range(200))
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = AGNewsDataset(raw["text"], raw["label"], tok, max_length=64)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, collate_fn=DataCollatorWithPadding(tok))
    batch = next(iter(dl))
    return {k: v.to(device) for k, v in batch.items()}


def build_model(device: torch.device) -> AGNewsClassifier:
    torch.manual_seed(0)
    model = AGNewsClassifier(MODEL, num_labels=4).to(device)
    model.train()  # 训练模式：dropout 打开
    return model


def build_optimizer(model: AGNewsClassifier) -> torch.optim.Optimizer:
    # 必须在 model 建好之后：优化器持有的是当时的参数列表。
    return torch.optim.AdamW(model.parameters(), lr=LR)


def train_step(
    model: AGNewsClassifier,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """走完 zero_grad -> forward -> loss -> backward -> step，返回 (logits, loss)。"""
    optimizer.zero_grad()  # PyTorch 的 .grad 是累加的，不清零就会跨 step 叠加
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    loss = F.cross_entropy(logits, batch["labels"])
    loss.backward()
    optimizer.step()
    return logits, loss


@torch.no_grad()
def evaluate(
    model: AGNewsClassifier,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """返回 (加权平均 loss, 准确率)。

    - model.eval()：关掉 dropout，让同一份输入得到确定的输出；
      否则评估结果每跑一次都不一样。
    - torch.no_grad()：评估不更新参数，不需要建计算图，省显存和算力。
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    for batch in dataloader:
        batch = move(batch, device)
        logits = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
        loss = F.cross_entropy(logits, batch["labels"])
        n = batch["labels"].shape[0]
        total_loss += loss.item() * n  # 按样本数加权，最后一个 batch 不满也不biased
        total_correct += (logits.argmax(dim=1) == batch["labels"]).sum().item()
        total_n += n
    return total_loss / total_n, total_correct / total_n


def train_epochs(
    model: AGNewsClassifier,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
) -> list[dict[str, float]]:
    """训练 epochs 轮，每轮结束评估一次，返回每轮的记录。"""
    history: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        model.train()  # 每个 epoch 开头重新打开 dropout
        run_loss = 0.0
        run_correct = 0
        run_n = 0
        for batch in train_loader:
            batch = move(batch, device)
            logits, loss = train_step(model, optimizer, batch)
            n = batch["labels"].shape[0]
            run_loss += loss.item() * n
            run_correct += (logits.argmax(dim=1) == batch["labels"]).sum().item()
            run_n += n
        train_loss = run_loss / run_n
        train_acc = run_correct / run_n
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": float(ep),
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
    return history
