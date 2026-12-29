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
