"""D4：手写训练循环 forward -> loss -> backward -> step。

先用 1 个 batch 验证四个环节真的发生了，再谈多 step / 多 epoch。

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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "verify"))

from agnews_dataset import AGNewsDataset  # noqa: E402
from agnews_model import AGNewsClassifier  # noqa: E402
from devices import train_device  # noqa: E402

MODEL = "distilbert-base-uncased"
BATCH_SIZE = 8
LR = 2e-5


def build_batch(device: torch.device) -> dict[str, torch.Tensor]:
    raw = load_dataset("ag_news", split="train").shuffle(seed=20).select(range(200))
    tok = AutoTokenizer.from_pretrained(MODEL)
    ds = AGNewsDataset(raw["text"], raw["label"], tok, max_length=64)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, collate_fn=DataCollatorWithPadding(tok))
    batch = next(iter(dl))
    return {k: v.to(device) for k, v in batch.items()}


def main() -> None:
    device = train_device()
    print(f"device = {device}")

    torch.manual_seed(0)
    model = AGNewsClassifier(MODEL, num_labels=4).to(device)
    model.train()  # 训练模式：dropout 打开

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    batch = build_batch(device)
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]

    print("\n--- 输入 ---")
    print(
        f"input_ids      {tuple(input_ids.shape)} {input_ids.dtype} {input_ids.device}"
    )
    print(
        f"attention_mask {tuple(attention_mask.shape)} {attention_mask.dtype} {attention_mask.device}"
    )
    print(f"labels         {tuple(labels.shape)} {labels.dtype} {labels.device}")

    # 记录 step 前的权重，用来证明参数真的被改了
    before = model.classifier.weight.detach().clone()

    # --- 四个环节 ---
    optimizer.zero_grad()
    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    after = model.classifier.weight.detach()
    delta = (after - before).abs().max().item()
    n_grad = (model.classifier.weight.grad != 0).sum().item()
    n_total = model.classifier.weight.numel()

    print("\n--- 训练一步 ---")
    print(f"logits         {tuple(logits.shape)}  (期望 [B, 4])")
    print(f"loss           {loss.item():.6f}  dim={loss.dim()}  (期望 0 维)")
    print(f"classifier.weight.grad 非零  {n_grad}/{n_total}")
    print(f"classifier.weight 前后最大差 {delta:.3e}  (>0 说明 step 真的改了参数)")

    # --- 参数真的更新了？---
    ok1 = logits.shape == (BATCH_SIZE, 4)
    ok2 = loss.dim() == 0
    ok3 = n_grad > 0
    ok4 = delta > 0
    print(f"[{'PASS' if ok1 else 'FAIL'}] logits.shape == [{BATCH_SIZE}, 4]")
    print(f"[{'PASS' if ok2 else 'FAIL'}] loss 是 0 维")
    print(f"[{'PASS' if ok3 else 'FAIL'}] 梯度非空")
    print(f"[{'PASS' if ok4 else 'FAIL'}] 参数被 step 更新")
    print(f"\nD4 {'PASS' if all([ok1, ok2, ok3, ok4]) else 'FAIL'}")


if __name__ == "__main__":
    main()
