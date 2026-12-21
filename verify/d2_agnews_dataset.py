"""D2 验收：逐条核对 AGNewsDataset 的 5 条约束。

约束：
1. len(ds) == 200
2. ds[0] 是 dict，含 input_ids / attention_mask / labels 三个键
3. ds[0]["input_ids"] 是一维 tensor，长度不固定
4. ds[0]["labels"] 是 0 维 tensor
5. DataLoader 出一个 batch：input_ids == [B, L]，labels == [B]
"""

import sys
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "demo01-basic-classifier" / "src")
)

from agnews_dataset import AGNewsDataset  # noqa: E402

N = 200
MODEL = "distilbert-base-uncased"


def main() -> None:
    raw = load_dataset("ag_news", split="train").shuffle(seed=20).select(range(N))
    tok = AutoTokenizer.from_pretrained(MODEL)

    ds = AGNewsDataset(raw["text"], raw["label"], tok, max_length=64)

    # --- 1 ---
    ok1 = len(ds) == N
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. len(ds) = {len(ds)} (期望 {N})")

    s0 = ds[0]

    # --- 2 ---
    keys = set(s0.keys())
    ok2 = keys == {"input_ids", "attention_mask", "labels"}
    print(f"[{'PASS' if ok2 else 'FAIL'}] 2. keys = {sorted(keys)}")

    # --- 3 ---
    len0 = s0["input_ids"].shape
    len1 = ds[1]["input_ids"].shape
    ok3 = s0["input_ids"].dim() == 1 and ds[1]["input_ids"].dim() == 1 and len0 != len1
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3. input_ids[0]={tuple(len0)} input_ids[1]={tuple(len1)}"
        f" (都是一维且长度不同)"
    )

    # --- 4 ---
    lab = s0["labels"]
    ok4 = lab.dim() == 0 and lab.dtype == torch.long
    print(
        f"[{'PASS' if ok4 else 'FAIL'}] 4. labels.shape={tuple(lab.shape)} dtype={lab.dtype} value={lab.item()}"
    )

    # --- 5 ---
    B = 4
    dl = DataLoader(ds, batch_size=B, collate_fn=DataCollatorWithPadding(tok))
    batch = next(iter(dl))
    ok5 = (
        batch["input_ids"].shape[0] == B
        and batch["input_ids"].dim() == 2
        and batch["labels"].shape == torch.Size([B])
    )
    print(
        f"[{'PASS' if ok5 else 'FAIL'}] 5. input_ids={tuple(batch['input_ids'].shape)}"
        f" attention_mask={tuple(batch['attention_mask'].shape)}"
        f" labels={tuple(batch['labels'].shape)} dtype={batch['labels'].dtype}"
    )

    # 额外：不出错地遍历整个 DataLoader，确认没有越界 / 长度异常
    n_batches, n_seen = 0, 0
    lens = []
    for b in dl:
        n_batches += 1
        n_seen += b["labels"].shape[0]
        lens.append(b["input_ids"].shape[1])
    print(f"[INFO] 遍历 {n_batches} 个 batch，共 {n_seen} 条；各 batch 的 L = {lens}")

    all_ok = ok1 and ok2 and ok3 and ok4 and ok5
    print(f"\nD2 {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
