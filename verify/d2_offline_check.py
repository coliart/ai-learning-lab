"""D2 离线验收：不需要网络。

用真实 distilbert tokenizer（本地已缓存）+ 人造文本，只跳过 load_dataset 这一步。
验证 AGNewsDataset 的全部逻辑：长度、三个键、一维 input_ids、0 维 labels、
DataCollatorWithPadding 后的 [B, L] / [B]。
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "demo01-basic-classifier" / "src")
)

from agnews_dataset import AGNewsDataset  # noqa: E402

N = 200
MODEL = "distilbert-base-uncased"

# 人造数据：长度参差（3 词 ~ 60 词），标签 0..3 循环
SHORT = "world news"
MID = "the stock market rose sharply on tuesday after the federal reserve announced it would keep interest rates unchanged"
LONG = " ".join([MID] * 3)


def fake_data(n: int = N) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    for i in range(n):
        if i % 3 == 0:
            texts.append(SHORT + f" {i}")
        elif i % 3 == 1:
            texts.append(MID)
        else:
            texts.append(LONG)
    labels = [i % 4 for i in range(n)]
    return texts, labels


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    texts, labels = fake_data()
    ds = AGNewsDataset(texts, labels, tok, max_length=64)

    # --- 1 ---
    ok1 = len(ds) == N
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. len(ds) = {len(ds)} (期望 {N})")

    s0 = ds[0]

    # --- 2 ---
    keys = set(s0.keys())
    ok2 = keys == {"input_ids", "attention_mask", "labels"}
    print(f"[{'PASS' if ok2 else 'FAIL'}] 2. keys = {sorted(keys)}")

    # --- 3 --- 一维 + 长度随文本变化 + 不超过 max_length
    lens = [ds[i]["input_ids"].numel() for i in range(6)]
    all_1d = all(ds[i]["input_ids"].dim() == 1 for i in range(6))
    ok3 = all_1d and len(set(lens)) > 1 and max(lens) <= 64
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3. 前 6 条 input_ids 长度 = {lens}"
        f" (都一维={all_1d}, 有变化={len(set(lens)) > 1}, <=64={max(lens) <= 64})"
    )

    # --- 4 ---
    lab = s0["labels"]
    ok4 = lab.dim() == 0 and lab.dtype == torch.long
    print(
        f"[{'PASS' if ok4 else 'FAIL'}] 4. labels.shape={tuple(lab.shape)}"
        f" dtype={lab.dtype} value={lab.item()}"
    )

    # --- 5 ---
    B = 4
    dl = DataLoader(ds, batch_size=B, collate_fn=DataCollatorWithPadding(tok))
    batch = next(iter(dl))
    ok5 = (
        batch["input_ids"].shape[0] == B
        and batch["input_ids"].dim() == 2
        and batch["labels"].shape == torch.Size([B])
        and batch["labels"].dtype == torch.long
    )
    print(
        f"[{'PASS' if ok5 else 'FAIL'}] 5. input_ids={tuple(batch['input_ids'].shape)}"
        f" attention_mask={tuple(batch['attention_mask'].shape)}"
        f" labels={tuple(batch['labels'].shape)} dtype={batch['labels'].dtype}"
    )

    # 额外：完整遍历，确认每个 batch 的 L 随内容变化（不固定为 64）
    lens_per_batch = [b["input_ids"].shape[1] for b in dl]
    n_seen = sum(b["labels"].shape[0] for b in dl)
    flat = torch.cat([b["labels"] for b in dl])
    ok_extra = n_seen == N and flat.max().item() <= 3
    print(
        f"[{'PASS' if ok_extra else 'FAIL'}] 额外. 遍历到 {n_seen} 条,"
        f" 各 batch L = {lens_per_batch}, labels 范围 [{flat.min().item()}, {flat.max().item()}]"
    )
    print("        （L 不恒为 64 说明 padding 是逐 batch 动态补的）")

    all_ok = ok1 and ok2 and ok3 and ok4 and ok5 and ok_extra
    print(f"\nD2(offline) {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
