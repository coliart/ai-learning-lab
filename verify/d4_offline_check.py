"""D4 离线验收：不下载 AG News，用随机初始化编码器 + 人造文本。

验证训练循环的四个环节确实发生了：
    1. forward 出 [B, 4]
    2. loss 是 0 维
    3. backward 填满了 .grad
    4. step 真的改了参数

另外验证两个常见错误的反面：
    - 不调 zero_grad() 时梯度会累加（第二个 step 的 grad 更大）
    - dropout 在 train() 下让两次 forward 结果不同，eval() 下相同
"""

import sys
from pathlib import Path

import os

# 本脚本不该联网：若哪一步意外触发下载，让它报错而不是卡在重试上。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorWithPadding, DistilBertConfig, DistilBertModel

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "demo01-basic-classifier" / "src")
)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from devices import train_device  # noqa: E402

MODEL = "distilbert-base-uncased"
BATCH_SIZE = 8
N = 200
LR = 2e-5


def tiny_config():
    """手工构造一个微型 DistilBertConfig：不联网，结构等价，hidden_size 保持 768。

    层数/头数调小，只为让 CPU 上跑得快；hidden_size=768 是为了让 classifier 的
    权重形状与真实模型一致，这样"参数被更新"的结论能直接搬到真实模型上。
    """
    return DistilBertConfig(
        vocab_size=30522,
        hidden_size=768,
        num_hidden_layers=2,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=512,
        n_layers=2,
        dropout=0.1,
        attention_dropout=0.1,
    )


class RandomInitClassifier(nn.Module):
    """与 agnews_model.AGNewsClassifier 结构一致，只把 from_pretrained 换成 from_config。"""

    def __init__(self, num_labels=4):
        super().__init__()
        self.encoder = DistilBertModel(tiny_config())
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0])


class TrickTokenizer:
    """把文本切成字符 id，长度天然参差，不依赖真实词表。

    实现 pad()，这样能直接复用 transformers 的 DataCollatorWithPadding ——
    切 padding 这件事与模型无关，没必要自己再写一份。
    """

    pad_token_id = 0

    def __call__(self, text, truncation=True, max_length=64):
        ids = [ord(c) % 1000 + 1000 for c in text][:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def pad(
        self,
        encoded_inputs,
        padding=True,
        max_length=None,  # noqa: ARG002 —— collator 会传，这里按 batch 最长补即可
        return_tensors="pt",
        **kwargs,  # noqa: ARG002
    ):
        # collator 传进来的可能是 list，也可能是 tensor，统一成 tensor 再补。
        ids = [
            x["input_ids"]
            if torch.is_tensor(x["input_ids"])
            else torch.tensor(x["input_ids"], dtype=torch.long)
            for x in encoded_inputs
        ]
        mask = [
            x["attention_mask"]
            if torch.is_tensor(x["attention_mask"])
            else torch.tensor(x["attention_mask"], dtype=torch.long)
            for x in encoded_inputs
        ]
        max_len = max(t.numel() for t in ids)
        out_ids = torch.full((len(ids), max_len), self.pad_token_id, dtype=torch.long)
        out_mask = torch.zeros((len(ids), max_len), dtype=torch.long)
        for i, (a, b) in enumerate(zip(ids, mask)):
            out_ids[i, : a.numel()] = a
            out_mask[i, : b.numel()] = b
        out = {"input_ids": out_ids, "attention_mask": out_mask}
        if "labels" in encoded_inputs[0]:
            out["labels"] = torch.tensor(
                [
                    x["labels"] if torch.is_tensor(x["labels"]) else x["labels"]
                    for x in encoded_inputs
                ],
                dtype=torch.long,
            )
        return out


class FakeDataset(Dataset):
    def __init__(self, n=N):
        base = ["world news report", "the market rose sharply", "sports team won"]
        self.texts = [base[i % 3] * (1 + i % 5) for i in range(n)]
        self.labels = [i % 4 for i in range(n)]
        self.tok = TrickTokenizer()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i])
        return {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(self.labels[i], dtype=torch.long),
        }


def main() -> None:
    device = train_device()
    print(f"device = {device}")

    torch.manual_seed(0)
    model = RandomInitClassifier().to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    ds = FakeDataset()
    dl = DataLoader(
        ds, batch_size=BATCH_SIZE, collate_fn=DataCollatorWithPadding(TrickTokenizer())
    )
    batch = next(iter(dl))
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    print("\n--- 输入 ---")
    print(
        f"input_ids      {tuple(input_ids.shape)} {input_ids.dtype} {input_ids.device}"
    )
    print(
        f"attention_mask {tuple(attention_mask.shape)} {attention_mask.dtype} {attention_mask.device}"
    )
    print(f"labels         {tuple(labels.shape)} {labels.dtype} {labels.device}")

    before = model.classifier.weight.detach().clone()

    optimizer.zero_grad()
    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()

    delta = (model.classifier.weight.detach() - before).abs().max().item()
    n_grad = (model.classifier.weight.grad != 0).sum().item()
    n_total = model.classifier.weight.numel()

    print("\n--- 训练一步 ---")
    print(f"logits         {tuple(logits.shape)}  (期望 [B, 4])")
    print(f"loss           {loss.item():.6f}  dim={loss.dim()}  (期望 0 维)")
    print(f"classifier.weight.grad 非零  {n_grad}/{n_total}")
    print(f"classifier.weight 前后最大差 {delta:.3e}")

    ok1 = logits.shape == (BATCH_SIZE, 4)
    ok2 = loss.dim() == 0
    ok3 = n_grad > 0
    ok4 = delta > 0

    # --- 反面验证 A：不 zero_grad，梯度会累加 ---
    optimizer.zero_grad()
    F.cross_entropy(
        model(input_ids=input_ids, attention_mask=attention_mask), labels
    ).backward()
    g1 = model.classifier.weight.grad.detach().clone()
    F.cross_entropy(
        model(input_ids=input_ids, attention_mask=attention_mask), labels
    ).backward()
    g2 = model.classifier.weight.grad.detach().clone()
    ratio = (g2.abs().sum() / g1.abs().sum()).item()
    okA = ratio > 1.5
    print(f"\n[反面] 连续两次 backward 不清零: |g2|/|g1| = {ratio:.3f}  (>1 即累加)")

    # --- 反面验证 B：train() 下 dropout 随机，eval() 下确定 ---
    model.train()
    with torch.no_grad():
        a1 = model(input_ids=input_ids, attention_mask=attention_mask)
        a2 = model(input_ids=input_ids, attention_mask=attention_mask)
    train_same = torch.equal(a1, a2)

    model.eval()
    with torch.no_grad():
        b1 = model(input_ids=input_ids, attention_mask=attention_mask)
        b2 = model(input_ids=input_ids, attention_mask=attention_mask)
    eval_same = torch.equal(b1, b2)

    okB = (not train_same) and eval_same
    print(
        f"[反面] train() 两次相同={train_same}（应 False）; eval() 两次相同={eval_same}（应 True）"
    )

    print()
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. logits.shape == [{BATCH_SIZE}, 4]")
    print(f"[{'PASS' if ok2 else 'FAIL'}] 2. loss 是 0 维")
    print(f"[{'PASS' if ok3 else 'FAIL'}] 3. 梯度非空")
    print(f"[{'PASS' if ok4 else 'FAIL'}] 4. 参数被 step 更新")
    print(f"[{'PASS' if okA else 'FAIL'}] A. 不清零 -> 梯度累加")
    print(f"[{'PASS' if okB else 'FAIL'}] B. train 随机 / eval 确定")

    all_ok = all([ok1, ok2, ok3, ok4, okA, okB])
    print(f"\nD4(offline) {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
