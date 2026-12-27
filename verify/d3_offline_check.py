"""D3 离线验收：不下载预训练权重，用 AutoModel.from_config 建同架构模型。

验证 AGNewsClassifier 的全部**结构**逻辑（shape、子模块注册、mask 生效、梯度可达），
权重是随机初始化的 —— 所以不验证"分类是否准确"，只验证"管线是否接对"。

若需验证真实权重下的行为，在联网机器上跑 verify/d3_agnews_model.py。
"""

import sys

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

sys.path.insert(0, "demo01-basic-classifier/src")


class AGNewsClassifierRandomInit(nn.Module):
    """与 agnews_model.AGNewsClassifier 结构完全一致，只把 from_pretrained 换成 from_config。

    这样无需下载 268 MB 权重即可验证结构。
    """

    def __init__(
        self, encoder_name: str = "distilbert-base-uncased", num_labels: int = 4
    ):
        super().__init__()
        cfg = AutoConfig.from_pretrained(encoder_name)
        self.encoder = AutoModel.from_config(cfg)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        return self.classifier(cls)


MODEL = "distilbert-base-uncased"
B, LMAX = 4, 12


def fake_batch(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    lengths = [7, 12, 5, 11]
    ids = torch.zeros(B, LMAX, dtype=torch.long)
    mask = torch.zeros(B, LMAX, dtype=torch.long)
    for i, n in enumerate(lengths):
        tok = torch.randint(1000, 3000, (n,), generator=g)
        tok[0], tok[-1] = 101, 102
        ids[i, :n] = tok
        mask[i, :n] = 1
    return {"input_ids": ids, "attention_mask": mask}


def main() -> None:
    torch.manual_seed(0)
    model = AGNewsClassifierRandomInit(MODEL, num_labels=4).eval()
    batch = fake_batch()
    results: list[tuple[str, bool]] = []

    with torch.no_grad():
        logits = model(**batch)

    ok1 = logits.shape == torch.Size([B, 4])
    results.append(("1", ok1))
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. logits.shape = {tuple(logits.shape)}")

    torch.manual_seed(0)
    model8 = AGNewsClassifierRandomInit(MODEL, num_labels=8).eval()
    with torch.no_grad():
        logits8 = model8(**batch)
    w8 = model8.classifier.weight.shape
    ok2 = logits8.shape == torch.Size([B, 8]) and w8 == torch.Size([8, 768])
    results.append(("2", ok2))
    print(
        f"[{'PASS' if ok2 else 'FAIL'}] 2. num_labels=8 -> logits.shape = {tuple(logits8.shape)}"
        f"，classifier.weight = {tuple(w8)}"
    )

    # 用全 1 mask（= 把 padding 也当真实 token）对比真实 mask
    all_ones = dict(batch, attention_mask=torch.ones_like(batch["attention_mask"]))
    with torch.no_grad():
        logits_allones = model(**all_ones)
    diff = (logits - logits_allones).abs().max().item()
    ok3 = not torch.allclose(logits, logits_allones, atol=1e-6)
    results.append(("3", ok3))
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3. 把 attention_mask 全设 1（padding 当真实 token）后"
        f" logits 最大变化 = {diff:.6f}（有变化 = mask 确实影响了编码器的注意力）"
    )

    names = {n for n, _ in model.named_modules()}
    w = model.classifier.weight
    b = model.classifier.bias
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_cls = sum(p.numel() for p in model.classifier.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    ok4 = (
        "encoder" in names
        and "classifier" in names
        and w.shape == torch.Size([4, 768])
        and b.shape == torch.Size([4])
        and n_all == n_enc + n_cls
    )
    results.append(("4", ok4))
    print(
        f"[{'PASS' if ok4 else 'FAIL'}] 4. classifier.weight={tuple(w.shape)} bias={tuple(b.shape)}；"
        f"参数 encoder={n_enc:,} classifier={n_cls:,} 合计={n_all:,}"
    )
    print("        （distilbert-base 官方权重约 66M，此处应接近）")

    model.train()
    out = model(**batch)
    loss = nn.functional.cross_entropy(out, torch.tensor([0, 1, 2, 3]))
    model.zero_grad()
    loss.backward()
    g_cls = model.classifier.weight.grad
    g_enc = model.encoder.embeddings.word_embeddings.weight.grad
    ok5 = (
        loss.dim() == 0
        and g_cls is not None
        and torch.count_nonzero(g_cls).item() > 0
        and g_enc is not None
        and torch.count_nonzero(g_enc).item() > 0
    )
    results.append(("5", ok5))
    print(
        f"[{'PASS' if ok5 else 'FAIL'}] 5. loss={loss.item():.4f}（dim={loss.dim()}）；"
        f"classifier.weight.grad 非零 {torch.count_nonzero(g_cls).item()}/{g_cls.numel()}；"
        f"encoder 词嵌入 grad 非零 {torch.count_nonzero(g_enc).item():,}"
    )

    # 额外：从架构层面确认 attention_mask 真的进入了注意力计算
    # 做法：开 output_attentions，看 pad 位置对应的注意力权重是否被置零。
    # （不比较输出数值 —— 随机权重的模型没有语义，比数值无意义。）
    enc = model.encoder
    ids_pad = torch.tensor([[101, 7592, 2088, 102, 0, 0, 0, 0, 0]])
    m_real = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 0]])
    m_all = torch.ones_like(m_real)
    with torch.no_grad():
        att_real = enc(
            input_ids=ids_pad, attention_mask=m_real, output_attentions=True
        ).attentions[-1]
        att_all = enc(
            input_ids=ids_pad, attention_mask=m_all, output_attentions=True
        ).attentions[-1]
    # att shape: [B, heads, L, L]；最后一维是「被关注的位置」
    # 用真实 mask 时，指向 pad 位置（index 4..8）的注意力应全为 0
    pad_cols_real = att_real[0, :, :, 4:].abs().max().item()
    pad_cols_all = att_all[0, :, :, 4:].abs().max().item()
    ok6 = pad_cols_real < 1e-6 and pad_cols_all > 0
    results.append(("6", ok6))
    print(
        f"[{'PASS' if ok6 else 'FAIL'}] 6. 最后一层注意力里「指向 pad 位置」的最大值 —"
        f" 真实 mask = {pad_cols_real:.2e}（应为 0），全 1 mask = {pad_cols_all:.4f}（非 0）"
    )

    all_ok = all(ok for _, ok in results)
    print(f"\nD3(offline) {'PASS' if all_ok else 'FAIL'}")
    print("注意：权重为随机初始化，本脚本只验证结构，不验证精度。")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
