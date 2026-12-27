"""D3 验收：AGNewsClassifier 的 shape、参数注册、attention_mask 生效、梯度可达。

离线可跑：只用本地已缓存的 distilbert-base-uncased 配置与权重。
若权重未缓存，第一次运行需联网下载约 268 MB。

验收项：
1. logits.shape == [B, num_labels]
2. num_labels=8 时输出 [B, 8]（证明参数被用上，而非硬编码 4）
3. 丢弃 attention_mask 后输出改变（证明 mask 确实传进了编码器）
4. encoder 与 classifier 都是注册子模块，且 classifier.weight.shape == (4, H)
5. 能 backward，且 encoder 与 classifier 都拿到梯度
"""

import sys

import torch

sys.path.insert(0, "demo01-basic-classifier/src")

from agnews_model import AGNewsClassifier  # noqa: E402

MODEL = "distilbert-base-uncased"
B, LMAX = 4, 12


def fake_batch(seed: int = 0) -> dict[str, torch.Tensor]:
    """构造一个含 padding 的假 batch（vocab 30522，pad id 为 0）。"""
    g = torch.Generator().manual_seed(seed)
    lengths = [7, 12, 5, 11]
    ids = torch.zeros(B, LMAX, dtype=torch.long)
    mask = torch.zeros(B, LMAX, dtype=torch.long)
    for i, n in enumerate(lengths):
        tok = torch.randint(1000, 3000, (n,), generator=g)
        tok[0], tok[-1] = 101, 102  # [CLS] ... [SEP]
        ids[i, :n] = tok
        mask[i, :n] = 1
    return {"input_ids": ids, "attention_mask": mask}


def main() -> None:
    print(f"加载 {MODEL}（首次运行需下载约 268 MB）...")
    try:
        model = AGNewsClassifier(MODEL, num_labels=4).eval()
    except Exception as exc:  # noqa: BLE001
        print(f"\n[FAIL] 无法加载 {MODEL} 权重：{type(exc).__name__}: {exc}")
        print("可能原因：网络不通 / 代理未放行 / 无本地缓存。")
        print("若只想验证结构，请改用 verify/d3_offline_check.py（无需下载权重）。")
        sys.exit(1)
    batch = fake_batch()
    results: list[tuple[str, bool]] = []

    with torch.no_grad():
        logits = model(**batch)

    # --- 1 ---
    ok1 = logits.shape == torch.Size([B, 4])
    results.append(("1. logits == [B, 4]", ok1))
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. logits.shape = {tuple(logits.shape)}")

    # --- 2 ---
    model8 = AGNewsClassifier(MODEL, num_labels=8).eval()
    with torch.no_grad():
        logits8 = model8(**batch)
    ok2 = logits8.shape == torch.Size([B, 8])
    results.append(("2. num_labels=8 生效", ok2))
    print(
        f"[{'PASS' if ok2 else 'FAIL'}] 2. num_labels=8 -> logits.shape = "
        f"{tuple(logits8.shape)}，classifier.weight = {tuple(model8.classifier.weight.shape)}"
    )

    # --- 3 --- attention_mask 影响注意力：全 1 mask（把 padding 当真实 token）对比真实 mask
    all_ones = dict(batch, attention_mask=torch.ones_like(batch["attention_mask"]))
    with torch.no_grad():
        logits_allones = model(**all_ones)
    diff = (logits - logits_allones).abs().max().item()
    ok3 = not torch.allclose(logits, logits_allones, atol=1e-6)
    results.append(("3. attention_mask 生效", ok3))
    print(
        f"[{'PASS' if ok3 else 'FAIL'}] 3. attention_mask 全设 1 后 logits 最大变化 = {diff:.6f}"
        f"（有变化说明 mask 确实影响了编码器的注意力）"
    )

    # --- 3b --- 架构层硬证据：真实 mask 下，指向 pad 位置的注意力必须为 0
    ids_pad = torch.tensor([[101, 7592, 2088, 102, 0, 0, 0, 0, 0]])
    m_real = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0, 0]])
    m_all = torch.ones_like(m_real)
    with torch.no_grad():
        att_real = model.encoder(
            input_ids=ids_pad, attention_mask=m_real, output_attentions=True
        ).attentions[-1]
        att_all = model.encoder(
            input_ids=ids_pad, attention_mask=m_all, output_attentions=True
        ).attentions[-1]
    pad_real = att_real[0, :, :, 4:].abs().max().item()
    pad_all = att_all[0, :, :, 4:].abs().max().item()
    ok3b = pad_real < 1e-6 and pad_all > 0
    results.append(("3b. pad 位置注意力被屏蔽", ok3b))
    print(
        f"[{'PASS' if ok3b else 'FAIL'}] 3b. 指向 pad 位置的注意力最大值 —"
        f" 真实 mask = {pad_real:.2e}（应为 0），全 1 mask = {pad_all:.4f}（非 0）"
    )

    # --- 4 --- 子模块注册 + 权重形状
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
    results.append(("4. 子模块注册 / 权重形状", ok4))
    print(
        f"[{'PASS' if ok4 else 'FAIL'}] 4. classifier.weight={tuple(w.shape)} bias={tuple(b.shape)}"
        f"；参数 encoder={n_enc:,} classifier={n_cls:,} 合计={n_all:,}"
    )

    # --- 5 --- 梯度可达 encoder 与 classifier
    model.train()
    out = model(**batch)
    loss = torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 2, 3]))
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
    results.append(("5. 梯度可达", ok5))
    print(
        f"[{'PASS' if ok5 else 'FAIL'}] 5. loss={loss.item():.4f}（0 维）；"
        f"classifier.weight.grad 非零元 = {torch.count_nonzero(g_cls).item()}/{g_cls.numel()}；"
        f"encoder embedding grad 非零元 = {torch.count_nonzero(g_enc).item():,}"
    )

    all_ok = all(ok for _, ok in results)
    print(f"\nD3 {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
