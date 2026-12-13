"""T6: 从 L = -log p_y 推出 ∂L/∂z = p - onehot(y)，与 autograd/F.cross_entropy 对齐。

对应 Next-Plan §1.3，同时回答 Demo01 里「为什么 logits 直接进 loss」。
"""

import _utf8  # noqa: F401
import torch
import torch.nn.functional as F


def softmax(z: torch.Tensor) -> torch.Tensor:
    z = z - z.max(dim=-1, keepdim=True).values      # 数值稳定
    e = z.exp()
    return e / e.sum(dim=-1, keepdim=True)


def ce_loss_and_grad(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """手动计算的 ∂L/∂z，shape 与 z 相同。"""
    p = softmax(z)
    onehot = F.one_hot(y, num_classes=z.size(-1)).to(p.dtype)
    return (p - onehot) / z.size(0)                  # mean 归约 → 除以 batch


def main() -> None:
    torch.manual_seed(0)
    B, C = 4, 5
    z = torch.randn(B, C, dtype=torch.float64)
    y = torch.tensor([0, 2, 2, 4])

    # ---- 1. 前向：F.cross_entropy(logits) == -mean log softmax(logits)[y] ----
    p = softmax(z)
    manual_loss = -torch.log(p[torch.arange(B), y]).mean()
    ref_loss = F.cross_entropy(z, y)
    print(f"[1] 手动 -log p_y = {manual_loss.item():.10f}   F.cross_entropy = {ref_loss.item():.10f}")
    assert torch.allclose(manual_loss, ref_loss, atol=1e-12)

    # ---- 2. 反向：手推 p - onehot 与 autograd 对照 ----
    z1 = z.clone().requires_grad_(True)
    F.cross_entropy(z1, y).backward()
    manual_grad = ce_loss_and_grad(z, y)
    print(f"[2] ∂L/∂z 手推 vs autograd 最大误差 = {(manual_grad - z1.grad).abs().max().item():.3e}")
    assert torch.allclose(manual_grad, z1.grad, atol=1e-12)
    print(f"    样本 0: logits={z[0].round(decimals=3).tolist()}")
    print(f"            概率 ={p[0].round(decimals=3).tolist()}")
    print(f"            p - onehot = {(p[0] - F.one_hot(y[0], C).to(p.dtype)).round(decimals=3).tolist()}")

    # ---- 3. softmax+log 与 logits 直连数学等价；logits 直连更稳 ----
    z2 = z.clone().requires_grad_(True)
    p2 = torch.softmax(z2, dim=-1)
    (-torch.log(p2[torch.arange(B), y]).mean()).backward()
    print(f"[3] softmax+log 反传 vs logits 直连的梯度差 = {(z2.grad - z1.grad).abs().max().item():.3e}")
    assert torch.allclose(z2.grad, z1.grad, atol=1e-9)
    big = torch.tensor([[1000.0, 0.0]])
    print(f"    logits=[[1000,0]] 先 softmax 再用 -log 会得到 "
          f"{-torch.log(torch.softmax(big, -1)[0, 1]).item()}（溢出），"
          f"交叉熵 API 内部用 log_softmax: {F.cross_entropy(big, torch.tensor([1])).item():.1f}")

    # ---- 4. 梯度性质：预测正确且高置信 ≈ 0，预测错误时 ≈ p - onehot ----
    g_ok = ce_loss_and_grad(torch.tensor([[10.0, -10.0]]), torch.tensor([0]))
    g_bad = ce_loss_and_grad(torch.tensor([[-10.0, 10.0]]), torch.tensor([0]))
    print(f"[4] 正确且高置信 ∂L/∂z={[round(v, 4) for v in g_ok.flatten().tolist()]}  "
          f"错误时 ∂L/∂z={[round(v, 4) for v in g_bad.flatten().tolist()]}")
    assert g_ok.abs().max() < 0.01 and g_bad.abs().max() > 0.9

    # ---- 5. 复现你在 Demo01 遇到的报错 ----
    try:
        F.cross_entropy(torch.randn(2, 2), torch.tensor([[0], [1]]))
    except RuntimeError as e:
        print(f"[5] 复现 0D or 1D target tensor expected: {e}")
        assert "multi-target not supported" in str(e)

    print("\nT6 PASS")


if __name__ == "__main__":
    main()
