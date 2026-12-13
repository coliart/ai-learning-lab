"""T4: LayerNorm —— 手写实现、逐元素对齐 nn.LayerNorm、独立推导并数值检验 ∂LN/∂x。

对应 Next-Plan §1.1。三件事必须分清：
  (a) 前向：归一化 + 仿射；
  (b) 反向：∂L/∂x = (γ ⊙ g - mean(γ ⊙ g) - x̂ * mean(γ ⊙ g ⊙ x̂)) / σ，
      其中 g = ∂L/∂y，mean 在同一归一化轴上（这里是最后一维）;
  (c) LN 不跨 batch：batch 内每个样本独立归一化。
"""

import _utf8  # noqa: F401  Windows 控制台编码
import torch
import torch.nn.functional as F


def my_layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
                  eps: float = 1e-5) -> torch.Tensor:
    mu = x.mean(dim=-1, keepdim=True)               # [..., 1]
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    x_hat = (x - mu) / torch.sqrt(var + eps)        # 标准化
    return gamma * x_hat + beta                     # 仿射


def layernorm_backward(g: torch.Tensor, x_hat: torch.Tensor, inv_std: torch.Tensor,
                       gamma: torch.Tensor) -> torch.Tensor:
    """独立实现的 ∂L/∂x，不使用 autograd。"""
    gg = gamma * g                                     # ∂L/∂x̂
    return inv_std * (gg
                      - gg.mean(dim=-1, keepdim=True)
                      - x_hat * (gg * x_hat).mean(dim=-1, keepdim=True))


def main() -> None:
    torch.manual_seed(0)
    B, T, C = 3, 5, 8
    x = torch.randn(B, T, C, dtype=torch.float64)
    gamma = torch.randn(C, dtype=torch.float64)
    beta = torch.randn(C, dtype=torch.float64)

    # ---- 1. 前向对齐 ----
    mine = my_layer_norm(x, gamma, beta)
    ref = F.layer_norm(x, (C,), gamma, beta, eps=1e-5)
    print(f"[1] 手写 LN vs F.layer_norm 最大误差 = {(mine - ref).abs().max().item():.3e}")
    assert torch.allclose(mine, ref, atol=1e-12)
    # 归一化后（仿射前）每个 (b,t) 的均值≈0、无偏方差≈1
    z = (x - x.mean(-1, keepdim=True)) / x.std(-1, unbiased=False, keepdim=True)
    print(f"    标准化部分：mean 最大绝对值={z.mean(-1).abs().max().item():.2e}  "
          f"var 最大偏差={((z ** 2).mean(-1) - 1).abs().max().item():.2e}")
    assert z.mean(-1).abs().max() < 1e-12

    # ---- 2. autograd 反传 ----
    xa = x.clone().requires_grad_(True)
    ga = gamma.clone().requires_grad_(True)
    ya = my_layer_norm(xa, ga, beta)
    weight = torch.randn_like(ya)                    # 任意上游梯度 G = ∂L/∂y
    (ya * weight).sum().backward()

    # ---- 3. 独立公式反传 ----
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    x_hat = (x - mu) / torch.sqrt(var + 1e-5)
    manual = layernorm_backward(weight, x_hat, 1.0 / torch.sqrt(var + 1e-5), gamma)
    print(f"[2] 独立推导 ∂L/∂x vs autograd 最大误差 = {(manual - xa.grad).abs().max().item():.3e}")
    assert torch.allclose(manual, xa.grad, atol=1e-10)

    manual_gamma = (weight * x_hat).sum(dim=(0, 1))   # ∂L/∂γ = Σ (g ⊙ x̂)
    print(f"[3] ∂L/∂γ 手推 vs autograd 最大误差 = "
          f"{(manual_gamma - ga.grad).abs().max().item():.3e}（∂L/∂β = Σg）")
    assert torch.allclose(manual_gamma, ga.grad, atol=1e-10)

    # ---- 4. ∂LN/∂x 不是对角：写一个 output 分量，整行输入都会影响它 ----
    eps = 1e-6
    row = x[0, 0].clone()
    cols = []
    for j in range(C):
        e = torch.zeros(C, dtype=torch.float64)
        e[j] = eps
        cols.append((my_layer_norm(row + e, gamma, beta)
                     - my_layer_norm(row - e, gamma, beta)) / (2 * eps))
    J = torch.stack(cols, dim=1)                    # [C_out, C_in]
    off = J - torch.diag(J.diagonal())
    print(f"[4] 单样本雅可比：对角 max={J.diagonal().abs().max().item():.3f}，"
          f"非对角 max={off.abs().max().item():.3f}")
    print("    => 非对角非零：LN 把整行绑定在一起，不是逐元素缩放")
    assert off.abs().max() > 1e-3

    # ---- 5. LN 不跨 batch；BatchNorm 跨 batch ----
    xb = x.clone()
    xb[0] = 100.0
    yb = F.layer_norm(xb, (C,), gamma, beta)
    print(f"[5] 改 batch[0] 后其余样本输出变化 = {not torch.allclose(yb[1:], ref[1:])}（False 表示互不影响）")
    assert torch.allclose(yb[1:], ref[1:])
    bn = torch.nn.BatchNorm1d(C, affine=False, dtype=torch.float64)
    flat, flat2 = x.reshape(-1, C), xb.reshape(-1, C)
    o1, o2 = bn(flat), bn(flat2)
    print(f"    对照 BatchNorm：改 batch[0] 后其他样本输出变化 = {not torch.allclose(o1[C:], o2[C:])}（True 表示互相耦合）")
    assert not torch.allclose(o1[C:], o2[C:])

    print("\nT4 PASS")


if __name__ == "__main__":
    main()
