"""T5: Residual 的 ∂(x+F(x))/∂x = I + ∂F/∂x 以及"深层网络梯度不消失"。

对应 Next-Plan §1.2。
1. 公式直接检验：F 为线性映射时，Residual 的 Jacobian 应为 I + W。
2. 数值实验：20 层 MLP，有/无 residual，比较第 1 层梯度的范数。
"""

import _utf8  # noqa: F401
import torch
from torch import nn


def jacobian_check() -> None:
    d = 4
    W = torch.randn(d, d, dtype=torch.float64) * 0.5

    def residual(v: torch.Tensor) -> torch.Tensor:
        return v + v @ W.T

    x = torch.randn(d, dtype=torch.float64)
    J = torch.zeros(d, d, dtype=torch.float64)
    eps = 1e-6
    for j in range(d):
        e = torch.zeros(d, dtype=torch.float64)
        e[j] = eps
        J[:, j] = (residual(x + e) - residual(x - e)) / (2 * eps)
    print(f"[1] ||J - (I + W)||_max = {(J - (torch.eye(d) + W)).abs().max().item():.3e}")
    assert torch.allclose(J, torch.eye(d, dtype=torch.float64) + W, atol=1e-6)


class MLP(nn.Module):
    def __init__(self, depth: int, dim: int, scale: float, residual: bool) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(depth))
        for layer in self.layers:
            with torch.no_grad():
                layer.weight.mul_(scale)
                layer.bias.mul_(scale)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            out = torch.relu(layer(h))
            h = h + out if self.residual else out
        return h


def grad_norm(depth: int, scale: float, residual: bool) -> float:
    torch.manual_seed(0)
    net = MLP(depth, 16, scale, residual)
    x = torch.randn(8, 16)
    target = torch.randn(8, 16)
    loss = ((net(x) - target) ** 2).mean()
    loss.backward()
    return net.layers[0].weight.grad.norm().item()


def main() -> None:
    jacobian_check()

    print("\n[2] 20 层 MLP 第 1 层梯度范数（ReLU + Linear, dim=16）")
    print(f"{'scale':>6} | {'无 residual':>12} | {'有 residual':>12} | {'比值':>10}")
    results = {}
    for scale in (1.0, 0.5):
        g0 = grad_norm(20, scale, residual=False)
        g1 = grad_norm(20, scale, residual=True)
        results[scale] = (g0, g1)
        ratio = "inf" if g0 == 0 else f"{g1 / g0:.1f}x"
        print(f"{scale:>6} | {g0:>12.3e} | {g1:>12.3e} | {ratio:>10}")

    print("\n    ReLU 把负区梯度清零、Linear 每层缩放 0.5 → 纯链式相乘，"
          "梯度按层数指数衰减；\n    residual 每层多加一条恒等路径 (I)，"
          "梯度多了一条绕过 F 的直接通道。")
    g0, g1 = results[0.5]
    assert g1 >= g0

    print("\nT5 PASS")


if __name__ == "__main__":
    main()
