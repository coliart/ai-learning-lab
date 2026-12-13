"""T3: scaled dot-product attention + causal mask，从头手写并与 PyTorch 对齐。

对应 Next-Plan §3.1。这里先做最小闭环（不含多头），验收标准：
1. 与 F.scaled_dot_product_attention 数值一致；
2. 篡改未来位置的值，第 t 个位置的输出不变（因果性）。
"""

import math

import _utf8  # noqa: F401
import torch
import torch.nn.functional as F


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              causal: bool) -> torch.Tensor:
    """q,k,v: [B, T, D] -> [B, T, D]"""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)   # [B, T, T]
    if causal:
        T = q.size(-2)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)              # 每个 query 行归一化
    return weights @ v


def main() -> None:
    torch.manual_seed(0)
    B, T, D = 2, 4, 8
    q, k, v = (torch.randn(B, T, D, dtype=torch.float64) for _ in range(3))

    mine = attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print(f"[1] 手写 vs F.scaled_dot_product_attention 最大误差 = "
          f"{(mine - ref).abs().max().item():.3e}")
    assert torch.allclose(mine, ref, atol=1e-10)

    # 4x4 mask 的样子：第一行只有 a11 非零
    T2 = 4
    mask = torch.triu(torch.ones(T2, T2, dtype=torch.bool), diagonal=1)
    s = torch.randn(T2, T2, dtype=torch.float64)
    a = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
    print(f"[2] 4x4 注意力权重（行 = query）：\n{a.round(decimals=3)}")
    assert torch.allclose(a[0, 1:], torch.zeros(T2 - 1, dtype=torch.float64))
    assert torch.allclose(a.sum(dim=-1), torch.ones(T2, dtype=torch.float64))

    # ---- 因果性测试：改未来位置不应影响过去位置的输出 ----
    v_flipped = v.clone()
    v_flipped[:, -1, :] = 999.0           # 篡改最后一个位置
    mine2 = attention(q, k, v_flipped, causal=True)
    same_prefix = torch.allclose(mine[:, :-1], mine2[:, :-1])
    changed_last = not torch.allclose(mine[:, -1], mine2[:, -1])
    print(f"[3] 篡改 t=T 的 value：前 T-1 个位置输出不变 = {same_prefix}，"
          f"最后一个位置改变 = {changed_last}")
    assert same_prefix and changed_last

    # 不加 mask 时，同一篡改会污染所有位置 —— 这就是"泄露未来"
    nocausal = attention(q, k, v_flipped, causal=False)
    base = attention(q, k, v, causal=False)
    print(f"[4] 去掉 mask 后，篡改最后一个 value 影响 t=0 的输出 = "
          f"{not torch.allclose(nocausal[:, 0], base[:, 0])}")
    assert not torch.allclose(nocausal[:, 0], base[:, 0])

    print("\nT3 PASS")


if __name__ == "__main__":
    main()

