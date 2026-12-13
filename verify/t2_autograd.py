"""T2: requires_grad / grad_fn / .grad / leaf / 梯度累加。

对应审计 4.1 的第 2、3、4 条心智模型。用数值验证而不是复述。
"""

import _utf8  # noqa: F401
import torch
from torch import nn


def analytical_grad_x_multiply_c() -> torch.Tensor:
    """y = c * x，x=1，c=1 → dy/dx = c = 1。"""
    x = torch.tensor([1.0], requires_grad=True)
    c = torch.tensor([1.0], requires_grad=True)
    y = x * c
    y.backward()
    return x.grad, c.grad


def numerical_grad(fn, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    grad = torch.zeros_like(x)
    for i in range(x.numel()):
        e = torch.zeros_like(x)
        e.view(-1)[i] = eps
        grad.view(-1)[i] = ((fn(x + e) - fn(x - e)) / (2 * eps)).item()
    return grad


def main() -> None:
    torch.manual_seed(0)

    # ---- 1. 三个东西：requires_grad / grad_fn / .grad ----
    x = torch.tensor([2.0], requires_grad=True)
    z = x * 3            # 非 leaf：有 grad_fn，没有 .grad
    print(f"[1] x.requires_grad={x.requires_grad} x.is_leaf={x.is_leaf} x.grad={x.grad}")
    print(f"    z.grad_fn={z.grad_fn}  z.is_leaf={z.is_leaf}")
    assert x.grad is None and z.grad is None
    z.backward()
    print(f"    backward 之后 x.grad={x.grad}  z.is_leaf={z.is_leaf}（非 leaf 不会保存 .grad）")
    assert torch.allclose(x.grad, torch.tensor([3.0]))
    assert z.is_leaf is False

    # ---- 2. 为什么不需要"专门累加"：多路径自动求和 ----
    a = torch.tensor([2.0], requires_grad=True)
    out = (a * a) + (a * 2)   # d/da = 2a + 2 = 6
    out.backward()
    print(f"[2] d(a^2 + 2a)/da = {a.grad.item()}（期望 6）")
    assert torch.allclose(a.grad, torch.tensor([6.0]))

    # ---- 3. .grad 本身是累加的：两次 backward 等于 sum，不是覆盖 ----
    b = torch.tensor([1.0], requires_grad=True)
    (b * 3).backward()
    first = b.grad.item()
    (b * 5).backward()
    second = b.grad.item()
    print(f"[3] 第一次 backward 后 grad={first}，第二次后 grad={second}（= 3+5）")
    assert first == 3 and second == 8

    # 手动梯度累积的等价性：accumulate 两个 batch 再 step == 一个大 batch
    w1 = torch.tensor([1.0], requires_grad=True)
    w2 = torch.tensor([1.0], requires_grad=True)
    for xi in (2.0, 4.0):                 # 手动累积
        (w1 * xi).backward()
    w2.grad = None
    torch.sum(torch.tensor([2.0, 4.0]) * w2).backward()   # 一次大 batch
    print(f"[4] 累积 grad={w1.grad.item()} vs 大batch grad={w2.grad.item()}")
    assert torch.allclose(w1.grad, w2.grad)

    # ---- 4. 数值梯度对照：解析梯度是否可信 ----
    def f(v: torch.Tensor) -> torch.Tensor:
        return torch.sin(v).sum() + (v ** 3).sum()

    xv = torch.tensor([0.3, -1.2], dtype=torch.float64, requires_grad=True)
    f(xv).backward()
    num = numerical_grad(f, xv.detach())
    print(f"[5] 解析梯度={xv.grad.tolist()}")
    print(f"    数值梯度={num.tolist()}")
    assert torch.allclose(xv.grad, num, atol=1e-5)

    # ---- 5. backward() 与 optimizer.step() 是两个独立阶段 ----
    linear = nn.Linear(2, 1)
    before = linear.weight.detach().clone()
    logits = linear(torch.tensor([[1.0, 1.0]]))
    loss = logits.sum()
    loss.backward()
    after_backward = linear.weight.detach().clone()
    print(f"[6] backward 之后参数是否变化: {not torch.equal(before, after_backward)}")
    assert torch.equal(before, after_backward), "backward 只写 .grad，不改参数"

    opt = torch.optim.SGD(linear.parameters(), lr=0.1)
    opt.step()
    print(f"[7] step 之后参数是否变化: {not torch.equal(before, linear.weight.detach())}")
    assert not torch.equal(before, linear.weight.detach())
    opt.step()  # 没有 zero_grad：梯度依然在，会再更新一次
    print(f"    未 zero_grad 再 step 仍会更新: grad 还在 = {linear.weight.grad}")
    opt.zero_grad()
    print(f"    zero_grad 之后，参数对象的 grad 变为 None，而不是全 0: "
          f"{linear.weight.grad}")
    assert linear.weight.grad is None

    print("\nT2 PASS")


if __name__ == "__main__":
    main()

