"""T1: shape / stride / storage —— 一条 axis 走完 tensor 世界。

对应 Roadmap「阶段 2 · Tensor 的 shape、dtype、device、stride」。
目标：证明「shape 是各 axis 长度，stride 是沿该 axis 前进一步跳过的元素数，
size(axis) * stride(axis) 在内部维度上等于内层 footprint」，
从而解释为什么 transpose 不复制而 contiguous 复制。
"""

import _utf8  # noqa: F401
import torch


def report(name: str, t: torch.Tensor) -> None:
    print(f"\n[{name}] shape={tuple(t.shape)} strides={t.stride()} "
          f"is_contiguous={t.is_contiguous()} data_ptr={t.data_ptr()}")
    print(f"    size*stride (从内到外) = "
          f"{[s * st for s, st in zip(reversed(t.shape), reversed(t.stride()))]}")


def main() -> None:
    # 1) 一维：stride=1
    a = torch.arange(6)
    report("torch.arange(6)", a)
    assert a.stride() == (1,)

    # 2) 二维 row-major：最后一维连续
    b = a.reshape(2, 3)
    report("a.reshape(2, 3)", b)
    assert b.stride() == (3, 1)
    assert b.is_contiguous()

    # 3) reshape 可能是 view：共享 storage
    print(f"    b 与 a 共享 storage: {b.data_ptr() == a.data_ptr()}")
    assert b.data_ptr() == a.data_ptr()

    # 4) transpose 只改 stride，不搬数据
    bt = b.T
    report("b.T", bt)
    assert bt.data_ptr() == b.data_ptr()
    assert not bt.is_contiguous()
    assert bt.reshape(-1).data_ptr() != b.data_ptr(), ".reshape 在非连续时会产生 copy"

    # 5) contiguous 才复制
    btc = bt.contiguous()
    report("b.T.contiguous()", btc)
    assert btc.is_contiguous()
    assert btc.data_ptr() != bt.data_ptr()

    # 6) 三种「维度」不是一回事：shape / stride / storage
    v = torch.arange(12).reshape(3, 4)
    print("\n[练习] v = arange(12).reshape(3, 4)")
    print(f"  v.shape={tuple(v.shape)}  v.stride()={v.stride()}  "
          f"storage 元素数={v.untyped_storage().size() // v.element_size()}")
    print("  v[1, 0] 的 storage 偏移 = 1*stride(0) + 0*stride(1) =",
          1 * v.stride(0) + 0 * v.stride(1))
    assert v.storage_offset() + 1 * v.stride(0) == 4
    print("  => axis = 一个可以单独取长度的方向；它既不是 '层数' 也不是 '维度'")

    print("\nT1 PASS")


if __name__ == "__main__":
    main()

