"""T1 子示例 01：view / reshape / contiguous。

对应 T1（t1_shapes.py）的练习：同一个 shape，为什么 stride 不同，为什么 view 会失败。

核心结论：
1. h[:, 0] 是 view —— shape 从 (2,5,8) 变成 (2,8)，但多个维度被跳过，
   所以 stride 是 (40,1) 而不是 (8,1)，is_contiguous() 为 False。
2. 元素个数 16，但底层 storage 是 80 —— tensor 只是 storage 的一个窗口。
3. reshape 在不能 view 时会悄悄复制（data_ptr 变化）；view 直接报错。

运行：uv run python verify/t1_shapes_ex_01.py
"""

import torch


def main() -> None:
    # 注意：arange 的元素个数必须是 shape 各维之积。
    # 2 * 5 * 8 = 80，所以这里必须是 arange(80)，不是 arange(40)。
    h = torch.arange(80, dtype=torch.float32).reshape(2, 5, 8)

    print(f"h.shape    = {tuple(h.shape)}  h.stride = {h.stride()}")
    print(f"cls.shape  = {tuple(h[:, 0].shape)}")

    cls = h[:, 0]
    print(f"cls.stride = {cls.stride()}")
    print(f"is_contiguous = {cls.is_contiguous()}")
    print(f"cls[1, 7]  = {cls[1, 7].item()}")
    print(f"numel      = {cls.numel()}")
    print(f"storage 元素数 = {cls.untyped_storage().size() // cls.element_size()}")

    # --- 第 1 组：view 是零拷贝，且在不可能时直接报错 ---
    assert tuple(cls.shape) == (2, 8), cls.shape
    assert cls.stride() == (40, 1), cls.stride()
    assert cls.is_contiguous() is False

    # 手算：[1, 7] -> 1*40 + 0*8 + 7*1 = 47
    assert cls[1, 7].item() == 47.0, cls[1, 7].item()
    assert cls.storage_offset() == 0

    # --- 第 2 组：所见 != 所存 ---
    assert cls.numel() == 16
    assert cls.untyped_storage().size() // cls.element_size() == 80

    # --- 第 3 组：contiguous() 真正分配新内存 ---
    c = cls.contiguous()
    print(f"contig.stride = {c.stride()}  ptr 变化 = {c.data_ptr() != cls.data_ptr()}")
    assert c.is_contiguous() is True
    assert c.stride() == (8, 1), c.stride()
    assert c.data_ptr() != cls.data_ptr()
    assert torch.equal(c, cls)

    # --- 第 4 组：view 失败 / reshape 悄悄复制 ---
    try:
        cls.view(16)
        raise AssertionError("view(16) 本应失败：cls 不连续")
    except RuntimeError as exc:
        print(f"view(16) 失败，符合预期：{str(exc)[:60]}...")

    r = cls.reshape(16)
    print(f"reshape(16).shape = {tuple(r.shape)}  ptr 变化 = {r.data_ptr() != cls.data_ptr()}")
    assert tuple(r.shape) == (16,)
    assert r.data_ptr() != cls.data_ptr()

    print("T1-EX01 PASS")


if __name__ == "__main__":
    main()
