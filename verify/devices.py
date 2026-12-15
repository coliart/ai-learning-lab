"""设备选择：两套用途，不要混用。

1. numerics() -- 数值验证用（t1~t6、以后的梯度对照）。
   固定 CPU + float64。原因：实测 MPS 不支持 float64（TypeError），
   而数值对照需要 1e-15 级别的精度；float32 只能给到约 1e-7，
   会把"实现正确"误判成"错"。

2. train_device() -- 训练用（Demo01 正规版起）。
   有 MPS 就用 MPS，否则 CPU。注意：nn.Module 的参数默认在 CPU，
   模型和数据都必须显式 .to(...)，否则会 device 不匹配报错。
"""

import torch


def has_mps() -> bool:
    return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


def numerics() -> torch.device:
    """数值验证设备：永远 CPU。精度由调用方指定为 float64。"""
    return torch.device("cpu")


def train_device() -> torch.device:
    """训练设备：有 MPS 用 MPS，否则 CPU。"""
    return torch.device("mps") if has_mps() else torch.device("cpu")


def train_dtype(device: torch.device) -> torch.dtype:
    """训练精度：MPS 上必须 float32（float64 不可用）；CPU 上同样用 float32。"""
    return torch.float32


if __name__ == "__main__":
    print(f"numerics()     = {numerics()}  (dtype=float64)")
    print(f"train_device() = {train_device()} (dtype={train_dtype(train_device())})")
    print(f"has_mps()      = {has_mps()}")
