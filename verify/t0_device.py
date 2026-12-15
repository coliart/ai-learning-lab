"""T0：报告本机 torch 的真实设备情况。

为什么第一个跑它：后续所有数值结论都必须注明"在哪个设备上"，
而 `mps.is_available()` 为 True 不代表默认就在用 GPU。
"""

import platform
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from devices import has_mps, numerics, train_device  # noqa: E402


def report() -> None:
    print(f"platform      = {platform.platform()}")
    print(f"python        = {platform.python_version()}")
    print(f"torch         = {torch.__version__}")

    if hasattr(torch, "get_default_device"):
        print(f"default_device= {torch.get_default_device()}")
    else:
        print("default_device= (需要 torch>=2.5；否则默认就是 cpu)")

    if hasattr(torch.backends, "mps"):
        print(f"mps.built     = {torch.backends.mps.is_built()}")
        print(f"mps.available = {torch.backends.mps.is_available()}")

    if hasattr(torch, "cuda"):
        print(f"cuda.available= {torch.cuda.is_available()}")

    # 关键证据：不写 device 时会落在哪
    x = torch.zeros(1)
    print(f"torch.zeros(1).device = {x.device}")

    print(f"numerics()     = {numerics()}  (数值验证：固定 CPU + float64)")
    print(f"train_device() = {train_device()}  (训练：有 MPS 用 MPS)")
    print(f"has_mps()      = {has_mps()}")

    # 能不能真的算，而不只是"可用"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            a = torch.randn(2, 3, device="mps")
            b = a @ torch.randn(3, 4, device="mps")
            print(f"mps matmul ok = True, result.device = {b.device}, dtype = {b.dtype}")
        except Exception as exc:  # noqa: BLE001
            print(f"mps matmul ok = False ({type(exc).__name__}: {exc})")

        # float64 在 MPS 上通常不支持，这里记录实际行为而非断言
        try:
            torch.zeros(3, dtype=torch.float64, device="mps")
            print("mps float64   = supported")
        except Exception as exc:  # noqa: BLE001
            print(f"mps float64   = NOT supported ({type(exc).__name__})")


if __name__ == "__main__":
    report()
