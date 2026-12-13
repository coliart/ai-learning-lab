import torch
from torch.utils.data import Dataset


class MyDataset(Dataset):
    """最小可运行数据集：4 个二维样本、2 个类别。

    样本 (x1, x2) 与标签的关系是 x1 > x2 时为类 0，否则为类 1（近似线性可分）。
    """

    def __init__(self) -> None:
        self.samples = [
            (torch.tensor([0.1, 0.2]), 0),
            (torch.tensor([0.2, 0.8]), 1),
            (torch.tensor([0.8, 0.3]), 0),
            (torch.tensor([0.9, 0.1]), 0),
            (torch.tensor([0.3, 0.9]), 1),
            (torch.tensor([0.1, 0.7]), 1),
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.samples[index]

