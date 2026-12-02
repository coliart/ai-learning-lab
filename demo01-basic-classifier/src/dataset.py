from torch import Tensor
from torch.utils.data import Dataset
import torch


class MyDataset(Dataset):

    def __init__(self) -> None:
        self.samples = [
            (torch.tensor([0.1, 0.2]), torch.tensor(0)),
            (torch.tensor([0.2, 0.8]), torch.tensor(1)),
            (torch.tensor([0.8, 0.3]), torch.tensor(1)),
            (torch.tensor([0.9, 0.1]), torch.tensor(0)),
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        print(f"Loading sample {index}")
        return self.samples[index]