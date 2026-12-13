import torch
from torch import nn


class MyModel(nn.Module):
    def __init__(self, in_features: int = 2, num_classes: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

