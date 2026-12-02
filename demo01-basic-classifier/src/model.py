import torch
import torch.nn as nn


class MyModel(nn.Module):

    def __init__(self) -> None:
        super().__init__()

        self.linear = nn.Linear(
            in_features=2,
            out_features=2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)