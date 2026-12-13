from dataclasses import dataclass


@dataclass
class TrainingConfig:
    batch_size: int = 2
    learning_rate: float = 0.1
    epochs: int = 50

