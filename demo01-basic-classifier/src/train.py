from config import TrainingConfig
from dataset import MyDataset
from model import MyModel
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch.nn as nn


def main() -> None:
    config = TrainingConfig()

    dataset = MyDataset()

    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = MyModel()
    print("model:")
    print(model)

    criterion = nn.CrossEntropyLoss()

    for inputs, labels in dataloader:
        outputs = model(inputs)

        loss = criterion(outputs, labels)

        print("loss:", loss.item())

        loss.backward()

        print("\nweight.grad:")
        print(model.linear.weight.grad)

        print("\nbias.grad:")
        print(model.linear.bias.grad)

        print("\nmodel.parameters:")
        print(model.parameters())

        #break    

if __name__ == "__main__":
    main()