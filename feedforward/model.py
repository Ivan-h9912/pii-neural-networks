import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Схема на мрежата: 64 входа -> 128 неврона -> 64 неврона -> 10 изхода
        self.network = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":
    model = MLP()
    # Подаваме 32 измислени картинки (всяка по 64 числа), за да проверим дали изходът работи
    fake_images = torch.randn(32, 64)
    result = model(fake_images)
    print("Размер на изхода:", result.shape)