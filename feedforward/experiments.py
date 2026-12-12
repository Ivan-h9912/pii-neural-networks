import os
import sys
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from feedforward.data_utils import prepare_dataloaders


class FlexibleMLP(nn.Module):
    def __init__(self, layers=2, neurons=128, dropout=0.0):
        super().__init__()
        parts = []
        in_size = 64

        for _ in range(layers):
            parts.append(nn.Linear(in_size, neurons))
            parts.append(nn.ReLU())
            if dropout > 0:
                parts.append(nn.Dropout(dropout))
            in_size = neurons

        parts.append(nn.Linear(in_size, 10))
        self.network = nn.Sequential(*parts)

    def forward(self, x):
        return self.network(x)


def run(layers=2, neurons=128, lr=0.001, optimizer="adam", dropout=0.0, epochs=30):
    torch.manual_seed(42)
    train_loader, _, test_loader, _ = prepare_dataloaders(batch_size=32)

    model = FlexibleMLP(layers=layers, neurons=neurons, dropout=dropout)
    loss_fn = nn.CrossEntropyLoss()

    if optimizer.lower() == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer.lower() == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError("Оптимизаторът трябва да е 'adam' или 'sgd'")

    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            opt.zero_grad()
            predictions = model(images)
            loss = loss_fn(predictions, labels)
            loss.backward()
            opt.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            guessed = torch.argmax(outputs, dim=1)
            correct += (guessed == labels).sum().item()
            total += len(labels)

    accuracy = round((correct / total) * 100, 2)
    return accuracy


if __name__ == "__main__":
    acc = run(layers=2, neurons=128, lr=0.001, optimizer="adam", dropout=0.0)
    print(f"Точност от единичен опит: {acc}%")