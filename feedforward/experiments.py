import os
import sys
import time
import pandas as pd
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


def run_all_experiments():
    configs = [
        {"layers": 1, "neurons": 64,  "lr": 0.001, "optimizer": "adam", "dropout": 0.0},
        {"layers": 2, "neurons": 128, "lr": 0.001, "optimizer": "adam", "dropout": 0.0},
        {"layers": 2, "neurons": 128, "lr": 0.001, "optimizer": "adam", "dropout": 0.2},
        {"layers": 3, "neurons": 128, "lr": 0.001, "optimizer": "adam", "dropout": 0.2},
        {"layers": 2, "neurons": 256, "lr": 0.0005, "optimizer": "adam", "dropout": 0.3},
        {"layers": 2, "neurons": 128, "lr": 0.01,  "optimizer": "sgd",  "dropout": 0.0},
    ]

    results = []
    for idx, cfg in enumerate(configs, start=1):
        temp_model = FlexibleMLP(layers=cfg["layers"], neurons=cfg["neurons"], dropout=cfg["dropout"])
        num_params = sum(p.numel() for p in temp_model.parameters())

        start_time = time.time()
        acc = run(
            layers=cfg["layers"],
            neurons=cfg["neurons"],
            lr=cfg["lr"],
            optimizer=cfg["optimizer"],
            dropout=cfg["dropout"],
        )
        elapsed = round(time.time() - start_time, 2)

        print(f"Опит {idx}: слоеве={cfg['layers']}, неврони={cfg['neurons']}, lr={cfg['lr']}, "
              f"оптимизатор={cfg['optimizer']}, dropout={cfg['dropout']} -> Точност: {acc}% ({elapsed} сек.)")

        results.append({
            "experiment": idx,
            "layers": cfg["layers"],
            "neurons": cfg["neurons"],
            "lr": cfg["lr"],
            "optimizer": cfg["optimizer"],
            "dropout": cfg["dropout"],
            "accuracy": acc,
            "train_time_sec": elapsed,
            "params": num_params,
        })

    csv_path = os.path.join(ROOT_DIR, "results", "ff_experiments.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print("\nВсички резултати са запазени в: results/ff_experiments.csv")


if __name__ == "__main__":
    run_all_experiments()