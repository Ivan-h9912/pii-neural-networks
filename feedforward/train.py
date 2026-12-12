import os
import sys
import torch
import torch.nn as nn

# Намираме главната папка на проекта, за да работят всички връзки правилно
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from feedforward.data_utils import prepare_dataloaders
from feedforward.model import MLP


def train_model(epochs=30, lr=0.001):
    torch.manual_seed(42)
    train_loader, val_loader, test_loader, _ = prepare_dataloaders(batch_size=32)

    model = MLP()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    for epoch in range(1, epochs + 1):
        # 1. Моделът се учи от обучаващите картинки
        model.train()
        total_train_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()              # Изчистваме старите изчисления
            predictions = model(images)        # Моделът прави предположение
            loss = loss_fn(predictions, labels)# Измерваме колко е сбъркал
            loss.backward()                    # Изчисляваме как да се поправи
            optimizer.step()                   # Учителят (Adam) поправя настройките
            total_train_loss += loss.item() * len(images)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

        # 2. Проверяваме как се справя върху картинките за проверка
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                predictions = model(images)
                loss = loss_fn(predictions, labels)
                total_val_loss += loss.item() * len(images)

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Епоха {epoch:02d}/{epochs} | Грешка при учене: {avg_train_loss:.4f} | Грешка при проверка: {avg_val_loss:.4f}")

    return model, test_loader, train_losses, val_losses


if __name__ == "__main__":
    train_model()