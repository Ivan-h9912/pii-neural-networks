import os
import sys
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from common.plots import plot_loss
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
        model.train()
        total_train_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            predictions = model(images)
            loss = loss_fn(predictions, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(images)

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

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

    # Финален изпит върху непознатите картинки
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            guessed_digits = torch.argmax(outputs, dim=1)
            correct += (guessed_digits == labels).sum().item()
            total += len(labels)

    accuracy = (correct / total) * 100
    print(f"\nТочност на изпита: {accuracy:.2f}% ({correct} от {total} познати картинки)")

    # Чертаем графиката в главната папка results/
    loss_plot_path = os.path.join(ROOT_DIR, "results", "ff_loss.png")
    plot_loss(train_losses, val_losses, loss_plot_path)
    print("Графиката е запазена в: results/ff_loss.png")

    return model, accuracy


if __name__ == "__main__":
    train_model()