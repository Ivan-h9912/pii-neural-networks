import os
import sys
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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

    # Събираме всички отговори от изпита
    model.eval()
    all_guesses = []
    all_true = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            guessed_digits = torch.argmax(outputs, dim=1)
            all_guesses.extend(guessed_digits.tolist())
            all_true.extend(labels.tolist())

    correct = sum(g == t for g, t in zip(all_guesses, all_true))
    total = len(all_true)
    accuracy = (correct / total) * 100
    print(f"\nТочност на изпита: {accuracy:.2f}% ({correct} от {total} познати картинки)")

    # 1. Запазваме графиката на загубата
    loss_plot_path = os.path.join(ROOT_DIR, "results", "ff_loss.png")
    plot_loss(train_losses, val_losses, loss_plot_path)

    # 2. Запазваме матрицата на объркванията
    cm_path = os.path.join(ROOT_DIR, "results", "ff_confusion.png")
    cm = confusion_matrix(all_true, all_guesses)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Матрица на объркванията (MLP)")
    plt.xlabel("Какво е познал моделът")
    plt.ylabel("Коя е истинската цифра")
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()
    print("Матрицата на объркванията е запазена в: results/ff_confusion.png")

    return model, accuracy


if __name__ == "__main__":
    train_model()