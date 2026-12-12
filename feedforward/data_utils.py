import os
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def get_digits_data():
    digits = load_digits()
    return digits.data, digits.target, digits.images


def save_digit_examples(save_path="results/digits_examples.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    _, y, images = get_digits_data()

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for digit in range(10):
        row = digit // 5
        col = digit % 5
        idx = list(y).index(digit)
        axes[row, col].imshow(images[idx], cmap="gray_r")
        axes[row, col].set_title(f"Цифра: {digit}")
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def prepare_dataloaders(batch_size=32):
    X, y, _ = get_digits_data()

    # 1. Отделяме 70% за учене и 30% за проверка и изпит
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    # 2. Делим останалите 30% наполовина: 15% за проверка и 15% за изпит
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    # 3. Уеднаквяваме мащаба на числата (нормализиране)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # 4. Подготвяме данните за библиотеката PyTorch
    train_data = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_data = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    test_data = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))

    # 5. Групираме ги на порции по 32 картинки
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    sizes = (X_train.shape, X_val.shape, X_test.shape)
    return train_loader, val_loader, test_loader, sizes


if __name__ == "__main__":
    _, _, _, sizes = prepare_dataloaders()
    print("Картинки за учене (70%):", sizes[0])
    print("Картинки за проверка (15%):", sizes[1])
    print("Картинки за изпит (15%):", sizes[2])