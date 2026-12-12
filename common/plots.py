import os
import matplotlib.pyplot as plt


def plot_loss(train, val, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    epochs = range(1, len(train) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train, label="Обучение (Train)", marker="o")
    plt.plot(epochs, val, label="Валидация (Validation)", marker="s")
    plt.title("Промяна на грешката по епохи")
    plt.xlabel("Епоха")
    plt.ylabel("Загуба (Loss)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


if __name__ == "__main__":
    test_train = [1.20, 0.85, 0.55, 0.35, 0.22]
    test_val = [1.25, 0.90, 0.65, 0.48, 0.40]
    plot_loss(test_train, test_val, "results/test_loss.png")
    print("Тестовата графика е запазена успешно.")