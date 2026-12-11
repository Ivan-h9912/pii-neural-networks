from sklearn.datasets import load_digits


def get_digits_data():
    digits = load_digits()
    X = digits.data      # Входни данни: 1797 картинки по 64 пиксела
    y = digits.target    # Верни отговори: цифрите от 0 до 9
    return X, y, digits.images


if __name__ == "__main__":
    X, y, _ = get_digits_data()
    print("Размер на данните:", X.shape)
    print("Брой класове:", len(set(y)))