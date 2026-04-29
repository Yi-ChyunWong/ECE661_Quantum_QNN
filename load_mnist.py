from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from types import SimpleNamespace
import numpy as np

def load_mnist():
    mnist_data = fetch_openml('mnist_784', version=1, as_frame=False)
    x, y = mnist_data.data, mnist_data.target.astype(int)
    x = x / 255.0

    x_train, x_val, y_train, y_val = train_test_split(x, y, train_size=0.8, shuffle=False)
    x_train, x_test, y_train, y_test = train_test_split(x_train, y_train, train_size=0.875, shuffle=False)

    mnist = SimpleNamespace(
        train=(x_train, y_train),
        val=(x_val, y_val),
        test=(x_test, y_test)
    )

    return mnist

def load_mnist(classes):
    mnist_data = fetch_openml('mnist_784', version=1, as_frame=False)
    x, y = mnist_data.data, mnist_data.target.astype(int)
    x = x / 255.0

    x, y = x[np.isin(y, classes)], y[np.isin(y, classes)]

    x_train, x_val, y_train, y_val = train_test_split(x, y, train_size=0.8, shuffle=False)
    x_train, x_test, y_train, y_test = train_test_split(x_train, y_train, train_size=0.875, shuffle=False)

    mnist = SimpleNamespace(
        train=(x_train, y_train),
        val=(x_val, y_val),
        test=(x_test, y_test)
    )

    return mnist