import json

import numpy as np
import pandas as pd
import sklearn.metrics
from matplotlib import pyplot as plt
from helper.helper_functions import train_test_split, mse, mae, r2


class LinearRegression:

    def __init__(self, n_iter=10000):
        self.n_iter = n_iter

    def fit(self, X, y, lr=0.1, batch_size=32):
        # prepare data
        X = self.add_bias(X)

        # init
        self.params = np.zeros(np.shape(X)[1])

        # fit data
        for _ in range(self.n_iter):
            # take random set of batch_size
            idx = np.random.choice(X.shape[0], batch_size)
            X_batch, y_batch = X[idx], y[idx]

            loss = y_batch - self.predict_(X_batch)
            d_params = np.dot(loss, X_batch) / X_batch.shape[1]
            self.params += lr * d_params

        return self

    def predict_(self, X):
        return np.dot(X, self.params)

    def add_bias(self, X):
        return np.insert(X, 0, 1, axis=1)

    def predict(self, X):
        return self.predict_(self.add_bias(X))

    def save_params(self):
        with open('parameters.json', 'w') as outfile:
            json.dump(self.params.tolist(), outfile, indent=4)


def main():
    # ------------- READ DATA ------------- #

    df = pd.read_csv('../data/vulkan_normalized.csv')

    features = ['year', 'pages', 'cover', 'publisher', 'categories', 'authors']
    target = 'price'

    # ------------ PARAMETERS ------------ #

    n_iter = 10000
    lr = 0.1
    batch_size = 64

    # ------------- EVALUATION ------------- #

    # Split data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=2024)

    X_train = train_df[features].values
    y_train = train_df[target].values

    X_test = test_df[features].values
    y_test = test_df[target].values

    # Train model
    model = LinearRegression(n_iter=n_iter)
    model.fit(X_train, y_train, lr=lr, batch_size=batch_size)

    # Predict
    y_pred = model.predict(X_test)

    print(f'MAE: {mae(y_test, y_pred):.2f} din')
    print(f'MSE: {mse(y_test, y_pred):.2f}')
    print(f'R2: {r2(y_test, y_pred):.2f}')

    # ------------- TRAIN MODEL ------------- #

    X = df[features].values
    y = df[target].values

    # Train model
    model = LinearRegression(n_iter=n_iter)
    model.fit(X, y, lr=lr, batch_size=batch_size)

    # Save parameters
    model.save_params()


if __name__ == "__main__":
    main()
