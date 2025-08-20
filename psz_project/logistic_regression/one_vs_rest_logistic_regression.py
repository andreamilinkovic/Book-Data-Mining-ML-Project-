import json
import numpy as np
import pandas as pd

from helper.helper_functions import train_test_split


class LogisticRegression:

    def __init__(self, n_iter=1000):
        self.n_iter = n_iter

    def fit(self, X, y, lr=0.01, batch_size=64):
        np.random.seed(2024)
        # prepare data
        X = self.add_bias(X)

        # init
        self.params = np.zeros([X.shape[1]])

        # fit data
        for _ in range(self.n_iter):
            # take random set of batch_size
            idx = np.random.choice(X.shape[0], batch_size)
            X_batch, y_batch = X[idx], y[idx]

            loss = y_batch - self.predict(X_batch)

            d_params = np.dot(np.transpose(X_batch), loss).T / X_batch.shape[1]
            self.params += lr * d_params

        return self

    def predict(self, X):
        h = self.softmax(np.dot(X, self.params.T))
        return np.where(h >= 0.5, 1, 0)

    def softmax(self, z):
        return 1 / (1 + np.exp(-z))

    def add_bias(self, X):
        return np.insert(X, 0, 1, axis=1)


class OneVsRest:
    def __init__(self, base_model):
        self.base_model = base_model
        self.models = []

    def fit(self, X, y, lr=0.0001, batch_size=32):
        self.classes = np.unique(y)
        self.models = []
        self.params = []
        for c in self.classes:
            model = self.base_model()
            y_binary = (y == c).astype(int)
            model.fit(X, y_binary)
            self.models.append(model)
            self.params.append(model.params.tolist())

    def predict(self, X):
        predictions = np.zeros((X.shape[0], len(self.classes)))
        for i, model in enumerate(self.models):
            predictions[:, i] = model.predict(X)
        return np.argmax(predictions, axis=1)

    def add_bias(self, X):
        return np.insert(X, 0, 1, axis=1)

    def add_bias_predict(self, X):
        return self.predict(self.add_bias(X))

    def accuracy(self, X, y):
        X = self.add_bias(X)
        y_predicted = self.predict(X)
        return np.mean(y_predicted == y)

    def save_params(self):
        with open('parameters_one_vs_rest.json', 'w') as outfile:
            json.dump(self.params, outfile, indent=4)


def main():
    # ------------ READ DATA ------------ #

    df = pd.read_csv('../data/vulkan_normalized.csv')

    features = ['year', 'pages', 'cover', 'publisher', 'categories', 'authors']
    target = 'price_class'

    bins = [0, 500, 1500, 3000, 5000, 10000, 15000, float('inf')]
    labels = ['<500', '500-1500', '1500-3000', '3000-5000', '5000-10000', '10000-15000', '>15000']

    df['price_class'] = pd.cut(df['price'], bins=bins, labels=labels)

    X = df[features].values
    y = df['price_class']

    class_mapping = {label: idx for idx, label in enumerate(labels)}
    y = y.map(class_mapping).values
    df['price_class'] = df['price_class'].map(class_mapping).values

    # ------------ PARAMETERS ------------ #

    n_iter = 5000
    lr = 0.1
    batch_size = 32

    # ------------ EVALUATION ------------ #

    # Split data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=2024)

    X_train = train_df[features].values
    y_train = train_df[target].values

    X_test = test_df[features].values
    y_test = test_df[target].values

    # Train model
    model = OneVsRest(lambda: LogisticRegression(n_iter=n_iter))
    model.fit(X_train, y_train, lr=lr, batch_size=batch_size)

    # Predict
    y_pred = model.add_bias_predict(X_test)

    print(f'Accuracy: {model.accuracy(X_test, y_test) * 100:.2f}%')

    unique, counts = np.unique(y_pred, return_counts=True)
    print("Predicted class counts:", dict(zip(unique, counts)))

    # ------------ TRAIN MODEL ------------ #

    X = df[features].values
    y = df[target].values

    # Train model
    model = OneVsRest(lambda: LogisticRegression(n_iter=n_iter))
    model.fit(X, y, lr=lr, batch_size=batch_size)

    # Save parameters
    model.save_params()


if __name__ == "__main__":
    main()
