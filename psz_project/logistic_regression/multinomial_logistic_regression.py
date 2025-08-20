import pandas as pd
import numpy as np
import json

from helper.helper_functions import train_test_split


class MultinomialLogisticRegression:

    def __init__(self, n_iter=5000):
        self.n_iter = n_iter

    def fit(self, X, y, lr=0.01, batch_size=128):
        np.random.seed(2024)
        self.classes = np.unique(y)

        # Prepare data
        X = self.add_bias(X)
        y = self.one_hot(y)

        # Initialize parameters
        self.params = np.zeros([len(self.classes), X.shape[1]])

        # Gradient descent
        for _ in range(self.n_iter):
            idx = np.random.choice(X.shape[0], batch_size)
            X_batch, y_batch = X[idx], y[idx]

            # Compute gradients
            loss = y_batch - self.predict_(X_batch)
            d_params = np.dot(np.transpose(X_batch), loss).T / X_batch.shape[1]
            self.params += lr * d_params

        return self

    def predict(self, X):
        return self.predict_(self.add_bias(X))

    def predict_(self, X):
        return self.softmax(np.dot(X, self.params.T))

    def softmax(self, z):
        return np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)

    def predict_classes(self, X):
        y_prob = self.predict(X)
        return self.classes[np.argmax(y_prob, axis=1)]

    def add_bias(self, X):
        return np.insert(X, 0, 1, axis=1)

    def one_hot(self, y):
        return np.eye(len(self.classes))[y]

    def accuracy(self, X, y):
        return np.mean(self.predict_classes(X) == y)

    def save_params(self):
        with open('../logistic_regression/parameters_multinomial.json', 'w') as outfile:
            json.dump(self.params.tolist(), outfile, indent=4)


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

    n_iter = 10000
    lr = 0.1
    batch_size = 128

    # ------------ EVALUATION ------------ #

    # Split data
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=2024)

    X_train = train_df[features].values
    y_train = train_df[target].values

    X_test = test_df[features].values
    y_test = test_df[target].values

    # Train model
    model = MultinomialLogisticRegression(n_iter)
    model.fit(X_train, y_train, lr=lr, batch_size=batch_size)

    # Predict
    y_pred = model.predict_classes(X_test)

    print(f'Accuracy: {model.accuracy(X_test, y_test) * 100:.2f}%')

    unique, counts = np.unique(y_pred, return_counts=True)
    print("Predicted class counts:", dict(zip(unique, counts)))

    # ------------ TRAIN MODEL ------------ #

    X = df[features].values
    y = df[target].values

    # Train model
    model = MultinomialLogisticRegression(n_iter)
    model.fit(X, y, lr=lr, batch_size=batch_size)

    # Save parameters
    model.save_params()


if __name__ == "__main__":
    main()
