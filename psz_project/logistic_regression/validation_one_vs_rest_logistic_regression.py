import numpy as np
import pandas as pd

from one_vs_rest_logistic_regression import OneVsRest, LogisticRegression
from helper.helper_functions import train_test_split

learning_rates = [0.1, 0.01, 0.001]
batch_sizes = [32, 64, 128]
n_iters = [1000, 5000, 10000]

best_accuracy = 0
best_params = {}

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

# ------------ EVALUATION ------------ #

# Split data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=2024)

X_train = train_df[features].values
y_train = train_df[target].values

X_test = test_df[features].values
y_test = test_df[target].values

for lr in learning_rates:
    for batch_size in batch_sizes:
        for n_iter in n_iters:

            model = OneVsRest(lambda: LogisticRegression(n_iter=n_iter))
            model.fit(X_train, y_train, lr=lr, batch_size=batch_size)

            y_pred = model.add_bias_predict(X_test)

            accuracy = model.accuracy(X_test, y_test)

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_params = {'learning_rate': lr, 'batch_size': batch_size, 'n_iterations': n_iter}

print(f'Best parameters: {best_params}')
print(f'Best accuracy: {best_accuracy:.2f}')
