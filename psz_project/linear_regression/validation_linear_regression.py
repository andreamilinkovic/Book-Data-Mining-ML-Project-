import pandas as pd

from linear_regression import LinearRegression
from helper.helper_functions import train_test_split, r2

learning_rates = [0.1, 0.01, 0.001]
batch_sizes = [32, 64, 128]
n_iters = [1000, 5000, 10000]

best_r2 = 0
best_params = {}

# ------------- READ DATA ------------- #

df = pd.read_csv('../data/vulkan_normalized.csv')

features = ['year', 'pages', 'cover', 'publisher', 'categories', 'authors']
target = 'price'

# ------------ EVALUATION ------------ #

# Split data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=2024)

X_train = train_df[features].values
y_train = train_df[target].values

X_test = test_df[features].values
y_test = test_df[target].values

# ------------ TUNING ------------ #

for lr in learning_rates:
    for batch_size in batch_sizes:
        for n_iter in n_iters:

            # Train model
            model = LinearRegression(n_iter=n_iter)
            model.fit(X_train, y_train, lr=lr, batch_size=batch_size)

            # Predict
            y_pred = model.predict(X_test)

            r2_score = r2(y_test, y_pred)

            if r2_score > best_r2:
                best_r2 = r2_score
                best_params = {'learning_rate': lr, 'batch_size': batch_size, 'n_iterations': n_iter}

print(f'Best parameters: {best_params}')
print(f'Best r2: {best_r2:.2f}')
