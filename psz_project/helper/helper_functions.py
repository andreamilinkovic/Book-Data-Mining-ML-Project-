import numpy as np


def train_test_split(df, test_size=0.2, random_state=2023):
    if random_state is not None:
        np.random.seed(random_state)

    shuffled_df = df.sample(frac=1).reset_index(drop=True)
    test_count = int(len(shuffled_df) * test_size)

    test_df = shuffled_df.iloc[:test_count]
    train_df = shuffled_df.iloc[test_count:]

    return train_df, test_df


def mae(y_test, y_pred):
    loss = y_test - y_pred
    return np.mean(np.sum(np.absolute(loss)) / loss.shape[0])


def mse(y_test, y_pred):
    loss = y_test - y_pred
    return np.mean(np.sum(np.square(loss)) / loss.shape[0])


def r2(y_test, y_pred):
    loss = y_test - y_pred
    mean_y_true = np.mean(y_test)
    ss_total = np.sum(np.square(y_test - mean_y_true))
    ss_residual = np.sum(np.square(loss))
    return 1 - (ss_residual / ss_total)