import json
import numpy as np
import pandas as pd

hyperparameters = {
    'alpha': [0.1, 0.01, 0.001],
    'mini_batch_size': [32, 64, 128],
    'outer_folds': 10,
    'inner_folds': 10,
    'iterations': 10
}


def cross_validation():
    # Reading data
    with open("../data/vulkan_normalized.json", mode='r') as infile:
        data = json.load(infile)
        keys = list(data[0].keys())
        data = np.array([[d[key] for key in keys] for d in data])

    k = hyperparameters['outer_folds']
    l = hyperparameters['inner_folds']

    outer_folds = np.array_split(data, k)
    outer_cost_matrix = np.zeros((k, len(hyperparameters['alpha']) * len(hyperparameters['mini_batch_size'])))

    for outer_index, test_set in enumerate(outer_folds):
        train_val_set = np.concatenate([fold for i, fold in enumerate(outer_folds) if i != outer_index])

        params = np.zeros(np.shape(train_val_set)[1])

        inner_folds = np.array_split(train_val_set, l)
        inner_cost_matrix = np.zeros((l, len(hyperparameters['alpha']) * len(hyperparameters['mini_batch_size'])))

        for inner_index, val_set in enumerate(inner_folds):
            train_set = np.concatenate([fold for i, fold in enumerate(inner_folds) if i != inner_index])

            inner_cost = []

            for alpha in hyperparameters['alpha']:
                for batch_size in hyperparameters['mini_batch_size']:
                    _, cost = train_model(train_set, val_set, params, alpha, batch_size)
                    inner_cost.append(cost)

            inner_cost_matrix[inner_index] = inner_cost

        inner_cost_avg = np.mean(inner_cost_matrix, axis=0)
        best_hyper_index = np.argmin(inner_cost_avg)

        best_alpha_index = best_hyper_index // len(hyperparameters['mini_batch_size'])
        best_batch_size_index = best_hyper_index % len(hyperparameters['mini_batch_size'])

        print(f'Best hyperparameters for the fold {outer_index + 1}/{k} are:')
        print(f'alpha = {hyperparameters["alpha"][best_alpha_index]}')
        print(f'miniBatchSize = {hyperparameters["mini_batch_size"][best_batch_size_index]}')
        print('')

        outer_cost_matrix[outer_index] = inner_cost_avg

    outer_cost_avg = np.mean(outer_cost_matrix, axis=0)
    best_hyper_index = np.argmin(outer_cost_avg)

    best_alpha_index = best_hyper_index // len(hyperparameters['mini_batch_size'])
    best_batch_size_index = best_hyper_index % len(hyperparameters['mini_batch_size'])

    print('\nBest hyperparameters for the model are:')
    print(f'alpha = {hyperparameters["alpha"][best_alpha_index]}')
    print(f'miniBatchSize = {hyperparameters["mini_batch_size"][best_batch_size_index]}')
    print('\n')
    print('\n')


def train_model(train_set, val_set, parameters, alpha, batch_size):
    cost_list = []
    params = np.copy(parameters)
    for _ in range(hyperparameters['iterations']):
        np.random.shuffle(train_set)
        for b in range(0, train_set.shape[0], batch_size):
            batch = train_set[b:b + batch_size].copy()
            y_true = batch[:, 0].copy()
            batch[:, 0] = 1

            h = np.matmul(batch, params)

            loss = h - y_true
            cost = np.sum(loss ** 2) / (2 * batch.shape[0])

            val_batch = val_set.copy()
            val_y_true = val_batch[:, 0].copy()
            val_batch[:, 0] = 1

            h_val = np.matmul(val_batch, params)
            loss_val = h_val - val_y_true
            val_cost = np.sum(loss_val ** 2) / (2 * val_batch.shape[0])
            cost_list.append(val_cost)

            d_cost = np.matmul(batch.T, loss)
            params = params - (alpha / batch.shape[0]) * d_cost

    return params, cost_list[-1]


cross_validation()
