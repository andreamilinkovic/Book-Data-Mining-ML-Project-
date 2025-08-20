import pandas as pd
from sklearn.metrics import silhouette_score

from kmeans import KMeans

hyperparameters = {
    'n_clusters': range(2, 11),
    'init': ['k-means++', 'random'],
    'max_iter': [300, 600, 900]
}

best_score = -1
best_params = {}

# ------------- READ DATA ------------- #

df = pd.read_csv('../data/vulkan_normalized.csv')

features = ['year', 'pages', 'cover']
target = 'price'

X = df[features].values


# ------------ TUNING ------------ #

for n_clusters in hyperparameters['n_clusters']:
    for init in hyperparameters['init']:
        for max_iter in hyperparameters['max_iter']:
            model = KMeans(n_clusters=n_clusters, init=init, max_iter=max_iter)
            model.fit(X)
            score = silhouette_score(X, model.clusters)
            if score > best_score:
                best_score = score
                best_params = {'n_clusters': n_clusters, 'init': init, 'max_iter': max_iter}

print(f'Best parameters: {best_params}')
print(f'Best Silhouette Score: {best_score:.2f}')
