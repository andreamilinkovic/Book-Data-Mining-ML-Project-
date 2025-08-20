import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import silhouette_score


class KMeans:
    def __init__(self, n_clusters=4, init='random', max_iter=300):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter

    def fit(self, X):
        if self.init == 'random':
            self.centroids = X[np.random.choice(len(X), self.n_clusters, replace=False)]
        elif self.init == 'k-means++':
            self.centroids = self.kmeans_plus_plus(X)
        self.prev_clusters, self.clusters = None, np.zeros(len(X))
        for _ in range(self.max_iter):
            self.prev_clusters = self.clusters
            self.clusters = self.predict(X)
            if np.all(self.prev_clusters == self.clusters):
                break
            self.update_centroid(X)
        self.inertia_ = self.calculate_inertia(X)
        return self

    def predict(self, X):
        results = [self.compute(row) for row in X]
        return np.array(results)

    def compute(self, x):
        squared_diff = (self.centroids - x) ** 2
        sum_squared_diff = np.sum(squared_diff, axis=1)
        distances = np.sqrt(sum_squared_diff)
        closest_centroid_index = np.argmin(distances)
        return closest_centroid_index

    def update_centroid(self, X):
        for k in range(self.n_clusters):
            cluster_points = X[self.clusters == k]
            if len(cluster_points) > 0:
                self.centroids[k] = np.mean(cluster_points, axis=0)
            else:
                self.centroids[k] = X[np.random.choice(len(X))]

    def calculate_inertia(self, X):
        distances = np.zeros(len(X))
        for i, x in enumerate(X):
            centroid = self.centroids[self.clusters[i]]
            distances[i] = np.sum((x - centroid) ** 2)
        return np.sum(distances)

    def kmeans_plus_plus(self, X):
        centroids = [X[np.random.choice(len(X))]]
        for _ in range(1, self.n_clusters):
            distances = np.array([min([np.sum((x - c) ** 2) for c in centroids]) for x in X])
            prob = distances / np.sum(distances)
            next_centroid = X[np.random.choice(len(X), p=prob)]
            centroids.append(next_centroid)
        return np.array(centroids)


def main():
    # ------------ READ DATA ------------ #
    df = pd.read_csv('../data/vulkan_normalized.csv')
    X = df[['year', 'pages', 'cover']].values
    y = df['price']

    # ------------ PARAMETERS ------------ #
    n_clusters = 2
    init = 'k-means++'
    max_iter = 300

    # ------------ EVALUATION ------------ #
    model = KMeans(n_clusters=n_clusters, init=init, max_iter=max_iter)
    model.fit(X)

    # inertia = model.inertia_
    # print(f"Inertia: {inertia:.2f}")

    silhouette = silhouette_score(X, model.clusters)
    print(f"Silhouette score: {silhouette:.2f}\n")

    # # Optimal number of kernels
    # k_range = range(1, 11)
    # inertia = []
    #
    # for k in k_range:
    #     model = KMeans(n_clusters=k)
    #     model.fit(X)
    #     inertia.append(model.inertia_)
    #
    # # Plotting inertia
    # plt.plot(k_range, inertia, marker='o')
    # plt.xlabel('Number of clusters')
    # plt.ylabel('Inertia')
    # plt.title('Elbow Method For Optimal k')
    # plt.savefig('elbow_method.png')
    # plt.show()

    # ------------ PLOT ------------ #
    sample_indices = np.random.choice(len(X), size=min(100, len(X)), replace=False)
    X_sampled = X[sample_indices]
    clusters_sampled = model.clusters[sample_indices]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(X_sampled[:, 0], X_sampled[:, 1], X_sampled[:, 2], c=clusters_sampled)
    ax.scatter(model.centroids[:, 0], model.centroids[:, 1], model.centroids[:, 2], s=300, c='red', marker='x')
    plt.title('Clustering based on year, pages and cover')
    ax.set_xlabel("year")
    ax.set_ylabel("pages")
    ax.set_zlabel("cover")
    plt.savefig('k-means.png')
    plt.show()

    # ------------ PREDICT ------------ #
    while True:
        year_ = int(input("Unesite godinu izdanja: "))
        pages_ = int(input("Unesite broj strana: "))
        cover_ = int(input("Unesite tip poveza(0-mek, 1-tvrd): "))

        year_ = (float(year_) - min(df['year'])) / (max(df['year']) - min(df['year']))
        pages_ = (float(pages_) - min(df['pages'])) / (max(df['pages']) - min(df['pages']))

        new_instance = np.array([[year_, pages_, cover_]])
        prediction = model.predict(new_instance)
        print(f"Podatak pripada klasteru: {prediction[0]}\n")


if __name__ == "__main__":
    main()
