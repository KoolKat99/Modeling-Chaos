
from sklearn.manifold import Isomap
from sklearn.cluster import SpectralClustering
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from lorenz_data import euler_lorenz, create_dataset, create_training_and_testing
import predictions
import joblib
from collections import defaultdict

#THIS DOESNT WORK


def find_centroids(labels, data):
    """
    Compute the centroid of each cluster given labels.
    
    :param labels: list or array of cluster labels
    :param data: list or array of data points (each point is a vector)
    :return: list of centroids (as NumPy arrays)
    """
    my_map = defaultdict(list)

    for i in range(len(labels)):
        my_map[labels[i]].append(data[i])

    centroids = []

    for points in my_map.values():
        points_array = np.array(points)
        centroid = np.mean(points_array, axis=0)
        centroids.append(centroid)

    return centroids


def main():

    steps=10000
    data, _ = euler_lorenz(steps=steps)
    X, y = create_dataset(data)

    cluster_amount = 500
    

    spectral = SpectralClustering(n_clusters=cluster_amount, affinity='rbf').fit(X)
    
    centroids = find_centroids(spectral.labels_, data)


    #then train knn on the centroids, there should be 500
    X_train = centroids[:-1]
    y_train = centroids[1:]

    model = KNeighborsRegressor(n_neighbors=15, n_jobs=-1)
    model.fit(X_train, y_train)


    # Prepare Test Data unscaled
    init_state = y_train[-1]

    test_data, _ = euler_lorenz(washout_steps=3000, steps=500, initial_state=init_state)

    states = predictions.predict_lorenz_under_rmse_short_term(model, test_data,         "Clustered Knn", num_test=3, error=0.004)
    
    predictions.plot_3d_predictions_vs_actual(states, test_data, "Clustered Knn")





if __name__ == '__main__':
    main()