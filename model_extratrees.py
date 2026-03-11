# model_extratrees.py
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from lorenz_data import euler_lorenz, create_training_and_testing
import predictions
import joblib




#This method might be simply not precise enough or we need 1 billion data points, to do accurate predictions
"""
Extra Trees (Extremely Randomized Trees)

Type: Ensemble, similar to Random Forest.

Core idea: Like Random Forest but introduces more randomness in splits.

How it works:
1. Often uses all training data (or random subset).
2. Random splits: At each node, choose split thresholds randomly for candidate features instead of finding the optimal split.
3. Build many trees and aggregate outputs same as RF.

Differences from Random Forest:
- RF selects the best split among a random subset of features.
- Extra Trees select a random split among a random subset of features.
- Usually faster but sometimes slightly less accurate.

----------------------------------------------------
"""


def main():
    data, _ = euler_lorenz(steps=50000)
    
    percent_train = 0.99
    X_train, X_test, y_train, y_test = create_training_and_testing(data, percent_train)



    
    model = ExtraTreesRegressor(n_estimators=1000, n_jobs=-1)
    model.fit(X_train, y_train)
    

    states = predictions.predict_lorenz_under_rmse_short_term(model, y_test, "Extra Trees Regressor")
    
    predictions.plot_3d_predictions_vs_actual(states, y_test, "Extra Trees Regressor")


    # Save the model to a file
    joblib.dump(model, "model_extratrees.joblib")

    

if __name__ == "__main__":
    main()
