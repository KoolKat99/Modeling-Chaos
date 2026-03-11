# model_randomforest.py
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from lorenz_data import euler_lorenz, create_training_and_testing
import predictions
import joblib


#This method might be simply not precise enough or we need 1 billion data points, to do accurate predictions

"""
Random Forest (RF)

Type: Ensemble, supervised learning, for regression or classification.

Core idea: Builds many decision trees and averages their predictions (regression) or takes majority vote (classification).

How it works:
1. Bootstrap sampling: Randomly pick subsets of training data (with replacement) for each tree.
2. Feature randomness: When splitting a node, only consider a random subset of features.
3. Build many trees until stopping criteria.
4. Aggregate results:
   - Regression: Average all tree outputs.
   - Classification: Majority vote across trees.

Advantages:
- Reduces overfitting compared to a single decision tree.
- Works well with high-dimensional and non-linear data.

----------------------------------------------------

"""


def main():
    data, _ = euler_lorenz(steps=50000)
    
    percent_train = 0.995
    X_train, X_test, y_train, y_test = create_training_and_testing(data, percent_train)



    #model = RandomForestRegressor(n_estimators=2000, n_jobs=-1)

    model = RandomForestRegressor(
        n_estimators=1000,       # lots of trees for complex dynamics
        max_depth=None,          # grow full trees
        min_samples_split=2,     
        min_samples_leaf=1,      
        max_features='sqrt',     # usually helps generalization
        bootstrap=True,
        n_jobs=-1,               # use all cores
        random_state=42,
        verbose=1
    )

    model.fit(X_train, y_train)




    #states = predictions.rollout(model, initial_state, len(y_test))
    states = predictions.predict_lorenz_under_rmse_short_term(model, y_test, "Random Forest")
    #print(len(states),len(states[0]),len(states[0][0]))

    predictions.plot_3d_predictions_vs_actual(states, y_test, "Random Forest")


    # Save the model to a file
    joblib.dump(model, "model_randomforest.joblib")


    # preds = model.predict(X_test)
    # np.save("randomforest_predictions.npy", preds)
    # print("RandomForest prediction saved.")

if __name__ == "__main__":
    main()
