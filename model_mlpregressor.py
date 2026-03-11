# model_mlpregressor.py
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from lorenz_data import euler_lorenz, create_training_and_testing

import predictions
import joblib
import random
from sklearn.metrics import root_mean_squared_error





def predict_lorenz_under_rmse_short_term(model, y_test, 
                                         model_name, sy,
                                         num_test=3, error=0.004):
    size = len(y_test)
    min_term = 50
    max_term = 50

    results = []
    random_spots = set()

    for _ in range(num_test):

        #just finding a random place to test
        while True:
            random_spot = random.randint(min_term, size - max_term)

            if random_spot not in random_spots:
                random_spots.add(random_spot)
                break



        i = 1
        total_rmse = 0.0

        state = y_test[random_spot].copy()
        rollout = [state]

        while total_rmse < error and (i+random_spot) < (size - max_term):

            # step the model
            state = model.predict(state.reshape(1, -1))[0]
            rollout.append(state)

            total_rmse = root_mean_squared_error(
                sy.inverse_transform(rollout),
                sy.inverse_transform(y_test[random_spot : random_spot + len(rollout)])
            )


            i += 1

        results.append(sy.inverse_transform(rollout))
        print(f"{model_name} predicted {len(rollout)} steps under RMSE < {error}")

    return results

    






def main():

    # 1. Generate Lorenz data
    data, _ = euler_lorenz(steps=200000)

    percent_train = 0.95
    X_train, X_test, y_train, y_test = create_training_and_testing(data, percent_train)


    # 4. Normalize (IMPORTANT)
    sx = StandardScaler()
    sy = StandardScaler()

    X_train = sx.fit_transform(X_train)
    X_test  = sx.transform(X_test)

    y_train = sy.fit_transform(y_train)
    y_test  = sy.transform(y_test)

    # 5. Build MLP
    model = MLPRegressor(
        hidden_layer_sizes=(256,256,256),
        activation='tanh',
        solver='adam',
        learning_rate_init=1e-4,
        max_iter=50,
        tol=1e-5,
        n_iter_no_change=10,
        verbose=True
    )



    # 6. Train
    model.fit(X_train, y_train)


    states = predict_lorenz_under_rmse_short_term(model, y_test, "MLP Regressor",sy, error=0.004)

    #states = predictions.predict_lorenz_under_rmse_long_term(model, y_test, "MLP Regressor")

    predictions.plot_3d_predictions_vs_actual(states, sy.inverse_transform(y_test), "MLP Regressor")


    # Save the model to a file
    joblib.dump(model, "model_mlpregressor.joblib")



    # # 7. Evaluate
    # preds = model.predict(X_test)
    # rmse = np.sqrt(mean_squared_error(y_test, preds))
    # print("MLP RMSE:", rmse)




if __name__ == '__main__':
    main()
