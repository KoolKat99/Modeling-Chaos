# model_gradientboosting.py
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from lorenz_data import euler_lorenz, create_dataset, create_training_and_testing
import predictions
import joblib



#We should look more into this model 
# Im not confident this is a good method to follow


def main():
    data, _ = euler_lorenz(steps=100000)
    
    percent_train = 0.9
    X_train, X_test, y_train, y_test = create_training_and_testing(data, percent_train)


    base = GradientBoostingRegressor()
    model = MultiOutputRegressor(base)

    model.fit(X_train, y_train)


    initial_state = y_test[0]

    states = predictions.rollout(model, initial_state, len(y_test))
    predictions.predict_lorenz_under_rmse(states, y_test, "Gradient Boosting")

    predictions.plot_3d_predictions_vs_actual(states, y_test, "Gradient Boosting")


    # Save the model to a file
    joblib.dump(model, "model_gradientboosting.joblib")

    
    # preds = model.predict(X_test)
    # np.save("gboost_predictions.npy", preds)
    # print("Gradient Boosting prediction saved.")

if __name__ == "__main__":
    main()
