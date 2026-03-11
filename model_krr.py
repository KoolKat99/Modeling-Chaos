# model_mlpregressor.py
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline

from lorenz_data import euler_lorenz, create_training_and_testing

import predictions
import joblib



#we probably need to make our own rbf kernel and change the parameters.



def main():



    data, _ = euler_lorenz(steps=10000)

    percent_train = 0.9
    X_train, X_test, y_train, y_test = create_training_and_testing(data, percent_train)


    
    model = Pipeline([
        ('scale', StandardScaler()),
        ('krr', KernelRidge(
            kernel='rbf',
            alpha=1e-2,      # regularization strength
            gamma=0.1        # RBF kernel width
        ))
    ])

   
    model.fit(X_train, y_train)


    states = predictions.predict_lorenz_under_rmse_short_term(model, y_test, "Kernel Ridge Regression")

    predictions.plot_3d_predictions_vs_actual(states, y_test, "Kernel Ridge Regression")


    # Save the model to a file
    joblib.dump(model, "model_krr.joblib")



    # # 7. Evaluate
    # preds = model.predict(X_test)
    # rmse = np.sqrt(mean_squared_error(y_test, preds))
    # print("MLP RMSE:", rmse)




if __name__ == '__main__':
    main()





