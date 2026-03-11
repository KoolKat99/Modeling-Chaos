# model_mlpregressor.py
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.pipeline import Pipeline

from lorenz_data import euler_lorenz, create_training_and_testing

import predictions
import joblib


# def custom_rbf(X, Y, gamma):
#     return np.exp(-gamma * np.linalg.norm(X[:, None] - Y[None, :], axis=2)**2)

# model = KernelRidge(kernel=partial(custom_rbf, gamma=0.1))



def objective_function(params, X_train, y_train, y_test):
    
    
    model = Pipeline([
        ('scale', StandardScaler()),
        ('krr', KernelRidge(
            kernel=params['kernel'],
            alpha=params['alpha'],      # regularization strength
            gamma=params['gamma']       # RBF kernel width
        ))
    ])


    # 2. Train
    model.fit(X_train, y_train)

    # 3. Evaluate
    results = predictions.predict_lorenz_under_rmse_short_term(
        model, y_test, "Trial", num_test=3, error=0.01
    )
    
    # Return average length of valid prediction
    if not results: return 0
    return np.mean([len(r) for r in results])







def optimize():
    
    data, _ = euler_lorenz(steps=10000)

    percent_train = 0.9
    X_train, _, y_train, y_test = create_training_and_testing(data, percent_train)


    best_score = 0
    best_params = {}
    
    print("Starting Optimization Loop...")
    cool_array = []
    for i in range(15): # Run A lot of trial

        params = {
            'alpha': np.random.uniform(1e-4, 1.0),
            'gamma': np.random.uniform(0.01, 0.5),
            'kernel': 'rbf'
        }


        try:
            score = objective_function(params, X_train, y_train, y_test)
            print(f"Trial {i+1}: {score:.1f} steps | Params: {params}")
            cool_array.append([score, params['alpha'], params['gamma']])

            if score > best_score:
                best_score = score
                best_params = params
        except Exception as e:
            print(f"Trial {i+1} Error: {e}")

    print("\nWINNER:", best_params)

    

    np.savetxt(f'optimization_hyper_parameters_krr_{params["kernel"]}.csv', np.array(cool_array), delimiter=",")





if __name__ == "__main__":
    optimize()




