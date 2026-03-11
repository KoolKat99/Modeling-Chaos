# optimize_esn.py
import numpy as np
from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import ESN
from sklearn.preprocessing import StandardScaler
from lorenz_data import euler_lorenz, create_training_and_testing

# Import the fixed function from your updated file
from model_esn import predict_lorenz_under_rmse_short_term


def objective_function(params, X_train, y_train, X_test, scaler):
    # 1. Setup Model using params
    reservoir = Reservoir(
        units=2000,         # Fixed size for speed
        sr=params['sr'],
        lr=params['lr'],
        input_scaling=params['iss'],
        seed=42
    )
    readout = Ridge(ridge=params['ridge'])
    esn = ESN(reservoir=reservoir, readout=readout)

    # 2. Train
    esn.fit(X_train, y_train)

    # 3. Evaluate
    results = predict_lorenz_under_rmse_short_term(
        esn, X_test, "Trial", scaler, num_test=6, error=0.01
    )
    
    # Return average length of valid prediction
    if not results: return 0
    return np.mean([len(r) for r in results])



def optimize():
    # Data Prep
    print("Preparing data...")
    data, _ = euler_lorenz(steps=20000)
    scaler = StandardScaler().fit(data)
    scaled_data = scaler.transform(data)
    
    percent_train = 0.7
    X_train, _, y_train, test_data = create_training_and_testing(scaled_data, percent_train)

    # X_train = scaled_data[:-500]
    # y_train = scaled_data[1:-499]
    # Keep raw data for testing so we can re-scale it properly in the function
    

    best_score = 0
    best_params = {}
    
    print("Starting Optimization Loop...")
    cool_array = []
    for i in range(100): # Run A lot of trial
        params = {
            'sr': np.random.uniform(0.7, 1.4),
            'lr': np.random.uniform(0.01, 0.7),
            'iss': np.random.uniform(0.01, 0.8),
            'ridge': 1e-6
        }
        
        try:
            score = objective_function(params, X_train, y_train, test_data, scaler)
            print(f"Trial {i+1}: {score:.1f} steps | Params: {params}")
            cool_array.append([score, params['sr'], params['lr'], params['iss']])

            if score > best_score:
                best_score = score
                best_params = params
        except Exception as e:
            print(f"Trial {i+1} Error: {e}")

    print("\nWINNER:", best_params)

    

    np.savetxt(f'optimization_hyper_parameters_esn_200_warmup.csv', np.array(cool_array), delimiter=",")





if __name__ == "__main__":
    optimize()