# model_esn.py
import numpy as np
from sklearn.preprocessing import StandardScaler
from reservoirpy.nodes import Reservoir, Ridge
from reservoirpy import ESN
from lorenz_data import euler_lorenz
import predictions
import joblib
import random
from sklearn.metrics import root_mean_squared_error

# ---------------------------------------------------------
# THE FIXED PREDICTION FUNCTION (Now accepts warmup_steps)
# ---------------------------------------------------------
def predict_lorenz_under_rmse_short_term(esn, test_data, model_name, scaler,
                                         num_test=3, error=0.004, warmup_steps=200):
    """
    Docstring for predict_lorenz_under_rmse_short_term
    
    :param esn: The Model we are using
    :param test_data: just throw any test data after the training data in here
    :param model_name: A string that describes the model
    :param scaler: The scaling function used for the ESN
    :param num_test: How many times do you wanna test on different portions of data
    :param error: whats the maximum rmse your looking for
    :param warmup_steps: How many warmup steps will you put into the model beforehand
    """

    size = len(test_data)

    #its better to ensure this is big as we sometimes have massive values here
    max_pred_len = 1500 
    
    # Scale the entire test set once
    scaled_test_data = scaler.transform(test_data)

    results = []
    random_spots = set()

    for _ in range(num_test):
        # 1. Pick a random spot, ensuring we have room for WARMUP before it
        while True:
            # start must be > warmup_steps to have enough history
            random_spot = random.randint(warmup_steps, size - max_pred_len - 1)
            if random_spot not in random_spots:
                random_spots.add(random_spot)
                break

        # 2. CRITICAL: RESET AND WARM UP
        esn.reset()
        
        # Feed history to align internal state (Washout)
        warmup_data = scaled_test_data[random_spot - warmup_steps : random_spot]
        esn.run(warmup_data)
        """
        Im not exactly sure how this part works?
        """

        # 3. Start Prediction
        i = 0
        total_rmse = 0.0
        
        # The first input is the true value at random_spot
        current_input = scaled_test_data[random_spot].reshape(1, -1)
        
        rollout_scaled = [current_input.flatten()] 

        while total_rmse < error and i < max_pred_len:
            # Run one step
            out = esn.run(current_input)
            
            # Update input for next step
            current_input = out
            rollout_scaled.append(out.flatten())

            # Calculate RMSE
            true_future_slice = scaled_test_data[random_spot : random_spot + len(rollout_scaled)]
            total_rmse = root_mean_squared_error(
                np.array(rollout_scaled), 
                true_future_slice
            )
            i += 1

        # 4. Inverse transform at the end
        rollout_unscaled = scaler.inverse_transform(np.array(rollout_scaled))
        results.append(rollout_unscaled)

        print(f"{model_name} predicted {len(rollout_unscaled)} steps under RMSE < {error}")

    return results

# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
def main():

    #############GENERATE DATA##################
    print("Generating data...")
    data, _ = euler_lorenz(steps=20000)
    
    scaler = StandardScaler()
    scaler.fit(data)
    scaled_data = scaler.transform(data)

    X_train_scaled = scaled_data[:-1]
    y_train_scaled = scaled_data[1:]
    print("Data Generated Succesfully.\n")

    # Prepare Test Data unscaled
    init_state = scaler.inverse_transform(y_train_scaled[-1].reshape(1, -1)).squeeze()
    test_data, _ = euler_lorenz(washout_steps=3000, steps=2000, initial_state=init_state)
    ###########################################




    ###############CREATE MODEL################
    reservoir = Reservoir(
        units=2000, 
        sr=0.7602907583542197,            # Spectral Radius
        lr=0.48068781020573853,            # Leaking Rate
        input_scaling=0.16963712800123612, # Input Scaling
        seed=42
    )
    readout = Ridge(ridge=1e-6)

    esn = ESN(reservoir=reservoir, readout=readout)

    print("Training ESN...")
    esn.fit(X_train_scaled, y_train_scaled)
    print("Training complete.\n")
    ############################################




    ############## TEST MODEL ##################
    print("Testing ESN...")

    states = predict_lorenz_under_rmse_short_term(
        esn, 
        test_data, 
        "Echo State Network", 
        scaler,
        num_test=3,
        error=0.5,
    )

    print("Testing complete.\n")
    ############################################




    # Plotting
    try:
        predictions.plot_3d_predictions_vs_actual(states, test_data, "Echo State Network")
    except Exception as e:
        print(f"Could not plot: {e}")
    
    joblib.dump(esn, "model_esn.joblib")




if __name__ == '__main__':
    main()