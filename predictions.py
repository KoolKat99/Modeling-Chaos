import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import root_mean_squared_error
import random


#THIS IS THE WRONG WAY TO TEST, WE SHOULD SET THIS UP MORE RANDOMLY
#RANDOMLY SELECT A BUNCH OF POINTS THEN TEST THIS
def rollout(model, initial_state, steps):
    state = initial_state.copy()
    states = [state] #add init state to an array then

    for _ in range(steps):
        state = model.predict(state.reshape(1, -1))[0] 
        states.append(state) 

    return np.array(states)



# ###IM DOING THIS INCORRECTLY JSUT SUE RMSE FUNCTION
# def predict_lorenz_under_rmse_long_term(model, y_test, model_name, error=500.0):
#     """
#     Init at the first point of y_test, then just calculate rmse over long term
#     We can also plot at the end
#     """


    
#     i = 0
#     temp_array = [y_test[0]]
#     total_rmse = 0.0
#     state = y_test[0].copy()

#     while total_rmse < error:

#         #calculate the rmse of the states each time, leave the new state in temp_array


#         state = model.predict(state.reshape(1, -1))[0]
#         temp_array.append(state)

#         print(f'Diff at {i} is {abs(state,y_test[i])}')
        
#         total_rmse = root_mean_squared_error(temp_array, y_test[:i])
        
#         i += 1

#     print(f'{model_name} predicted {i} steps under RMSE < {error}')






def predict_lorenz_under_rmse_short_term(model, y_test, model_name,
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

            # compute RMSE between predicted rollout vs true data
            total_rmse = root_mean_squared_error(
                rollout,
                y_test[random_spot : random_spot + len(rollout)]
            )

            i += 1

        results.append(rollout)
        print(f"{model_name} predicted {len(rollout)} steps under RMSE < {error}")

    return results

    






def plot_3d_predictions_vs_actual(states, y_test, model_name):
    """
    states: list of trajectories, each of shape (Ni, 3)
    y_test: numpy array of shape (N, 3)
    """

    K = len(states)

    cols = min(K, 3)
    rows = (K + cols - 1) // cols

    fig = plt.figure(figsize=(6 * cols, 6 * rows))

    for i in range(K):
        traj = np.array(states[i])

        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')

        # True trajectory
        ax.plot(
            y_test[:, 0], y_test[:, 1], y_test[:, 2],
            alpha=0.4, label='True'
        )

        # Predicted trajectory (variable-length)
        ax.plot(
            traj[:, 0], traj[:, 1], traj[:, 2],
            alpha=0.8, label=f'State {i}'
        )

        ax.set_title(f"{model_name} - State {i}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.legend()

    plt.tight_layout()
    plt.show()