# lorenz_data.py
import numpy as np


def lorenz(state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    return np.array([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ])


def euler_lorenz(dt=0.01, washout_steps=0, steps=10000, initial_state=[1, 1, 1]):
    """
    Docstring for euler_lorenz
    
    :param dt: The time step of the euler discretization
    :param washout_steps: it will return interval [t=init_step,t=init_step + steps]
    :param steps: How many step we want, how big will our array be?
    :param initial_state: Where our attractor starts

    RETURN 2 things, F, T
    """
    state = np.array(initial_state, dtype=float)
    f = np.zeros((steps, 3))
    f[0] = state
    t = np.zeros((steps,1))

    #get to the spot we want info from
    for i in range(1, washout_steps):
        state = state + dt * lorenz(state)

    #start saving lorenz data
    temp = 0
    t[0] = 0
    for i in range(1, steps):
        state = state + dt * lorenz(state)
        f[i] = state

        temp += dt
        t[i] = temp

    return f, t



def create_training_and_testing(data, percent_train):
    X, y = create_dataset(data)

    split = int(percent_train * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    return X_train, X_test, y_train, y_test



def create_dataset(data):
    # X_t → y_{t+1}
    X = data[:-1]
    y = data[1:]
    return X, y

