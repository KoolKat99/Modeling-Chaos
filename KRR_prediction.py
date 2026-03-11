import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.distance import cdist
import time

# --- 1. Data Generation (Same as before) ---
def lorenz(x, y, z, s=10, r=28, b=2.667):
    x_dot = s*(y - x)
    y_dot = r*x - y - x*z
    z_dot = x*y - b*z
    return x_dot, y_dot, z_dot

dt = 0.01
stepCnt = 10000
xs, ys, zs = np.empty(stepCnt+1), np.empty(stepCnt+1), np.empty(stepCnt+1)
xs[0], ys[0], zs[0] = (0., 1., 1.05)

for i in range(stepCnt):
    dx, dy, dz = lorenz(xs[i], ys[i], zs[i])
    xs[i+1] = xs[i] + dx*dt
    ys[i+1] = ys[i] + dy*dt
    zs[i+1] = zs[i] + dz*dt

# Stack into (N, 3) matrix
X_all = np.column_stack([xs, ys, zs])

# --- 2. Training Setup ---
# Use first 7000 for training, predicting t -> t+1
X_train = X_all[:7000]
Y_train = X_all[1:7001]  # Target is the NEXT step

# Normalize (Critical for RBF Kernel)
mu = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train_n = (X_train - mu) / std
Y_train_n = (Y_train - mu) / std

# --- 3. Efficient KRR Implementation ---
def train_krr(X, Y, sigma, lambd):
    """
    Vectorized KRR training.
    Solves (K + lambda*I) * alpha = Y
    Returns alpha (dual coefficients)
    """
    # Euclidean distance matrix (N x N)
    dists = cdist(X, X, 'sqeuclidean')
    # RBF Kernel
    K = np.exp(-dists / (2 * sigma**2))
    
    # Solve linear system
    N = X.shape[0]
    # We solve for all 3 target dimensions (x,y,z) at once
    alpha = np.linalg.solve(K + lambd * np.eye(N), Y)
    return alpha

print("Training KRR model...")
start = time.time()
# Note: Sigma (bandwidth) is a hyperparameter. 
# If predictions explode, increase sigma. If flat, decrease sigma.
sigma = 1
lambd = 1e-6
alpha = train_krr(X_train_n, Y_train_n, sigma, lambd)
print(f"Training took {time.time() - start:.5f}s")

# --- 4. Iterative Prediction (The Fix) ---
print("Running k-step recursive prediction...")

# Test Data: start at index 7000
k = 500
test_size = 3000-k
start_indices = np.arange(7000, 7000 + test_size)
current_state_n = (X_all[start_indices] - mu) / std

# Loop 10 times to project into future
for step in range(k):
    # 1. Compute kernel between Current Preds and Training Data
    # Shape: (N_test, N_train)
    dists_test = cdist(current_state_n, X_train_n, 'sqeuclidean')
    K_test = np.exp(-dists_test / (2 * sigma**2))
    
    # 2. Predict next step (normalized)
    next_state_n = K_test @ alpha
    
    # 3. Update current state for next iteration
    current_state_n = next_state_n

# Un-normalize final result
pred_k_steps = (current_state_n * std) + mu

# --- 5. Evaluation ---
# Ground truth: The state k steps after the start indices
truth_indices = start_indices + k
Y_truth = X_all[truth_indices]

# Calculate RMSE
residuals = pred_k_steps - Y_truth
rmse = np.sqrt(np.mean(residuals**2))
print(f"RMSE ({k} steps ahead): {rmse:.8f}")

# Plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.plot(Y_truth[:,0], Y_truth[:,1], Y_truth[:,2], lw=0.5)
ax.plot(pred_k_steps[:,0], pred_k_steps[:,1], pred_k_steps[:,2], lw=0.5, color='orange')
ax.set_title(f"Lorenz Attractor: k-Step Lookahead (RMSE: {rmse:.4f})")
ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")
ax.set_zlabel("Z Axis")
plt.show()