import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Lorenz system
def lorenz(state, sigma=10, rho=28, beta=8/3):
    x, y, z = state
    return np.array([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
    ])

def simulate(state, dt=0.01, steps=3000):
    traj = np.zeros((steps, 3))
    s = state.copy()
    for i in range(steps):
        traj[i] = s
        s = s + dt * lorenz(s)
    return traj

# Initial conditions
state1 = np.array([1.0, 1.0, 1.0])
state2 = np.array([1.0 + 1e-10, 1.0, 1.0])

traj1 = simulate(state1)
traj2 = simulate(state2)

# Time axis
t = np.arange(len(traj1)) * 0.01

# 3D plot of both trajectories
fig = plt.figure(figsize=(12,6))
ax = fig.add_subplot(121, projection='3d')
ax.plot(traj1[:,0], traj1[:,1], traj1[:,2], label="Trajectory 1")
ax.plot(traj2[:,0], traj2[:,1], traj2[:,2], label="Trajectory 2")
ax.legend()
ax.set_title("Lorenz - Two Trajectories With Tiny Initial Difference")

# Difference magnitude plot
ax2 = fig.add_subplot(122)
diff = np.linalg.norm(traj1 - traj2, axis=1)
ax2.plot(t, diff)
ax2.set_yscale('log')
ax2.axvline(1.10, color='red', linestyle='--', label='Lyapunov timescale ≈ 1.1')
ax2.legend()
ax2.set_title("Divergence Between Trajectories (log scale)")
ax2.set_xlabel("Time")
ax2.set_ylabel("‖Δx‖")

plt.show()
