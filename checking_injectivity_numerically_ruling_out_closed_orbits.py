import numpy as np
from itertools import combinations

from lorenz_data import euler_lorenz


#This may or may not work, im not certain


points, _ = euler_lorenz(steps=1000000)
next_points = np.array(points)
print(next_points.shape)
next_points = next_points.T

# Round for numerical tolerance
rounded_next_points = np.round(next_points, decimals=8)

# Check for duplicates
_, counts = np.unique(rounded_next_points, axis=0, return_counts=True)

collisions = np.sum(counts > 1)

print(f"Number of collisions (non-injective cases): {collisions}")
if collisions > 0:
    print("There are points mapping to the same next step. Euler may not be injective")
else:
    print("No collisions detected. Likely injective for this dt.")
